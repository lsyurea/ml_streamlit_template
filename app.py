'''
This script defines the UI for Streamlit app
'''
import logging
import os
import threading
import time

import streamlit as st
import torch
import cv2
from streamlit_webrtc import webrtc_streamer
from PIL import Image
import av

logger = logging.getLogger(__name__)

st.set_page_config(page_title="People Tracker", page_icon="👥")

STREAM_KEY = "example"
DEFAULT_STUN_URL = "stun:stun.l.google.com:19302"
# Seconds to wait for the video connection before explaining what may block it
CONNECT_TIMEOUT = 15

CAMERA_HELP = (
    "This app needs access to your camera. The people count will appear here "
    "when the stream starts.\n\n"
    "**Camera blocked or not found?** Allow it for this page in your browser's "
    "site settings, close other apps that use it, then press START again."
)
CONNECTION_HELP = (
    "The video stream did not connect. A VPN, firewall or company network may be "
    "blocking it, so try again on another network. If you host this app, it may "
    "need a TURN server (see the README)."
)


def get_ice_servers():
    '''
    Read the STUN and TURN servers from environment variables. Streamlit also
    sets these from the top-level entries in secrets.toml.
    '''
    def read_urls(name):
        return [url.strip() for url in os.getenv(name, "").split(",") if url.strip()]

    ice_servers = [{"urls": read_urls("STUN_URLS") or [DEFAULT_STUN_URL]}]
    turn_urls = read_urls("TURN_URLS")
    username = os.getenv("TURN_USERNAME")
    password = os.getenv("TURN_PASSWORD")
    if turn_urls and username and password:
        ice_servers.append(
            {"urls": turn_urls, "username": username, "credential": password}
        )
    elif turn_urls or username or password:
        # Browsers refuse to start at all with an incomplete TURN server
        logger.warning(
            "Ignoring the TURN server: TURN_URLS, TURN_USERNAME and TURN_PASSWORD "
            "must all be set"
        )
    return ice_servers


def update_connect_deadline():
    '''
    Keep track of the connection attempt in st.session_state["connect_deadline"]:
    a time while connecting, 0 if the last attempt ended without a connection,
    and missing otherwise. A newer run can interrupt this one at any point, so
    each case is a single write that the next run can safely repeat.
    '''
    stream = st.session_state.get(STREAM_KEY)
    if stream and stream.state.signalling:
        if not st.session_state.get("connect_deadline"):
            st.session_state["connect_deadline"] = time.monotonic() + CONNECT_TIMEOUT
    elif "connect_deadline" in st.session_state:
        if stream.state.playing:
            del st.session_state["connect_deadline"]
        else:
            st.session_state["connect_deadline"] = 0


@st.cache_resource(show_spinner="Loading the detection model...")
def load_model():
    '''
    Load YOLOv5 once per server process instead of on every rerun
    '''
    # Without trust_repo, the first download waits for a y/N answer in the
    # server's terminal, and the page hangs until someone types it.
    return torch.hub.load('ultralytics/yolov5', 'yolov5s', trust_repo=True)


# The frame callback runs in streamlit-webrtc's worker thread, where
# st.session_state isn't available, so it hands the count, or the fact that
# detection failed, to the script through this lock-protected holder, which
# the loop at the bottom polls.
detection_lock = threading.Lock()
detection = {"count": 0, "failed": False}


def draw_people(frame):
    '''
    Draw bounding boxes around people and return the new frame and their count
    '''
    img = frame.to_ndarray(format="bgr24")
    # Convert frame to PIL image
    image = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    # Perform detection
    with torch.amp.autocast('cuda'):
        results = model(image)
    # Filter results for people (class 0 in COCO dataset)
    people = results.xyxy[0][results.xyxy[0][:, -1] == 0]
    # Draw bounding boxes
    for *box, conf, cls in people:
        cv2.rectangle(img,
                      (int(box[0]),
                       int(box[1])),
                      (int(box[2]),
                       int(box[3])),
                      (0, 255, 0), 2)
    return av.VideoFrame.from_ndarray(img, format="bgr24"), len(people)


def boundingbox_frame_callback(frame):
    '''
    Create bounding boxes around people in the frame. If that fails, pass the
    camera picture through unchanged so that the video keeps playing.
    '''
    try:
        new_frame, count = draw_people(frame)
    except Exception:
        with detection_lock:
            already_failing = detection["failed"]
            detection["failed"] = True
        # Log the first failure only, not one traceback per frame
        if not already_failing:
            logger.exception("Detection failed on a video frame")
        return frame
    with detection_lock:
        detection["count"] = count
        detection["failed"] = False
    return new_frame


st.title("Track people in a video stream")
st.caption(
    "Press START and allow camera access. A green box marks each person "
    "detected in the current frame."
)

try:
    model = load_model()
except Exception:
    logger.exception("Could not load the detection model")
    st.error(
        "The detection model could not be loaded. The server downloads it from "
        "GitHub the first time, so check its internet connection, then reload "
        "this page to try again. The server log has the details."
    )
    st.stop()

num_people_placeholder = st.empty()
update_connect_deadline()
connect_deadline = st.session_state.get("connect_deadline")
if connect_deadline is None:
    num_people_placeholder.info(CAMERA_HELP)
elif time.monotonic() < connect_deadline:
    num_people_placeholder.info("Connecting to the video stream...")
else:
    num_people_placeholder.warning(CONNECTION_HELP)

ctx = webrtc_streamer(
    key=STREAM_KEY,
    video_frame_callback=boundingbox_frame_callback,
    rtc_configuration={"iceServers": get_ice_servers()},
    media_stream_constraints={"video": True, "audio": False},
)

# A blocked connection may never leave this state, so explain it after a while.
# Reading st.session_state also lets Streamlit end this run if a newer one started.
while ctx.state.signalling and time.monotonic() < st.session_state.get("connect_deadline", 0):
    time.sleep(0.1)
if ctx.state.signalling:
    num_people_placeholder.warning(CONNECTION_HELP)

# While the stream plays, keep the script running and show the latest count,
# or an error while detection is failing.
# Pressing Stop reruns the script, which ends this loop.
last_shown = None
while ctx.state.playing:
    with detection_lock:
        latest = dict(detection)
    if latest != last_shown:
        if latest["failed"]:
            num_people_placeholder.error(
                "People detection isn't working right now, so the video has no "
                "boxes and no count. The app keeps trying. If this message "
                "stays, check the server log for the details."
            )
        else:
            num_people_placeholder.write(f"People detected: {latest['count']}")
        last_shown = latest
    time.sleep(0.1)
