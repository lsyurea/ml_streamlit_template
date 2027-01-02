'''
This script defines the UI for Streamlit app
'''
import logging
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
num_people_placeholder.info("The people count will appear here when the stream starts.")

ctx = webrtc_streamer(
    key="example",
    video_frame_callback=boundingbox_frame_callback,
    rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
    media_stream_constraints={"video": True, "audio": False},
)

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
