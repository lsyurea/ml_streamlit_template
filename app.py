'''
This script defines the UI for Streamlit app
'''
import threading
import time

import streamlit as st
import torch
import cv2
from streamlit_webrtc import webrtc_streamer
from PIL import Image
import av

st.set_page_config(page_title="People Tracker", page_icon="👥")


@st.cache_resource
def load_model():
    '''
    Load YOLOv5 once per server process instead of on every rerun
    '''
    return torch.hub.load('ultralytics/yolov5', 'yolov5s')


# The frame callback runs in streamlit-webrtc's worker thread, where
# st.session_state isn't available, so it hands the count to the script
# through this lock-protected holder, which the loop at the bottom polls.
count_lock = threading.Lock()
people_count = {"value": 0}


def boundingbox_frame_callback(frame):
    '''
    Create bounding boxes around people in the frame
    '''
    img = frame.to_ndarray(format="bgr24")
    # Convert frame to PIL image
    image = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    # Perform detection
    with torch.amp.autocast('cuda'):
        results = model(image)
    # Filter results for people (class 0 in COCO dataset)
    people = results.xyxy[0][results.xyxy[0][:, -1] == 0]
    # Draw bounding boxes and count people
    with count_lock:
        people_count["value"] = len(people)
    for *box, conf, cls in people:
        cv2.rectangle(img,
                      (int(box[0]),
                       int(box[1])),
                      (int(box[2]),
                       int(box[3])),
                      (0, 255, 0), 2)
    return av.VideoFrame.from_ndarray(img, format="bgr24")


model = load_model()
st.title("Track people in a video stream")
st.caption(
    "Press START and allow camera access. A green box marks each person "
    "detected in the current frame."
)

num_people_placeholder = st.empty()
num_people_placeholder.info("The people count will appear here when the stream starts.")

ctx = webrtc_streamer(
    key="example",
    video_frame_callback=boundingbox_frame_callback,
    rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
    media_stream_constraints={"video": True, "audio": False},
)

# While the stream plays, keep the script running and show the latest count.
# Pressing Stop reruns the script, which ends this loop.
last_shown = None
while ctx.state.playing:
    with count_lock:
        count = people_count["value"]
    if count != last_shown:
        num_people_placeholder.write(f"People detected: {count}")
        last_shown = count
    time.sleep(0.1)
