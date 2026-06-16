import os
import av
import cv2
import numpy as np
import streamlit as st
from streamlit_webrtc import VideoProcessorBase, webrtc_streamer
from ultralytics import YOLO

WEIGHTS = os.environ.get("WEIGHTS", "runs/detect/runs/wood_defects_v3-6/weights/best.pt")
COLORS = {
    0: (255, 80, 80),
    1: (80, 255, 80),
    2: (80, 80, 255),
    3: (255, 165, 0),
    4: (255, 80, 255),
}
CLASSES = ["scratch", "color", "hole", "liquid", "combined"]

@st.cache_resource
def load_model():
    return YOLO(WEIGHTS)

def draw_detections(img, results):
    output = img.copy()
    defects = []
    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf_score = float(box.conf[0])
        cls = int(box.cls[0])
        label = f"{CLASSES[cls]} {conf_score:.2f}"
        color = COLORS.get(cls, (200, 200, 200))
        cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
        cv2.putText(output, label, (x1, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        defects.append({"type": CLASSES[cls], "confidence": round(conf_score, 2)})
    return output, defects

class DefectDetector(VideoProcessorBase):
    def __init__(self):
        self.model = load_model()
        self.conf = 0.4
        self.iou = 0.4

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")
        results = self.model(img, conf=self.conf, iou=self.iou)[0]
        output, defects = draw_detections(img, results)

        status = f"FAIL - {len(defects)} defect(s)" if defects else "PASS"
        color = (0, 0, 255) if defects else (0, 200, 0)
        cv2.putText(output, status, (10, 36),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)

        return av.VideoFrame.from_ndarray(output, format="bgr24")

# --- UI ---
st.set_page_config(page_title="Wood Defect Detection", layout="wide")
st.title("Manufacturing Defect Detection")
st.caption("YOLOv8 · MVTec Wood Dataset")

with st.sidebar:
    st.header("Settings")
    conf = st.slider("Confidence threshold", 0.1, 0.9, 0.4, 0.05)
    iou  = st.slider("IOU threshold (overlap)", 0.1, 0.9, 0.4, 0.05)
    st.markdown("---")
    st.markdown("**Defect classes**")
    for c in CLASSES:
        st.markdown(f"- {c}")

tab_upload, tab_live = st.tabs(["Upload Image", "Live Camera"])

with tab_upload:
    uploaded = st.file_uploader("Upload a wood surface image", type=["jpg", "jpeg", "png"])
    if uploaded:
        file_bytes = np.frombuffer(uploaded.read(), np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        model = load_model()
        results = model(img, conf=conf, iou=iou)[0]
        result_img, defects = draw_detections(img, results)
        result_rgb = cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB)

        col1, col2 = st.columns(2)
        col1.subheader("Original")
        col1.image(img_rgb, use_container_width=True)
        col2.subheader("Detected")
        col2.image(result_rgb, use_container_width=True)

        st.divider()

        if defects:
            st.error(f"FAIL — {len(defects)} defect(s) found")
            cols = st.columns(len(defects))
            for i, d in enumerate(defects):
                cols[i].metric(d["type"], f"{d['confidence']*100:.0f}%", "confidence")
        else:
            st.success("PASS — No defects detected")

with tab_live:
    st.info("Allow camera access when prompted by your browser. Detections are drawn in real time.")
    ctx = webrtc_streamer(
        key="defect-live",
        video_processor_factory=DefectDetector,
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
    )
    if ctx.video_processor:
        ctx.video_processor.conf = conf
        ctx.video_processor.iou = iou
