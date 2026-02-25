import streamlit as st
from PIL import Image
import numpy as np
from ultralytics import YOLO

# -------------------- PAGE CONFIG --------------------
st.set_page_config(
    page_title="YOLOv8 Object Detection",
    page_icon="🚀",
    layout="wide"
)

# -------------------- LOAD MODEL (CACHED) --------------------
@st.cache_resource
def load_model():
    return YOLO("yolov8n.pt")

model = load_model()

# -------------------- SIDEBAR --------------------
st.sidebar.title("⚙️ Settings")
confidence = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.1,
    max_value=1.0,
    value=0.5,
    step=0.05
)

st.sidebar.markdown("---")
st.sidebar.info("Model: YOLOv8 Nano")

# -------------------- MAIN TITLE --------------------
st.markdown("<h1 style='text-align: center;'>🚀 Object Detection using YOLOv8</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center;'>Upload an image and detect objects instantly</p>", unsafe_allow_html=True)

st.markdown("---")

# -------------------- FILE UPLOAD --------------------
uploaded_file = st.file_uploader("📤 Upload Image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    image = Image.open(uploaded_file)
    image_np = np.array(image)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("🖼 Original Image")
        st.image(image, width=500)

    with col2:
        st.subheader("🔍 Detection Result")

        with st.spinner("Running detection..."):
            results = model(image_np, conf=confidence)
            result_img = results[0].plot()

        st.image(result_img, width=500)

        detected_classes = [
            model.names[int(cls)] for cls in results[0].boxes.cls
        ]

        if detected_classes:
            st.success(f"Detected: {', '.join(set(detected_classes))}")
        else:
            st.warning("No objects detected.")

st.markdown("---")
st.caption("Built with Streamlit + YOLOv8")