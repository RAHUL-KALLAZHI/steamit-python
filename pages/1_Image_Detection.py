import streamlit as st
from PIL import Image
import numpy as np
from core.model_loader import load_model
from core.utils import get_detection_stats

st.title("🖼 Image Object Detection")

model = load_model()

confidence = st.sidebar.slider(
    "Confidence Threshold",
    0.1, 1.0, 0.5, 0.05
)

uploaded_file = st.file_uploader("Upload Image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    image = Image.open(uploaded_file)
    image_np = np.array(image)

    col1, col2 = st.columns(2)

    with col1:
        st.image(image, caption="Original Image", width=500)

    with col2:
        with st.spinner("Detecting..."):
            results = model(image_np, conf=confidence, verbose=False)
            result_img = results[0].plot()
            total, counts = get_detection_stats(results, model)

        st.image(result_img, caption="Detection Result", width=500)

        st.subheader("📊 Detection Statistics")

        if total > 0:
            col1, col2 = st.columns(2)

            with col1:
                st.metric("Total Objects", total)

            with col2:
                for cls, count in counts.items():
                    st.write(f"**{cls}**: {count}")
        else:
            st.info("No objects detected.")