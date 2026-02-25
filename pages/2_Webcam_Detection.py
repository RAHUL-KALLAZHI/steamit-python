import streamlit as st
import av
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, WebRtcMode
from core.model_loader import load_model
from core.utils import get_detection_stats
from streamlit_autorefresh import st_autorefresh

# ---------- Custom Styling ----------
st.markdown("""
<style>
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}
.metric-card {
    background-color: #1e1e1e;
    padding: 15px;
    border-radius: 12px;
    text-align: center;
    box-shadow: 0 4px 10px rgba(0,0,0,0.3);
}
.metric-title {
    font-size: 14px;
    color: #aaa;
}
.metric-value {
    font-size: 28px;
    font-weight: bold;
    color: #00ffcc;
}
</style>
""", unsafe_allow_html=True)

st.markdown("## 🤖 Real-Time Object Detection")
st.caption("Powered by YOLOv8")

# Auto refresh every 500ms
st_autorefresh(interval=500, key="stats_refresh")

model = load_model()

confidence = st.sidebar.slider(
    "Confidence Threshold",
    0.1, 1.0, 0.5, 0.05
)

# ---------- Video Processor ----------
class VideoProcessor(VideoProcessorBase):
    def __init__(self):
        self.total = 0
        self.counts = {}

    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")
        results = model(img, conf=confidence, verbose=False)

        total, counts = get_detection_stats(results, model)

        # Store locally (thread-safe for UI read)
        self.total = total
        self.counts = counts

        annotated = results[0].plot()
        return av.VideoFrame.from_ndarray(annotated, format="bgr24")

# ---------- Layout ----------
col_cam, col_stats = st.columns([2, 1])

with col_cam:
    ctx = webrtc_streamer(
        key="webcam",
        mode=WebRtcMode.SENDRECV,
        video_processor_factory=VideoProcessor,
        media_stream_constraints={"video": True, "audio": False},
    )

# ---------- Dashboard ----------
with col_stats:
    st.markdown("### 📊 Live Detection Stats")

    if ctx.video_processor:
        total = ctx.video_processor.total
        counts = ctx.video_processor.counts

        if total > 0:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Total Objects</div>
                <div class="metric-value">{total}</div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)

            for cls, count in counts.items():
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-title">{cls.capitalize()}</div>
                    <div class="metric-value">{count}</div>
                </div>
                """, unsafe_allow_html=True)

                st.markdown("<br>", unsafe_allow_html=True)
        else:
            st.info("No objects detected.")
    else:
        st.info("Start camera to see stats.")