from ultralytics import YOLO
import streamlit as st

@st.cache_resource
def load_model():
    return YOLO("yolov8n.pt")