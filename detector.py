from ultralytics import YOLO
import cv2
import numpy as np

# Load pretrained YOLOv8 model
model = YOLO("yolov8n.pt")  # nano model (fastest)

def detect_objects(image):
    results = model(image)
    
    annotated_frame = results[0].plot()
    detected_classes = [model.names[int(cls)] for cls in results[0].boxes.cls]
    
    return annotated_frame, detected_classes