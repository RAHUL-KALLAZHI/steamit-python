# AI Vision App

A Streamlit-based application for real-time object detection using YOLOv8.

## Features

- **Image Detection**: Upload images and detect objects with configurable confidence threshold.
- **Webcam Detection**: Real-time object detection using your webcam.
- **Statistics**: View detection statistics including total objects and counts by class.

## Installation

1. Clone the repository:

   ```
   git clone https://github.com/RAHUL-KALLAZHI/steamit-python.git
   cd steamit-python
   ```

2. Create a virtual environment and activate it:

   ```
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. Install dependencies:

   ```
   pip install -r requirements.txt
   ```

   Note: Ensure you have the required packages installed, including Streamlit, ultralytics (for YOLOv8), PIL, numpy, streamlit-webrtc, and streamlit-autorefresh.

## Usage

Run the Streamlit app:

```
streamlit run app.py
```

Navigate to the sidebar to select between Image Detection and Webcam Detection.

## Project Structure

- `app.py`: Main Streamlit application entry point.
- `pages/`: Contains individual pages for different features.
  - `1_Image_Detection.py`: Image upload and detection.
  - `2_Webcam_Detection.py`: Webcam-based real-time detection.
- `core/`: Core modules.
  - `model_loader.py`: Handles model loading.
  - `utils.py`: Utility functions for detection statistics.
- `detector.py`, `model.py`, `train.py`: Additional scripts for detection, model management, and training.
- `yolov8n.pt`: Pre-trained YOLOv8 model weights.
- `requirements.txt`: Python dependencies.

## Requirements

- Python 3.7+
- Streamlit
- ultralytics (YOLOv8)
- PIL (Pillow)
- numpy
- streamlit-webrtc
- streamlit-autorefresh

## License

This project is open-source. Please refer to the repository for licensing details.
