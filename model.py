# model.py

import joblib
import numpy as np

def load_model():
    return joblib.load("model.pkl")

def predict_price(area, bedrooms):
    model = load_model()
    input_data = np.array([[area, bedrooms]])
    prediction = model.predict(input_data)
    return prediction[0]