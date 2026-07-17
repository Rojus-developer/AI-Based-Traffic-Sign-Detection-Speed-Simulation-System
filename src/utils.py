import cv2
import numpy as np
import time
import joblib
from tensorflow.keras.models import load_model


# -------------------------------------------------------------------------
# Small helper to load both the trained model and the label encoder
# (used during video testing and real-time webcam detection).
# -------------------------------------------------------------------------
def load_model_and_encoder(model_path, encoder_path):
    try:
        model = load_model(model_path)
        encoder = joblib.load(encoder_path)
        return model, encoder
    except Exception as e:
        print(f"[ERROR] Could not load model or encoder: {e}")
        return None, None


# -------------------------------------------------------------------------
# Preprocess a single frame for prediction.
# This is the same resizing + normalization done during training.
# -------------------------------------------------------------------------
def preprocess_frame(frame, target_size=(32, 32)):
    try:
        img = cv2.resize(frame, target_size)
        img = img.astype("float32") / 255.0
        return img.reshape(1, target_size[0], target_size[1], 3)
    except Exception as e:
        print(f"[WARNING] Frame preprocessing failed: {e}")
        return None


# -------------------------------------------------------------------------
# For real-time detection, predictions may jump around.
# Averaging a few confidence scores helps with stability.
# -------------------------------------------------------------------------
class SmoothConfidence:
    def __init__(self, window=5):
        self.window = window
        self.values = []

    def update(self, val):
        self.values.append(val)
        if len(self.values) > self.window:
            self.values.pop(0)
        return np.mean(self.values)


# -------------------------------------------------------------------------
# Drawing function for visualization: prints label + confidence on frame.
# -------------------------------------------------------------------------
def annotate_frame(frame, label, confidence, color=(0, 255, 0)):
    text = f"{label} ({confidence:.2f})"
    cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                0.9, color, 2)
    return frame


# -------------------------------------------------------------------------
# Simple FPS counter (useful for checking real-time performance).
# -------------------------------------------------------------------------
class FPSCounter:
    def __init__(self):
        self.last_time = time.time()
        self.fps = 0

    def update(self):
        now = time.time()
        dt = now - self.last_time
        self.last_time = now
        if dt > 0:
            self.fps = 1.0 / dt
        return self.fps

    def draw(self, frame):
        cv2.putText(frame, f"FPS: {self.fps:.1f}",
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 255, 0), 2)
        return frame
