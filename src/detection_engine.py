import os
import cv2
import numpy as np
import tensorflow as tf
import time
from collections import deque

# ==========================
# PATH SETUP
# ==========================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "models", "optimized_cnn")

model_files = [f for f in os.listdir(MODEL_DIR) if f.endswith(".h5")]
model_files.sort()

if not model_files:
    raise FileNotFoundError("No .h5 model files found in: " + MODEL_DIR)

MODEL_PATH = os.path.join(MODEL_DIR, model_files[-1])

print("Loading model:", MODEL_PATH)
model = tf.keras.models.load_model(MODEL_PATH)
print("✅ Model loaded successfully!")

# ==========================
# CLASS NAMES
# ==========================

CLASS_NAMES = {
    0:"20 km/h",1:"30 km/h",2:"50 km/h",3:"60 km/h",4:"70 km/h",
    5:"80 km/h",6:"End 80 km/h",7:"100 km/h",8:"120 km/h",
    9:"No passing",10:"No passing trucks",11:"Right-of-way",
    12:"Priority road",13:"Yield",14:"Stop",15:"No vehicles",
    16:"No trucks",17:"No entry",18:"General caution",
    19:"Dangerous curve left",20:"Dangerous curve right",
    21:"Double curve",22:"Bumpy road",23:"Slippery road",
    24:"Road narrows",25:"Road work",26:"Traffic signals",
    27:"Pedestrians",28:"Children crossing",29:"Bicycles crossing",
    30:"Ice/Snow",31:"Wild animals",32:"End speed limits",
    33:"Turn right",34:"Turn left",35:"Ahead only",
    36:"Straight or right",37:"Straight or left",
    38:"Keep right",39:"Keep left",40:"Roundabout",
    41:"End no passing",42:"End no passing trucks"
}

# ==========================
# PARAMETERS
# ==========================

CONF_THRESHOLD = 30
HISTORY_SIZE = 5

prediction_history = deque(maxlen=HISTORY_SIZE)

tracker = None
tracking = False

# ==========================
# MAIN DETECTION ENGINE
# ==========================

def run_detection(source=0, save_output=False, output_path=None):

    global tracker, tracking

    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print("❌ Cannot open source")
        return

    writer = None

    if save_output and output_path:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        fps = int(cap.get(cv2.CAP_PROP_FPS)) or 20
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

    vehicle_speed = 100
    prev_time = time.time()  # FIX: was 0, caused bad FPS on first frame

    print("🎥 Detection started. Press 'q' to exit.")

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        display_frame = frame.copy()

        best_label = None
        best_conf = 0
        best_box = None

        # ==========================
        # TRACKING MODE
        # ==========================

        if tracking and tracker is not None:

            success, box = tracker.update(frame)

            if success:

                x, y, w, h = [int(v) for v in box]

                roi = frame[y:y+h, x:x+w]

                try:
                    roi = cv2.resize(roi, (64, 64))
                except Exception:
                    tracking = False
                    tracker = None
                    continue

                roi = roi.astype("float32") / 255.0
                roi = np.expand_dims(roi, axis=0)

                preds = model.predict(roi, verbose=0)

                class_idx = int(np.argmax(preds))
                confidence = float(np.max(preds) * 100)

                best_label = CLASS_NAMES.get(class_idx, "Unknown")
                best_box = (x, y, w, h)
                best_conf = confidence

            else:
                # Tracker lost the sign — fall back to HSV detection
                tracking = False
                tracker = None

        # ==========================
        # HSV SIGN DETECTION
        # ==========================

        if not tracking:

            scales = [1.0, 1.3, 1.6]
            candidates = []

            for scale in scales:

                scaled_frame = cv2.resize(frame, None, fx=scale, fy=scale)
                hsv = cv2.cvtColor(scaled_frame, cv2.COLOR_BGR2HSV)

                lower_red1  = np.array([0,   70,  70])
                upper_red1  = np.array([15, 255, 255])
                lower_red2  = np.array([155, 70,  70])
                upper_red2  = np.array([180, 255, 255])
                lower_blue  = np.array([85,  60,  60])
                upper_blue  = np.array([135, 255, 255])
                lower_white = np.array([0,   0,  180])
                upper_white = np.array([180, 30, 255])

                mask_red   = cv2.inRange(hsv, lower_red1, upper_red1) + cv2.inRange(hsv, lower_red2, upper_red2)
                mask_blue  = cv2.inRange(hsv, lower_blue,  upper_blue)
                mask_white = cv2.inRange(hsv, lower_white, upper_white)
                mask       = mask_red + mask_blue + mask_white

                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

                for cnt in contours:

                    area = cv2.contourArea(cnt)
                    if area < 150:
                        continue

                    x, y, w, h = cv2.boundingRect(cnt)

                    # Draw candidate box at correct unscaled coordinates
                    cv2.rectangle(display_frame,
                                  (int(x/scale), int(y/scale)),
                                  (int((x+w)/scale), int((y+h)/scale)),
                                  (255, 0, 0), 1)

                    # Clamp to frame bounds after unscaling
                    ox = max(0, int(x / scale))
                    oy = max(0, int(y / scale))
                    ow = min(int(w / scale), frame.shape[1] - ox)
                    oh = min(int(h / scale), frame.shape[0] - oy)

                    roi = frame[oy:oy+oh, ox:ox+ow]

                    try:
                        roi = cv2.resize(roi, (64, 64))
                    except Exception:
                        continue

                    roi = roi.astype("float32") / 255.0
                    candidates.append((roi, ox, oy, ow, oh))

            # ONE batch predict for all candidates across all scales
            if candidates:

                batch     = np.stack([c[0] for c in candidates], axis=0)
                all_preds = model.predict(batch, verbose=0)

                for i, (roi, ox, oy, ow, oh) in enumerate(candidates):

                    confidence = float(np.max(all_preds[i]) * 100)
                    class_idx  = int(np.argmax(all_preds[i]))

                    if confidence > best_conf and confidence > 10:
                        best_conf  = confidence
                        best_label = CLASS_NAMES.get(class_idx, "Unknown")
                        best_box   = (ox, oy, ow, oh)

            if best_box and best_conf > CONF_THRESHOLD:

                x, y, w, h = best_box
                tracker = cv2.legacy.TrackerKCF_create()
                tracker.init(frame, (x, y, w, h))
                tracking = True

        # ==========================
        # TEMPORAL SMOOTHING
        # ==========================

        if best_conf > CONF_THRESHOLD:
            prediction_history.append(best_label)

        stable_label = None

        if len(prediction_history) == HISTORY_SIZE:
            stable_label = max(set(prediction_history),
                               key=prediction_history.count)

        # ==========================
        # SPEED CONTROL
        # ==========================

        speed_step = 3

        if stable_label and "km/h" in stable_label:

            value = stable_label.split()[0]

            if value.isdigit():

                target = int(value)

                if vehicle_speed > target:
                    vehicle_speed -= speed_step
                elif vehicle_speed < target:
                    vehicle_speed += speed_step

        if stable_label and "End" in stable_label:
            vehicle_speed = 100

        # ==========================
        # FPS
        # ==========================

        curr = time.time()
        diff = curr - prev_time
        fps  = 1 / diff if diff > 0 else 0
        prev_time = curr

        # ==========================
        # DRAW RESULTS
        # ==========================

        if best_box:
            x, y, w, h = best_box
            cv2.rectangle(display_frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

        cv2.putText(display_frame,
                    f"Sign: {stable_label if stable_label else 'Detecting...'}",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

        cv2.putText(display_frame,
                    f"Confidence: {best_conf:.1f}%",
                    (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

        cv2.putText(display_frame,
                    f"Vehicle Speed: {vehicle_speed} km/h",
                    (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

        cv2.putText(display_frame,
                    f"FPS: {int(fps)}",
                    (20, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)

        cv2.imshow("Traffic Sign Detection", display_frame)

        if writer:
            writer.write(display_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()

    if writer:
        writer.release()

    cv2.destroyAllWindows()

    