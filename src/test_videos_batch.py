import os
import cv2
import numpy as np
import tensorflow as tf
import pickle

# -------------------------------
# PATHS
# -------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "outputs", "gtsrb_cnn_model.h5")
ENCODER_PATH = os.path.join(BASE_DIR, "outputs", "label_encoder.pkl")
TEST_VIDEOS_DIR = os.path.join(BASE_DIR, "dataset", "test_videos")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs", "video_results")

os.makedirs(OUTPUT_DIR, exist_ok=True)

IMG_SIZE = (32, 32)

# -------------------------------
# LOAD MODEL & LABEL ENCODER
# -------------------------------
print("🔄 Loading model and label encoder...")
model = tf.keras.models.load_model(MODEL_PATH)

with open(ENCODER_PATH, "rb") as f:
    label_encoder = pickle.load(f)

print("✅ Model & encoder loaded successfully!")


# -------------------------------
# FUNCTION: Predict frame
# -------------------------------
def predict_frame(frame):
    img = cv2.resize(frame, IMG_SIZE)
    img = img.astype("float32") / 255.0
    img = np.expand_dims(img, axis=0)

    pred = model.predict(img, verbose=0)
    class_idx = np.argmax(pred)
    label_text = label_encoder.inverse_transform([class_idx])[0]

    confidence = float(np.max(pred))
    return label_text, confidence


# -------------------------------
# PROCESS ALL VIDEOS IN FOLDER
# -------------------------------
videos = [f for f in os.listdir(TEST_VIDEOS_DIR) if f.lower().endswith((".mp4", ".avi", ".mov"))]

if not videos:
    print("❌ No videos found in dataset/test_videos/")
    exit()

print(f"📁 Found {len(videos)} videos to test.\n")


for video_name in videos:
    print(f"🎬 Processing: {video_name}")

    input_path = os.path.join(TEST_VIDEOS_DIR, video_name)
    output_path = os.path.join(OUTPUT_DIR, video_name.replace(".mp4", "_output.mp4"))

    cap = cv2.VideoCapture(input_path)

    if not cap.isOpened():
        print(f"⚠️ Could not open: {video_name}")
        continue

    # Get original video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Output video writer
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        label_text, confidence = predict_frame(frame)

        # Draw prediction text
        text = f"{label_text} ({confidence*100:.1f}%)"
        cv2.putText(frame, text, (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1,
                    (0, 255, 0), 2)

        out.write(frame)
        frame_count += 1

    cap.release()
    out.release()

    print(f"✅ Saved output: {output_path}  |  Frames: {frame_count}\n")


print("🎉 Batch video testing complete!")
print(f"📂 All results saved in: {OUTPUT_DIR}")
