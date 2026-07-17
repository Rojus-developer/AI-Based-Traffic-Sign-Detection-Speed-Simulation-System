import os
import cv2
import numpy as np
import tensorflow as tf

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(BASE_DIR, "dataset", "GTSRB", "train")
MODEL_DIR = os.path.join(BASE_DIR, "models", "optimized_cnn")

model_files = [f for f in os.listdir(MODEL_DIR) if f.endswith(".h5")]
latest_model = sorted(model_files)[-1]
MODEL_PATH = os.path.join(MODEL_DIR, latest_model)

print("Loading model:", MODEL_PATH)
model = tf.keras.models.load_model(MODEL_PATH)

IMG_SIZE = 64
NUM_CLASSES = 43

sample_images = []
sample_labels = []

# Load 5 images from each class
for class_id in range(NUM_CLASSES):
    class_path = os.path.join(DATASET_DIR, str(class_id))
    images = os.listdir(class_path)[:5]

    for img_name in images:
        img_path = os.path.join(class_path, img_name)
        img = cv2.imread(img_path)
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img = img.astype("float32") / 255.0
        sample_images.append(img)
        sample_labels.append(class_id)

sample_images = np.array(sample_images)

preds = model.predict(sample_images)
pred_classes = np.argmax(preds, axis=1)

print("Unique predicted classes:", np.unique(pred_classes))