

import os
import cv2
import numpy as np
from tqdm import tqdm
from sklearn.preprocessing import LabelEncoder
import joblib

# Path where the raw GTSRB dataset sits.
# (I kept this absolute path because the rest of the project depends on it.)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_PATH = os.path.join(BASE_DIR, "dataset", "GTSRB", "train")

# Folder where all intermediate outputs will be dropped.
OUTPUT_PATH = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_PATH, exist_ok=True)

# The CNN expects everything to be resized to 32×32. 
# GTSRB images vary a lot in size, so fixing them helps keep the model simple.
IMG_SIZE = (32, 32)


def load_and_preprocess_data():
    """
    Loads the GTSRB training set, resizes images, normalizes them, 
    and converts class labels into integer-encoded values.

    This step usually takes a bit of time because the dataset is big,
    so tqdm progress bars really help keep track of the loop.
    """
    images = []
    labels = []

    print("🔄 Loading and preprocessing GTSRB dataset...")

    # Each folder inside the dataset corresponds to a traffic sign class
    # (named 00000, 00001, … up to 00042). I'm looping through all of them.
    for class_folder in tqdm(os.listdir(DATASET_PATH)):
        class_path = os.path.join(DATASET_PATH, class_folder)

        # Skip anything that isn't actually a folder (just being defensive).
        if not os.path.isdir(class_path):
            continue

        # Walk through every image inside the class folder.
        for img_file in os.listdir(class_path):
            img_path = os.path.join(class_path, img_file)

            try:
                # Reading with OpenCV. Occasionally GTSRB has a few corrupted files.
                img = cv2.imread(img_path)
                if img is None:
                    # If OpenCV can't load it, just move on. No point breaking the loop.
                    continue

                # Resize images to a fixed shape so the model won’t complain.
                img = cv2.resize(img, IMG_SIZE)

                # Convert pixel values to 0–1 range.
                img = img / 255.0

                images.append(img)
                labels.append(class_folder)

            except Exception as e:
                # If any weird image slips through, just skip and keep going.
                print(f"⚠️ Skipping {img_file}: {e}")

    images = np.array(images, dtype=np.float32)
    labels = np.array(labels)

    print(f"✅ Loaded {len(images)} images.")

    # Convert folder names (strings) into integer class IDs.
    # I'll need this encoder later during testing and real-time inference.
    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(labels)

    # Saving encoder so the same label mapping is reused everywhere.
    joblib.dump(encoder, os.path.join(OUTPUT_PATH, "label_encoder.pkl"))

    # Dumping preprocessed arrays — these speed up training a lot,
    # so we don’t have to reprocess images every time.
    np.save(os.path.join(OUTPUT_PATH, "X_data.npy"), images)
    np.save(os.path.join(OUTPUT_PATH, "y_labels.npy"), y_encoded)

    print(f"💾 Saved preprocessed data in '{OUTPUT_PATH}' folder.")
    print("🎯 Preprocessing complete! Ready for CNN model training.")


if __name__ == "__main__":
    load_and_preprocess_data()
