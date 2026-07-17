import os
import cv2
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, BatchNormalization
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from datetime import datetime
import json

# ==========================
# 🔹 PATH SETUP
# ==========================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(BASE_DIR, "dataset", "GTSRB", "train")
MODEL_DIR = os.path.join(BASE_DIR, "models", "optimized_cnn")

os.makedirs(MODEL_DIR, exist_ok=True)

IMG_SIZE = 64
NUM_CLASSES = 43

print("Loading images from:", DATASET_DIR)

# ==========================
# 🔹 LOAD DATA DIRECTLY FROM FOLDERS
# ==========================

X = []
y = []

for class_id in range(NUM_CLASSES):
    class_path = os.path.join(DATASET_DIR, str(class_id))

    if not os.path.exists(class_path):
        continue

    for img_name in os.listdir(class_path):
        img_path = os.path.join(class_path, img_name)

        img = cv2.imread(img_path)
        if img is None:
            continue

        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        X.append(img)
        y.append(class_id)

X = np.array(X, dtype="float32")
y = np.array(y)

print("Total images loaded:", len(X))

# Normalize
X = X / 255.0

# One-hot encoding
y = tf.keras.utils.to_categorical(y, NUM_CLASSES)

# Train / Validation split
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, shuffle=True
)

print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))

# ==========================
# 🔹 MODEL ARCHITECTURE
# ==========================

model = Sequential([

    Conv2D(32, (3,3), activation='relu', padding='same', input_shape=(64,64,3)),
    BatchNormalization(),
    MaxPooling2D(2,2),

    Conv2D(64, (3,3), activation='relu', padding='same'),
    BatchNormalization(),
    MaxPooling2D(2,2),

    Conv2D(128, (3,3), activation='relu', padding='same'),
    BatchNormalization(),
    MaxPooling2D(2,2),

    Conv2D(256, (3,3), activation='relu', padding='same'),
    BatchNormalization(),
    GlobalAveragePooling2D(),

    Dense(256, activation='relu'),
    Dropout(0.5),

    Dense(NUM_CLASSES, activation='softmax')
])

model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ==========================
# 🔹 CALLBACKS
# ==========================

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
MODEL_PATH = os.path.join(MODEL_DIR, f"gtsrb_clean_64x64_{timestamp}.h5")

early_stop = EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True
)

checkpoint = ModelCheckpoint(
    MODEL_PATH,
    monitor='val_accuracy',
    save_best_only=True,
    verbose=1
)

# ==========================
# 🔹 TRAIN MODEL
# ==========================

print("Training started...")

history = model.fit(
    X_train, y_train,
    epochs=25,
    batch_size=64,
    validation_data=(X_val, y_val),
    callbacks=[early_stop, checkpoint],
    verbose=1
)

print("Training completed.")

# ==========================
# 🔹 SAVE METADATA
# ==========================

config = {
    "model_type": "Clean 64x64 CNN",
    "input_shape": "64x64x3",
    "num_classes": NUM_CLASSES,
    "epochs": 25,
    "batch_size": 64
}

config_path = os.path.join(MODEL_DIR, "training_config.json")

with open(config_path, "w") as f:
    json.dump(config, f, indent=4)

print("Model saved at:", MODEL_PATH)
print("✅ Clean training finished successfully.")