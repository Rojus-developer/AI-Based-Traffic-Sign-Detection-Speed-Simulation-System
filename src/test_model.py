import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

MODEL_PATH = os.path.join(OUTPUT_DIR, "gtsrb_cnn_model.h5")
DATA_PATH_X = os.path.join(OUTPUT_DIR, "X_data.npy")
DATA_PATH_Y = os.path.join(OUTPUT_DIR, "y_labels.npy")
# ✅ Paths


# ✅ Load saved model and dataset
print("🔄 Loading model and dataset...")
model = load_model(MODEL_PATH)
X = np.load(DATA_PATH_X)
y = np.load(DATA_PATH_Y)

# ✅ Prepare dataset
y_categorical = to_categorical(y, num_classes=43)
X_train, X_val, y_train, y_val = train_test_split(X, y_categorical, test_size=0.2, random_state=42)

print(f"✅ Model and data loaded successfully.")
print(f"📊 Validation samples: {X_val.shape[0]}")

# ✅ Evaluate model
print("\n🚀 Evaluating model performance...")
val_loss, val_accuracy = model.evaluate(X_val, y_val, verbose=1)
print(f"\n✅ Validation Accuracy: {val_accuracy * 100:.2f}%")

# ✅ Predictions and report
y_pred = model.predict(X_val)
y_true = np.argmax(y_val, axis=1)
y_pred_classes = np.argmax(y_pred, axis=1)

# Classification report
report = classification_report(y_true, y_pred_classes, digits=4)
print("\n📋 Classification Report:\n")
print(report)

# ✅ Save report
report_path = os.path.join(OUTPUT_DIR, "classification_report.txt")
with open(report_path, "w") as f:
    f.write("Classification Report\n\n")
    f.write(report)
    f.write(f"\nValidation Accuracy: {val_accuracy * 100:.2f}%\n")
print(f"💾 Report saved to: {report_path}")

# ✅ Confusion matrix
print("\n📊 Generating confusion matrix...")
cm = confusion_matrix(y_true, y_pred_classes)
plt.figure(figsize=(12, 10))
sns.heatmap(cm, annot=False, cmap="Blues")
plt.title("Confusion Matrix - GTSRB CNN Model")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
conf_path = os.path.join(OUTPUT_DIR, "confusion_matrix.png")
plt.savefig(conf_path)
plt.close()
print(f"📉 Confusion matrix saved as: {conf_path}")

# ✅ Random prediction samples
print("\n🖼️ Saving random prediction samples...")
indices = np.random.choice(len(X_val), 16, replace=False)
plt.figure(figsize=(10, 10))
for i, idx in enumerate(indices):
    plt.subplot(4, 4, i + 1)
    plt.imshow(X_val[idx])
    plt.axis("off")
    true_label = np.argmax(y_val[idx])
    pred_label = np.argmax(y_pred[idx])
    color = "green" if true_label == pred_label else "red"
    plt.title(f"T:{true_label} | P:{pred_label}", color=color)
plt.suptitle("Random Predictions (T=True, P=Predicted)", fontsize=14)
pred_samples_path = os.path.join(OUTPUT_DIR, "sample_predictions.png")
plt.savefig(pred_samples_path)
plt.close()
print(f"🖼️ Sample predictions saved as: {pred_samples_path}")

print("\n🎯 Testing complete! Reports and visuals generated successfully.")


