import pickle
import numpy as np
from sklearn.preprocessing import LabelEncoder
import os
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

y_labels = np.load(os.path.join(BASE_DIR, "outputs", "y_labels.npy"))

print("Loaded labels:", y_labels.shape)

# Load your label data


# Create and fit label encoder
encoder = LabelEncoder()
encoder.fit(y_labels)

# Save the fixed encoder
with open(r"D:\AI_Projects\AI_Road_Sign_Project\outputs\label_encoder.pkl", "wb") as f:
    pickle.dump(encoder, f)

print("✅ Fixed label_encoder.pkl saved successfully!")
print(f"Total classes encoded: {len(encoder.classes_)}")
