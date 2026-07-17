import pickle

ENCODER_PATH = r"D:\AI_Projects\AI_Road_Sign_Project\outputs\label_encoder.pkl"

with open(ENCODER_PATH, "rb") as f:
    label_encoder = pickle.load(f)

print("🔍 Number of labels:", len(label_encoder.classes_))
print("\n✅ First 10 labels:\n", list(label_encoder.classes_)[:10])
