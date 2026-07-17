import pickle
import os
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR,"models","optimized_cnn")

history_file = None

for file in os.listdir(MODEL_DIR):
    if file.endswith("training_history.pkl"):
        history_file = os.path.join(MODEL_DIR,file)

if history_file is None:
    print("History file not found")
    exit()

with open(history_file,"rb") as f:
    history = pickle.load(f)

# Accuracy
plt.figure()
plt.plot(history["accuracy"])
plt.plot(history["val_accuracy"])
plt.title("Model Accuracy")
plt.ylabel("Accuracy")
plt.xlabel("Epoch")
plt.legend(["Train","Validation"])
plt.savefig("outputs/accuracy_graph.png")

# Loss
plt.figure()
plt.plot(history["loss"])
plt.plot(history["val_loss"])
plt.title("Model Loss")
plt.ylabel("Loss")
plt.xlabel("Epoch")
plt.legend(["Train","Validation"])
plt.savefig("outputs/loss_graph.png")

print("Graphs generated successfully")