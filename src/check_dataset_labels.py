import numpy as np
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
Y_PATH = os.path.join(BASE_DIR, "outputs", "y_labels.npy")

y = np.load(Y_PATH)

print("Unique labels in dataset:", np.unique(y))
print("Total unique classes:", len(np.unique(y)))
