import numpy as np
import os

X = []
y = []

label_map = {
    "idle": 0,
    "jump": 1
}

for label_name, label_id in label_map.items():
    folder_path = f"data/{label_name}"
    for filename in os.listdir(folder_path):
        if filename.endswith(".npy"):
            data_path = os.path.join(folder_path, filename)
            data = np.load(data_path)
            X.append(data)
            y.append(label_id)

X = np.array(X)
y = np.array(y)

np.save("X.npy", X)
np.save("y.npy", y)

print("X shape:", X.shape)
print("y shape:", y.shape)