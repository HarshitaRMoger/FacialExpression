import os
import numpy as np
import cv2
from tensorflow.keras.utils import to_categorical

def load_data(data_dir):
    data = []
    labels = []

    # Auto-detect emotion subfolders
    emotions = sorted([f for f in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, f))])
    print("Emotions detected:", emotions)

    for i, emotion in enumerate(emotions):
        path = os.path.join(data_dir, emotion)
        for img_name in os.listdir(path):
            img_path = os.path.join(path, img_name)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            img = cv2.resize(img, (48,48))
            data.append(img)
            labels.append(i)

    data = np.array(data, dtype='float32') / 255.0
    data = np.expand_dims(data, axis=-1)
    labels = to_categorical(labels, num_classes=len(emotions))

    return data, labels
