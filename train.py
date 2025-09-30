from load_data import load_data
from model import create_model
from tensorflow.keras.callbacks import ModelCheckpoint
import os

# Auto-detect train and test folders
dataset_path = 'fer2013'
train_folder = None
test_folder = None

for folder in os.listdir(dataset_path):
    folder_path = os.path.join(dataset_path, folder)
    if os.path.isdir(folder_path):
        if 'train' in folder.lower():
            train_folder = folder_path
        elif 'test' in folder.lower():
            test_folder = folder_path

if train_folder is None or test_folder is None:
    raise Exception("Cannot find train/test folders in fer2013")

print("Training folder:", train_folder)
print("Test folder:", test_folder)

# Load data
train_data, train_labels = load_data(train_folder)
test_data, test_labels = load_data(test_folder)

# Build model
model = create_model()

# Save best model
checkpoint = ModelCheckpoint('emotion_model.h5', monitor='val_loss', save_best_only=True, mode='min')

# Train model
model.fit(train_data, train_labels,
          validation_data=(test_data, test_labels),
          epochs=10,
          batch_size=64,
          callbacks=[checkpoint])