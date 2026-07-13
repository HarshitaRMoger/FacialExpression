# Facial Expression Recognition System

A real-time facial emotion recognition system built with Python, OpenCV, CNN, and Keras.
This project detects faces from a live webcam feed and classifies them into 7 emotions in real time.

## Features

* Detects faces from webcam input
* Classifies 7 emotions:

  * Angry
  * Disgust
  * Fear
  * Happy
  * Neutral
  * Sad
  * Surprise
* Displays bounding boxes and emotion labels on live video
* Built for real-time inference using OpenCV
* Uses CNN-based deep learning for emotion classification

## Tech Stack

* Python
* OpenCV
* Keras
* TensorFlow
* CNN
* NumPy

## Project Structure

```bash
FacialExpression/
├── src/
│   ├── load_data.py
│   ├── model.py
│   ├── predict_image.py
│   ├── real_time_emotion.py
│   └── train.py
├── dataset/
└── README.md
```

## How It Works

1. Webcam captures live video frames
2. OpenCV detects the face in each frame
3. The face image is preprocessed
4. CNN model predicts the emotion
5. The predicted label is shown on the screen in real time

## Installation

Clone the repository:

```bash
git clone https://github.com/HarshitaRMoger/FacialExpression.git
cd FacialExpression
```

Create and activate a virtual environment:

```bash
python -m venv venv
```

Activate it:

```bash
# Windows
venv\Scripts\activate

# Linux / Mac
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

### Train the model

```bash
python src/train.py
```

### Run real-time emotion detection

```bash
python src/real_time_emotion.py
```

### Predict emotion from an image

```bash
python src/predict_image.py
```

## Dataset

The model is trained on a facial expression dataset containing 7 emotion classes.

## Results

* Real-time facial emotion recognition
* Fast inference for webcam-based detection
* Useful for emotion-aware applications, smart interfaces, and user behavior analysis

## Future Improvements

* Improve accuracy with larger datasets
* Add support for multiple faces
* Deploy as a web app
* Add voice emotion detection for multimodal analysis

## Screenshots

Add screenshots or GIFs of the webcam prediction output here.

## Author

**Harshita Ramakrishna Moger**
GitHub: [HarshitaRMoger](https://github.com/HarshitaRMoger)
