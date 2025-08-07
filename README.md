# Drowsiness Detection System 🚨😴

A real-time drowsiness detection system using computer vision and facial landmark analysis. The system continuously monitors the user's eye aspect ratio (EAR) to detect signs of fatigue and triggers an alert if drowsiness is detected.

## 🔍 Features

- Real-time detection using webcam
- Eye Aspect Ratio (EAR) based drowsiness detection
- Alerts the user with a beep sound when drowsiness is detected
- Uses facial landmarks from dlib for accurate eye tracking

## 🧠 How It Works

The system uses the Eye Aspect Ratio (EAR) to measure how open or closed the eyes are:

- If EAR falls below a threshold (`0.3`) for a certain number of frames (`48`), it concludes that the user is drowsy.
- A beep sound is played to alert the user.

## 📦 Dependencies

Make sure you have the following Python packages installed:

```bash
pip install opencv-python dlib imutils scipy
