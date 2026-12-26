

# 🌟 **Computer Vision Toolkit — OpenCV + MediaPipe**

Real-time Hand Tracking • Pose Estimation • Face Mesh Detection
Interactive, modular, and ready for semester projects or advanced CV experiments.

---

## 🚀 **Overview**

This toolkit includes three independent yet modular detectors:

* 🖐 **Hand Tracking** — 21 keypoint detection with MediaPipe Hands
* 🧍 **Pose Estimation** — full-body landmark tracking
* 😊 **Face Mesh Detection** — dense facial landmark modeling
* 🎛 **Universal Wrapper** — run any combination (hand/pose/face/all)

Supports **webcam** and **recorded video inputs**, and provides clean class-based architecture for reusability.

---

## 🔧 **Features**

* Real-time tracking (OpenCV + MediaPipe)
* Modular, reusable Python classes
* Wrapper script to run detectors individually or together
* Webcam & video file support
* Comment-rich code for learning and assignments
* Easy to extend into gesture recognition, pose analysis, or AI-driven CV tasks

---

## 📁 **Project Structure**

```
📦 project
 ┣ 📜 pose_estimation_minimum.py
 ┣ 📜 HandTrackingModule.py
 ┣ 📜 face_mesh.py
 ┣ 📜 dummy_runner.py   # wrapper script
 ┗ 📜 README.md
```

---

## 📦 **Installation**

Use Python 3.10–3.12 in a virtual environment. From the project directory, run

```sh
python -m pip install -r requirements.txt
```

---

## 🎮 **How to Use**

### ▶️ **1. Run Individual Modules**

Hand tracking:

```
python HandTrackingModule.py
```

Pose estimation:

```
python pose_estimation_minimum.py
```

Face mesh:

```
python face_mesh.py
```

---

### 🎛 **2. Run Everything Through the Wrapper**

Run all modules:

```
python dummy_runner.py --mode all
```

Run only hand tracking:

```
python dummy_runner.py --mode hand
```

Run with a video file:

```
python dummy_runner.py --video "Recording 2025-02-16 141828.mp4" --mode pose
```

Choose a webcam:

```
python dummy_runner.py --cam 0
```

---

### Read pose landmarks in Python

Call `find_position` once per OpenCV frame, then use `get_position` to read
the results. Each row contains the landmark ID and its x and y coordinates
in pixels. If no pose is visible, the result is an empty list.

```python
import cv2
from pose_estimation_minimum import PoseDetector

detector = PoseDetector()
video = cv2.VideoCapture("Recording 2025-02-16 141828.mp4")
try:
    ok, frame = video.read()
    if not ok:
        raise RuntimeError("Could not read the sample video")
    detector.find_position(frame, draw=False)
    print(detector.get_position(frame, draw=False))
finally:
    video.release()
    detector.pose.close()
```

Run the pose tests without a webcam using `python -m unittest discover -s tests`.

---

💡 **Future Improvements**

* Gesture recognition module
* Face expression classifier
* Posture correction system
* Multi-person tracking
* Saving processed video output

---

🤝 **Contributing**

Feel free to open issues or submit pull requests!
This project is modular by design — add any detector or extend the wrapper.

---
<b>🧑‍💻 **Author**</b>

**Dhruv**
Computer Science — Vision & AI Enthusiast ✨
