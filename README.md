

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
 ┣ 📜 pose_estimation.py
 ┣ 📜 HandTrackingModule.py
 ┣ 📜 face_mesh.py
 ┣ 📜 run_all_dummy.py   # wrapper script
 ┗ 📜 README.md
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
python pose_estimation.py
```

Face mesh:

```
python face_mesh.py
```

---

### 🎛 **2. Run Everything Through the Wrapper**

Run all modules:

```
python run_all_dummy.py --mode all
```

Run only hand tracking:

```
python run_all_dummy.py --mode hand
```

Run with a video file:

```
python run_all_dummy.py --video "demo.mp4" --mode pose
```

Choose a webcam:

```
python run_all_dummy.py --cam 0
```

---

## 🎥 **Demo GIFs / Images (Optional)**

*Add screenshots or GIFs here to make your repo extra pretty.*

Example placeholders:

```
![Hand Tracking Demo](images/hand_demo.gif)
![Pose Estimation Demo](images/pose_demo.gif)
![Face Mesh Demo](images/face_demo.gif)
```

---

## 📦 **Installation**

Make sure you have Python 3.10–3.12 installed.

Install required packages:

```
pip install opencv-python mediapipe numpy
```

Or if you are using conda:

```
conda install -c conda-forge opencv mediapipe numpy
```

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
