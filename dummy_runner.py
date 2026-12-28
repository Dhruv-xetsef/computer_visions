# all_detectors_dummy.py
"""
Merged dummy runner that bundles:
 - PoseDetector  (from your Pose file)       :contentReference[oaicite:3]{index=3}
 - handDetector  (from your Hand file)       :contentReference[oaicite:4]{index=4}
 - FaceMeshDetector (from your FaceMesh)     :contentReference[oaicite:5]{index=5}

Usage:
    python all_detectors_dummy.py                # webcam, runs all detectors
    python all_detectors_dummy.py --mode hand    # only hand tracking
    python all_detectors_dummy.py --mode pose    # only pose
    python all_detectors_dummy.py --video "path/to/video.mp4" --mode face
"""

import os
import sys
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"  # reduce Mediapipe/TFLite INFO spam

import cv2 as cv
import mediapipe as mp
import numpy as np
import time
import argparse
from typing import List

# ---------------------------
# PoseDetector (from file0)
# ---------------------------
class PoseDetector:
    def __init__(self, mode=False, upBody=False, smooth=True, detectionCon=0.5, trackCon=0.5):
        self.mode = mode  # creates variable of somethings at is whenever a object is called it will make its variable it's own
        self.upBody = upBody
        self.smooth = smooth
        self.detectionCon = detectionCon
        self.trackCon = trackCon
        self.mpDraw = mp.solutions.drawing_utils
        self.mpPose = mp.solutions.pose
        self.pose = self.mpPose.Pose(
            static_image_mode=self.mode,  # Set mode
            model_complexity=1,  # Default complexity
            smooth_landmarks=self.smooth,
            min_detection_confidence=self.detectionCon,
            min_tracking_confidence=self.trackCon
        )
        self.results = None  # Store pose results

    def find_position(self, img, draw=True):
        imgRGB = cv.cvtColor(img, cv.COLOR_BGR2RGB)  # Convert to RGB
        self.results = self.pose.process(imgRGB)  # Process the image
        if self.results.pose_landmarks:  # If poses are detected
            if draw:
                self.mpDraw.draw_landmarks(img, self.results.pose_landmarks, self.mpPose.POSE_CONNECTIONS)  # Draw landmarks
        return img

    def get_position(self, img, draw=True) -> List[List[int]]:
        lmList = []  # Store landmarks
        if self.results.pose_landmarks:  # If poses are detected
            for id, lm in enumerate(self.results.pose_landmarks.landmark):
                h, w, c = img.shape
                #print(id, lm)  # This will give the id number and position of each landmark
                cx, cy = int(lm.x * w), int(lm.y * h) #this is to make ther coordinates of the file or the desired location of the thing or the part that that one want t retrive in terms of their id and the coordinated in the integer
                lmList.append([id, cx, cy])  #this wil add the id and the coordinates of the obtainesd items of the speific elemnt to the list
                if draw:
                    cv.circle(img , (cx,cy), 5, (255,0,0), cv.FILLED)#draw the circle on the landmarks
            # note: original had return inside loop — that prevented full list; we return after loop to be useful
        return lmList

# ---------------------------
# handDetector (from file1)
# ---------------------------
class handDetector():
    def __init__(self, mode=False, maxHands=2, detectionCon=0.5, trackCon=0.5):
        self.mode = mode
        self.maxHands = maxHands
        self.detectionCon = detectionCon
        self.trackCon = trackCon

        self.mphands = mp.solutions.hands
        self.hands = self.mphands.Hands(
            static_image_mode=self.mode, 
            max_num_hands=self.maxHands, 
            min_detection_confidence=self.detectionCon, 
            min_tracking_confidence=self.trackCon
        )
        self.mpDraw = mp.solutions.drawing_utils
        self.results = None  # Store results for later use

    def findHands(self, img, draw=True):
        imgRGB = cv.cvtColor(img, cv.COLOR_BGR2RGB)
        self.results = self.hands.process(imgRGB)

        if self.results.multi_hand_landmarks:
            for handLms in self.results.multi_hand_landmarks:
                if draw:
                    self.mpDraw.draw_landmarks(img, handLms, self.mphands.HAND_CONNECTIONS)
        return img

    def findPosition(self , img , handNo=0 , draw=True):#getting for one hand only to get for multiple hand change that  parameter
        lmList =[]#an empty list that will return the required resultes of thius function
        if self.results and self.results.multi_hand_landmarks:
            if handNo >= len(self.results.multi_hand_landmarks):
                return lmList
            myHand = self.results.multi_hand_landmarks[handNo]#this will get the hand number
            for id , lm in enumerate(myHand.landmark):#here we are passing the landmark 
                h, w, c  = img.shape #height, width, channel
                cx, cy = int(lm.x*w), int(lm.y*h)
                #print(id, cx, cy)
                lmList.append([id, cx, cy])#appends the elements in the list
                if draw:
                    cv.circle(img, (cx, cy), 8, (255,0,255), cv.FILLED)
            
        return lmList

# ---------------------------
# FaceMeshDetector (from file2)
# ---------------------------
class FaceMeshDetector:
    def __init__(self, max_num_faces=2, refine_landmarks=False):
        # drawing utils and face_mesh solution
        self.mp_draw = mp.solutions.drawing_utils
        self.mp_face_mesh = mp.solutions.face_mesh
        # create the FaceMesh object
        self.face_mesh = self.mp_face_mesh.FaceMesh(max_num_faces=max_num_faces,
                                                    refine_landmarks=refine_landmarks,
                                                    min_detection_confidence=0.5,
                                                    min_tracking_confidence=0.5)

        # drawing style (optional) - correct args
        self.drawing_spec = self.mp_draw.DrawingSpec(color=(0, 255, 0), thickness=1, circle_radius=1)

    def find_face_mesh(self, img, draw=True):
        img_rgb = cv.cvtColor(img, cv.COLOR_BGR2RGB)
        self.results = self.face_mesh.process(img_rgb)

        if self.results.multi_face_landmarks:
            for face_landmarks in self.results.multi_face_landmarks:
                if draw:
                    # draw landmarks and connections (contours)
                    self.mp_draw.draw_landmarks(
                        image=img,
                        landmark_list=face_landmarks,
                        connections=self.mp_face_mesh.FACEMESH_CONTOURS,
                        landmark_drawing_spec=self.drawing_spec,
                        connection_drawing_spec=self.drawing_spec,
                    )
        return img

    def find_position(self, img, face_index=0, draw=True):
        """Return list of landmarks for the requested face_index (0-based)."""
        landmark_list = []
        if not hasattr(self, "results") or not self.results.multi_face_landmarks:
            return landmark_list

        if face_index >= len(self.results.multi_face_landmarks):
            return landmark_list

        face_landmarks = self.results.multi_face_landmarks[face_index]
        h, w, _ = img.shape

        for idx, lm in enumerate(face_landmarks.landmark):
            cx, cy = int(lm.x * w), int(lm.y * h)
            landmark_list.append([idx, cx, cy])
            if draw:
                cv.circle(img, (cx, cy), 1, (0, 255, 0), cv.FILLED)

        return landmark_list

# ---------------------------
# Unified runner
# ---------------------------
def parse_args():
    parser = argparse.ArgumentParser(description="Run pose / hand / face mesh detectors (merged).")
    parser.add_argument("--mode", choices=["all", "pose", "hand", "face"], default="all",
                        help="Which detector(s) to run.")
    parser.add_argument("--video", default=None, help="Path to video file. If not provided, webcam is used.")
    parser.add_argument("--cam", type=int, default=0, help="When using webcam, camera index (default 0).")
    parser.add_argument("--no-draw", action="store_true", help="Don't draw landmarks (useful for perf testing).")
    return parser.parse_args()

def main():
    args = parse_args()

    # cap selection: video file or webcam
    if args.video:
        cap = cv.VideoCapture(args.video)
    else:
        # DirectShow is Windows-only. Let OpenCV choose on other platforms.
        backend = cv.CAP_DSHOW if sys.platform == "win32" else cv.CAP_ANY
        cap = cv.VideoCapture(args.cam, backend)

    if not cap.isOpened():
        cap.release()
        print("Error: cannot open video/camera:", args.video or args.cam)
        return

    # instantiate detectors based on mode
    detector_pose = PoseDetector() if args.mode in ("pose", "all") else None
    detector_hand = handDetector() if args.mode in ("hand", "all") else None
    detector_face = FaceMeshDetector() if args.mode in ("face", "all") else None

    pTime = 0

    while True:
        success, frame = cap.read()
        if not success or frame is None:
            # if video finished, exit nicely
            print("Video ended or frame not available.")
            break

        # convert once for all detectors as needed
        # (each mediapipe call below re-converts inside - we keep original calls
        #  to preserve behavior and avoid double side-effects)
        draw = not args.no_draw

        # run detectors as requested (order: pose, hands, face)
        if detector_pose:
            # this will draw landmarks on 'frame' if draw is True
            frame = detector_pose.find_position(frame, draw=draw)
            # optionally get positions
            pose_lms = detector_pose.get_position(frame, draw=draw)

            # example: print first few pose landmarks periodically
            if pose_lms and len(pose_lms) > 0:
                pass  # don't spam; you can print if needed

        if detector_hand:
            frame = detector_hand.findHands(frame, draw=draw)
            # get hand positions for hand 0
            hand_lms = detector_hand.findPosition(frame, handNo=0, draw=draw)
            if hand_lms:
                # print one landmark (thumb tip idx 4) occasionally
                # same behavior as original
                try:
                    print(hand_lms[4])
                except Exception:
                    pass

        if detector_face:
            frame = detector_face.find_face_mesh(frame, draw=draw)
            face_lms = detector_face.find_position(frame, face_index=0, draw=draw)
            if face_lms:
                # print first 5 face landmarks like original face mesh script
                print("first 5 face landmarks:", face_lms[:5])

        # FPS
        cTime = time.time()
        fps = 1 / (cTime - pTime) if (cTime - pTime) > 0 else 0
        pTime = cTime
        cv.putText(frame, f'FPS: {int(fps)}', (10, 30), cv.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv.imshow("Merged Detectors (press ESC to quit)", frame)
        if cv.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv.destroyAllWindows()

if __name__ == "__main__":
    main()
