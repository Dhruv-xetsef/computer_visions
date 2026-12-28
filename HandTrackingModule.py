import sys

import cv2 as cv
import numpy as np
import mediapipe as mp
import time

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

    def findPosition(self, img, handNo=0, draw=True):
        """Return [id, x, y] landmarks or an empty list if the hand is absent."""
        if self.results is None or not self.results.multi_hand_landmarks:
            return []

        hands = self.results.multi_hand_landmarks
        if not -len(hands) <= handNo < len(hands):
            return []

        height, width = img.shape[:2]
        positions = []
        for idx, landmark in enumerate(hands[handNo].landmark):
            x, y = int(landmark.x * width), int(landmark.y * height)
            positions.append([idx, x, y])
            if draw:
                cv.circle(img, (x, y), 8, (255, 0, 255), cv.FILLED)
        return positions


def main():
    #dummy code starts   by this dummy code one can use this code in different project
    pTime = 0
    # DirectShow is Windows-only. Let OpenCV choose on other platforms.
    backend = cv.CAP_DSHOW if sys.platform == "win32" else cv.CAP_ANY
    cap = cv.VideoCapture(0, backend)
    if not cap.isOpened():
        cap.release()
        print("Error: cannot open webcam 0")
        return

    detector = handDetector()# just ad the name of this file in fronyt of it to make use of this code  like import advance_computer.visions as acv1 then detector = acv2.handDetector()
    

    while True:
        success, img = cap.read()
        if not success:
            # instead of silently continuing (which can hide camera problems),
            # print diagnostics and try a small wait, then continue.
            print("Warning: couldn't read frame from webcam. success=", success)
            # diagnostic: check camera property and save a placeholder debug image
            try:
                print("Capture backend:", cap.getBackendName(), "FPS:", cap.get(cv.CAP_PROP_FPS))
            except Exception:
                pass
            # wait a bit and try again (prevents tight busy-loop)
            cv.waitKey(200)
            continue

        # quick runtime diagnostics to help debug blue-screen issues:
        # (these prints will show once per second so they don't flood)
        if int(time.time()) % 1 == 0:
            # prints shape and dtype so you can see if frame is valid
            print("frame shape:", img.shape, "dtype:", img.dtype, "pixel[0,0]:", tuple(img[0,0]))

        img = detector.findHands(img)
        lmList = detector.findPosition(img)# after img in the parenthesis write draw = false to cancel out the drawing
        if len(lmList) !=0:#only print when lenght is not 0 
            print(lmList[4])#gets the position that is assigned by default 4th position by open cv  4 is the tip of thumb so it wil eturn the position og tip of thumb
        cTime = time.time()
        
        fps = 1 / (cTime - pTime) if cTime - pTime != 0 else 0
        pTime = cTime
        
        cv.putText(img, f"FPS: {int(fps)}", (10, 70), cv.FONT_HERSHEY_PLAIN, 3, (255, 0,250), 2)
        cv.imshow("video from webcam", img)

        if cv.waitKey(1) & 0xFF == 27:  # Press ESC to exit
            break

    cap.release()
    cv.destroyAllWindows()
    #dummy code ends

if __name__ == "__main__":
    main()
