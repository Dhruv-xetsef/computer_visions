import cv2 as cv  # Image processing
import mediapipe as mp  # Pose estimation
import time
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
    def get_position(self, img, draw=True):
        lmList = []  # Store landmarks
        if self.results.pose_landmarks:  # If poses are detected
            for id, lm in enumerate(self.results.pose_landmarks.landmark):
                h, w, c = img.shape
                #print(id, lm)  # This will give the id number and position of each landmark
                cx, cy = int(lm.x * w), int(lm.y * h) #this is to make ther coordinates of the file or the desired location of the thing or the part that that one want t retrive in terms of their id and the coordinated in the integer
                lmList.append([id, cx, cy])  #this wil add the id and the coordinates of the obtainesd items of the speific elemnt to the list
                if draw:                
                    cv.circle(img , (cx,cy), 5, (255,0,0), cv.FILLED)#draw the circle on the landmarks
                #print(id,lmList)#this will give the id number and position of each landmark
                return lmList
def main():    
    cap = cv.VideoCapture(0)  # Capturing video from webcam
    pTime = 0  # Initialize previous time
    detector = PoseDetector()  # just add the name of this file in front of it to make use of this code  like import advance_computer.visions as acv1 then detector = acv2.handDetector()
    while True:
        success, img = cap.read()
        if not success:
            continue  # Skip frame if not read properly
        img = detector.find_position(img)  # Detect pose
        lmList = detector.find_position(img)# get the list 
        if len(lmList)!=0:

            print(lmList)
        #.print(lmList)
        cTime = time.time()
        fps = 1 / (cTime - pTime) if (cTime - pTime) != 0 else 0
        pTime = cTime  # Update previous time
        cv.putText(img, f"FPS: {int(fps)}", (10, 70), cv.FONT_HERSHEY_COMPLEX_SMALL, 3, (255, 0, 250), 2)
        cv.imshow("video from webcam", img)
        if cv.waitKey(1) & 0xFF == 27:  # Press ESC to exit
            break  #Now inside the loop
    cap.release()
    cv.destroyAllWindows()
if __name__ == "__main__":
    main()
