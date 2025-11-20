# face_mesh_fixed.py
import cv2 as cv
import mediapipe as mp
import time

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

        # drawing style (optional)
        #self.drawing_spec = self.mp_draw.DrawingSpec(radius=1, thickness=1)
        # new (works)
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


def main():
    cap = cv.VideoCapture(0)
    if not cap.isOpened():
        print("Error: webcam not accessible")
        return

    pTime = 0
    detector = FaceMeshDetector(max_num_faces=2, refine_landmarks=False)

    while True:
        success, img = cap.read()
        if not success or img is None:
            print("Warning: couldn't read frame")
            break

        img = detector.find_face_mesh(img, draw=True)
        lm_list = detector.find_position(img, face_index=0, draw=False)
        # example: print first landmark coordinates
        if lm_list:
            # print only first 5 landmarks to avoid spamming
            print("first 5 landmarks:", lm_list[:5])

        # FPS calc
        cTime = time.time()
        fps = 1 / (cTime - pTime) if (cTime - pTime) > 0 else 0
        pTime = cTime
        cv.putText(img, f'FPS: {int(fps)}', (10, 30), cv.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv.imshow("Face Mesh", img)
        if cv.waitKey(1) & 0xFF == 27:  # ESC to quit
            break

    cap.release()
    cv.destroyAllWindows()


if __name__ == "__main__":
    main()
