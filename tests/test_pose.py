import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import pose_estimation_minimum as pose


class PoseDetectorTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((80, 160, 3), dtype=np.uint8)
        with patch.object(pose.mp.solutions.pose, "Pose"):
            self.detector = pose.PoseDetector()

    def test_returns_all_landmarks_in_pixel_coordinates(self):
        points = [SimpleNamespace(x=0.25, y=0.5), SimpleNamespace(x=0.75, y=0.25)]
        self.detector.pose.process.return_value.pose_landmarks.landmark = points
        self.detector.find_position(self.frame, draw=False)

        positions = self.detector.get_position(self.frame, draw=False)

        self.assertEqual(positions, [[0, 40, 40], [1, 120, 20]])
        self.assertFalse(self.frame.any())

    def test_demo_processes_each_frame_once(self):
        self.detector.pose.process.return_value.pose_landmarks = None
        with (
            patch.object(pose, "PoseDetector", return_value=self.detector),
            patch.object(pose.cv, "VideoCapture") as capture,
            patch.object(pose.cv, "imshow"),
            patch.object(pose.cv, "waitKey", return_value=27),
            patch.object(pose.cv, "destroyAllWindows"),
        ):
            capture.return_value.read.return_value = True, self.frame
            pose.main()

        self.detector.pose.process.assert_called_once()

    def test_before_first_frame(self):
        self.assertEqual(self.detector.get_position(self.frame), [])

    def test_no_pose(self):
        self.detector.pose.process.return_value.pose_landmarks = None
        self.detector.find_position(self.frame)
        self.assertEqual(self.detector.get_position(self.frame), [])


if __name__ == "__main__":
    unittest.main()
