import sys
import unittest
from unittest.mock import patch

import cv2 as cv

import HandTrackingModule as hand
import dummy_runner as runner


class CameraTests(unittest.TestCase):
    def test_webcam_backend_and_missing_camera(self):
        for platform, backend in [
            ("linux", cv.CAP_ANY),
            ("darwin", cv.CAP_ANY),
            ("win32", cv.CAP_DSHOW),
        ]:
            for module, index in [(hand, 0), (runner, 2)]:
                with (
                    self.subTest(platform=platform, module=module.__name__),
                    patch.object(sys, "platform", platform),
                    patch.object(sys, "argv", ["dummy_runner.py", "--cam", "2"]),
                    patch.object(cv, "VideoCapture") as capture,
                    patch.object(module, "handDetector") as detector,
                    patch("builtins.print"),
                ):
                    camera = capture.return_value
                    camera.isOpened.return_value = False
                    camera.read.side_effect = AssertionError("Camera was not open")
                    module.main()
                    capture.assert_called_once_with(index, backend)
                    detector.assert_not_called()
                    camera.release.assert_called_once()

    def test_video_path_does_not_use_a_camera_backend(self):
        with (
            patch.object(sys, "platform", "win32"),
            patch.object(sys, "argv", ["dummy_runner.py", "--video", "input.mp4"]),
            patch.object(cv, "VideoCapture") as capture,
            patch("builtins.print"),
        ):
            capture.return_value.isOpened.return_value = False
            runner.main()
            capture.assert_called_once_with("input.mp4")


if __name__ == "__main__":
    unittest.main()
