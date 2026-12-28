import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import HandTrackingModule as hand


class HandDetectorTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((80, 160, 3), dtype=np.uint8)
        with patch.object(hand.mp.solutions.hands, "Hands"):
            self.detector = hand.handDetector()

    def process(self, hands):
        self.detector.hands.process.return_value.multi_hand_landmarks = hands
        self.detector.findHands(self.frame, draw=False)

    def test_before_first_frame(self):
        self.assertEqual(self.detector.findPosition(self.frame), [])

    def test_no_hands(self):
        self.process(None)
        self.assertEqual(self.detector.findPosition(self.frame), [])

    def test_second_hand_leaves_frame(self):
        first = SimpleNamespace(landmark=[SimpleNamespace(x=0.5, y=0.5)])
        second = SimpleNamespace(landmark=[
            SimpleNamespace(x=0.25, y=0.5),
            SimpleNamespace(x=0.75, y=0.25),
        ])
        self.process([first, second])
        self.assertEqual(
            self.detector.findPosition(self.frame, handNo=1, draw=False),
            [[0, 40, 40], [1, 120, 20]],
        )

        self.process([first])
        self.assertEqual(self.detector.findPosition(self.frame, handNo=-2), [])
        self.assertEqual(
            self.detector.findPosition(self.frame, handNo=-1, draw=False),
            [[0, 80, 40]],
        )
        self.assertEqual(self.detector.findPosition(self.frame, handNo=1), [])
        self.assertFalse(self.frame.any())
        self.assertEqual(self.detector.findPosition(self.frame), [[0, 80, 40]])
        self.assertTrue(self.frame.any())


if __name__ == "__main__":
    unittest.main()
