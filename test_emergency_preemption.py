"""Focused tests for beacon detection and emergency/fair scheduling."""

import unittest
import sys
from types import ModuleType

import cv2
import numpy as np

from emergency_detector import EmergencyBeaconDetector

# The scheduler tests do not need the optional YOLO runtime.
ultralytics_stub = ModuleType("ultralytics")
ultralytics_stub.YOLO = object
sys.modules.setdefault("ultralytics", ultralytics_stub)

from main import FairDemandScheduler


def alternating_beacon_frame(timestamp: float) -> np.ndarray:
    frame = np.full((240, 320, 3), 24, dtype=np.uint8)
    color = (0, 0, 255) if int(timestamp * 8) % 2 == 0 else (255, 0, 0)
    frame[40:80, 140:180] = color
    return frame


class EmergencyPreemptionTests(unittest.TestCase):
    def test_red_blue_beacon_is_authenticated(self) -> None:
        detector = EmergencyBeaconDetector()
        reports = [
            detector.update(alternating_beacon_frame(i / 25), i / 25)
            for i in range(125)
        ]
        self.assertTrue(any(report.detected for report in reports))

    def test_emergency_preempts_after_clearance_and_does_not_repeat(self) -> None:
        scheduler = FairDemandScheduler(preempt_floor=5, preempt_green=50)
        scheduler.update([4.0, 2.0], 0.0, [False, False])
        self.assertEqual((scheduler.phase, scheduler.current), ("GREEN", 0))

        scheduler.update([4.0, 2.0], 5.0, [False, True])
        self.assertEqual((scheduler.phase, scheduler.current), ("YELLOW", 0))
        scheduler.update([4.0, 2.0], 8.0, [False, True])
        self.assertEqual((scheduler.phase, scheduler.current), ("PREEMPT", 1))

        scheduler.update([4.0, 2.0], 58.0, [False, True])
        self.assertEqual(scheduler.phase, "YELLOW")
        scheduler.update([4.0, 2.0], 61.0, [False, True])
        self.assertEqual(scheduler.phase, "GREEN")
        self.assertNotEqual(scheduler.current, 1)

    def test_finished_road_is_skipped(self) -> None:
        scheduler = FairDemandScheduler()
        demands = [0.0, 0.0, 9.0]
        active = [True, True, False]
        scheduler.update(demands, 0.0, active=active)
        self.assertEqual(scheduler.current, 0)
        scheduler.update(demands, 15.0, active=active)
        scheduler.update(demands, 18.0, active=active)
        self.assertEqual(scheduler.current, 1)
        scheduler.update(demands, 33.0, active=active)
        scheduler.update(demands, 36.0, active=active)
        self.assertEqual(scheduler.current, 0)


if __name__ == "__main__":
    unittest.main()
