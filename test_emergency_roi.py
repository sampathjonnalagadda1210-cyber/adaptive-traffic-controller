"""Tests for ROI-scoped, low-frequency and burst beacon detection."""

import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np

from emergency_detector import (
    EmergencyBeaconDetector,
    beacon_features,
    beacon_confidence,
    build_beacon_rois,
    roof_strip,
)

# main.py imports ultralytics at module level; the helpers tested here do not need it.
_stub = ModuleType("ultralytics")
_stub.YOLO = object
sys.modules.setdefault("ultralytics", _stub)

import main as traffic_main  # noqa: E402

RED = (0, 0, 255)    # BGR
BLUE = (255, 0, 0)
H, W = 360, 640


def blank(level: int = 20) -> np.ndarray:
    return np.full((H, W, 3), level, dtype=np.uint8)


def paint(frame, box, color):
    x1, y1, x2, y2 = box
    frame[y1:y2, x1:x2] = color


def run(make_frame, seconds=8.0, fps=25.0, rois=None):
    det = EmergencyBeaconDetector()
    reports = []
    for i in range(int(seconds * fps)):
        t = i / fps
        reports.append(det.update(make_frame(t), t, rois=rois))
    return reports


def detected_between(reports, fps, a, b):
    return any(r.detected for i, r in enumerate(reports) if a <= i / fps < b)


LIGHTBAR = (300, 100, 340, 112)
LEFT = (300, 100, 318, 112)
RIGHT = (322, 100, 340, 112)
ROI = [(290, 90, 350, 125)]


def alternating(freq):
    def make(t):
        f = blank()
        paint(f, LEFT if int(t * 2 * freq) % 2 == 0 else RIGHT,
              RED if int(t * 2 * freq) % 2 == 0 else BLUE)
        paint(f, RIGHT if int(t * 2 * freq) % 2 == 0 else LEFT, (20, 20, 20))
        return f
    return make


def burst(freq, duty=0.3):
    """Red and blue flash together (in phase), like rear beacon bursts."""
    def make(t):
        f = blank()
        if (t * freq) % 1.0 < duty:
            paint(f, LEFT, RED)
            paint(f, RIGHT, BLUE)
        return f
    return make


class LowRateAndBurstTests(unittest.TestCase):
    def test_slow_in_phase_burst_is_detected(self) -> None:
        for freq in (0.8, 1.0):
            reports = run(burst(freq), seconds=10)
            self.assertTrue(any(r.detected for r in reports), f"{freq} Hz burst missed")
            hit = next(r for r in reports if r.detected)
            self.assertEqual(hit.mode, "burst")
            self.assertAlmostEqual(hit.frequency_hz, freq, delta=0.3)

    def test_night_strobe_3_to_5hz_is_detected(self) -> None:
        for freq in (3.0, 4.0, 5.0):
            reports = run(alternating(freq), seconds=6, fps=30.0)
            self.assertTrue(any(r.detected for r in reports), f"{freq} Hz strobe missed")

    def test_below_band_is_rejected(self) -> None:
        reports = run(burst(0.4, duty=0.4), seconds=12)
        self.assertFalse(any(r.detected for r in reports))


class FalsePositiveTests(unittest.TestCase):
    def test_steady_blue_sign_with_flickering_brake_lights(self) -> None:
        rng = np.random.default_rng(0)
        pattern = rng.random(400) < 0.5  # dense, irregular red brake-light flicker

        def make(t):
            f = blank()
            paint(f, (500, 40, 560, 70), BLUE)  # steady blue sign
            for k in range(6):
                if pattern[(int(t * 10) * 7 + k) % 400]:
                    paint(f, (40 + 50 * k, 250, 60 + 50 * k, 262), RED)
            return f

        self.assertFalse(any(r.detected for r in run(make, seconds=10)))

    def test_slow_brake_cycle_with_steady_blue(self) -> None:
        def make(t):
            f = blank()
            paint(f, (500, 40, 560, 70), BLUE)
            if (t * 1.0) % 1.0 < 0.5:
                paint(f, (300, 250, 330, 262), RED)
            return f

        self.assertFalse(any(r.detected for r in run(make, seconds=10)))

    def test_red_only_strobe_is_rejected(self) -> None:
        def make(t):
            f = blank()
            if int(t * 8) % 2 == 0:
                paint(f, LIGHTBAR, RED)
            return f

        self.assertFalse(any(r.detected for r in run(make, seconds=6)))

    def test_red_and_blue_flashing_far_apart_is_rejected(self) -> None:
        def make(t):
            f = blank()
            if int(t * 8) % 2 == 0:
                paint(f, (20, 250, 60, 270), RED)
            else:
                paint(f, (580, 40, 620, 60), BLUE)
            return f

        reports = run(make, seconds=6)
        self.assertFalse(any(r.detected for r in reports))
        self.assertTrue(any(r.reason == "colors_apart" for r in reports))


class RoiTests(unittest.TestCase):
    def test_roi_scoped_detection(self) -> None:
        reports = run(alternating(4.0), seconds=6, rois=ROI)
        self.assertTrue(any(r.detected for r in reports))

    def test_beacon_outside_roi_is_ignored(self) -> None:
        elsewhere = [(10, 200, 120, 260)]
        reports = run(alternating(4.0), seconds=6, rois=elsewhere)
        self.assertFalse(any(r.detected for r in reports))
        self.assertEqual(reports[-1].red_level, 0.0)

    def test_empty_roi_list_means_no_candidates(self) -> None:
        reports = run(alternating(4.0), seconds=6, rois=[])
        self.assertFalse(any(r.detected for r in reports))

    def test_roi_energy_is_relative_to_roi_area(self) -> None:
        f = blank()
        paint(f, LIGHTBAR, RED)
        full = beacon_features(f)[0]
        in_roi = beacon_features(f, ROI)[0]
        self.assertGreater(in_roi, full * 10)

    def test_mode_switch_resets_history(self) -> None:
        det = EmergencyBeaconDetector()
        make = alternating(4.0)
        for i in range(100):
            det.update(make(i / 25), i / 25)
        report = det.update(make(4.0), 4.0, rois=ROI)
        self.assertFalse(report.detected)

    def test_roof_strip_and_fallback_rois(self) -> None:
        x1, y1, x2, y2 = roof_strip((100, 200, 300, 400))
        self.assertLessEqual(y2, 200 + 0.2 * 200 + 1e-6)
        self.assertLess(x1, 100)
        self.assertGreater(x2, 300)
        rois = build_beacon_rois(lightbar_boxes=[(10, 10, 50, 20)],
                                 emergency_boxes=[(100, 100, 200, 200)],
                                 vehicle_boxes=[(300, 100, 400, 200)])
        self.assertEqual(len(rois), 3)
        rois = build_beacon_rois(lightbar_boxes=[(10, 10, 50, 20)],
                                 vehicle_boxes=[(300, 100, 400, 200)],
                                 use_vehicle_fallback=False)
        self.assertEqual(len(rois), 1)


# ROI used for the moving-ROI / unbalanced-size tests: lamps fill a good part of it.
BIG_ROI = [(280, 80, 380, 130)]


def unbalanced(freq, ratio=5):
    """Anti-phase red/blue lamps where the blue lamp has `ratio` times the red area.

    Red is 200 px (4% of BIG_ROI, ~0.09% of the frame); blue is 200*ratio px.
    """
    red_box = (285, 85, 305, 95)                          # 20 x 10
    blue_box = (280, 100, 380, 100 + 2 * ratio)           # 100 x (2*ratio)

    def make(t):
        f = blank()
        if int(t * 2 * freq) % 2 == 0:
            paint(f, red_box, RED)
        else:
            paint(f, blue_box, BLUE)
        return f
    return make


def jittered_burst(seed, freq=1.0, duty=0.3):
    """In-phase red+blue bursts seen through a *moving* ROI: irregular burst timing,
    per-frame lamp-size jitter and occasional dropped frames."""
    rng = np.random.default_rng(seed)
    onsets, t_on = [], 0.2
    while t_on < 30:
        onsets.append(t_on)
        t_on += (1.0 / freq) * rng.uniform(0.7, 1.3)
    onsets = np.asarray(onsets)
    sizes = {}

    def make(t):
        f = blank()
        k = int(round(t * 25))
        if k not in sizes:
            sizes[k] = (rng.uniform(0.55, 1.0), rng.uniform(0.55, 1.0), rng.random() < 0.08)
        sr, sb, drop = sizes[k]
        idx = np.searchsorted(onsets, t, side="right") - 1
        if idx >= 0 and t - onsets[idx] < duty / freq and not drop:
            paint(f, (292, 92, 292 + int(24 * sr), 92 + 12), RED)
            paint(f, (330, 92, 330 + int(24 * sb), 92 + 12), BLUE)
        return f
    return make


def random_flicker(seed, red_size=(30, 12), blue_size=(46, 16)):
    """Road4-like negative: large red and blue regions flickering randomly (not periodic)."""
    rng = np.random.default_rng(seed)
    cache = {}

    def make(t):
        k = int(round(t * 25))
        if k not in cache:
            cache[k] = (rng.random() < 0.5, rng.random() < 0.5)
        r_on, b_on = cache[k]
        f = blank()
        if r_on:
            paint(f, (290, 90, 290 + red_size[0], 90 + red_size[1]), RED)
        if b_on:
            paint(f, (330, 90, 330 + blue_size[0], 90 + blue_size[1]), BLUE)
        return f
    return make


class UnbalancedAndJitterTests(unittest.TestCase):
    def test_unbalanced_lamp_areas_are_really_unbalanced(self) -> None:
        f = blank()
        paint(f, (285, 85, 305, 95), RED)
        paint(f, (280, 100, 380, 110), BLUE)
        red, blue, *_ = beacon_features(f, BIG_ROI)
        self.assertAlmostEqual(blue / red, 5.0, delta=0.01)

    def test_blue_five_times_larger_than_red_alternating_is_detected(self) -> None:
        for freq in (1.0, 3.0):
            for rois in (None, BIG_ROI):
                reports = run(unbalanced(freq), seconds=8, fps=25.0, rois=rois)
                self.assertTrue(any(r.detected for r in reports),
                                f"{freq} Hz, blue 5x red, rois={rois is not None} missed")
                hit = next(r for r in reports if r.detected)
                self.assertEqual(hit.mode, "alternating")
                self.assertAlmostEqual(hit.frequency_hz, freq, delta=0.5)

    def test_blue_ten_times_larger_than_red_is_still_detected(self) -> None:
        reports = run(unbalanced(3.0, ratio=10), seconds=8, rois=BIG_ROI)
        self.assertTrue(any(r.detected for r in reports))

    def test_jittered_moving_roi_bursts_are_detected(self) -> None:
        for seed in range(5):
            reports = run(jittered_burst(seed), seconds=14, rois=BIG_ROI)
            self.assertTrue(any(r.detected for r in reports), f"seed {seed} missed")

    def test_jittered_bursts_at_0p8_and_1p4_hz(self) -> None:
        for seed, freq in ((10, 0.8), (11, 0.8), (12, 1.4), (13, 1.4)):
            reports = run(jittered_burst(seed, freq=freq), seconds=14, rois=BIG_ROI)
            self.assertTrue(any(r.detected for r in reports), f"{freq} Hz seed {seed} missed")

    def test_random_red_blue_flicker_is_rejected(self) -> None:
        for seed in range(10):
            for rois in (None, BIG_ROI):
                reports = run(random_flicker(seed), seconds=14, rois=rois)
                self.assertFalse(any(r.detected for r in reports),
                                 f"seed {seed} rois={rois is not None} false positive")

    def test_random_flicker_with_big_blue_small_red_is_rejected(self) -> None:
        for seed in range(10):
            reports = run(random_flicker(100 + seed, red_size=(14, 8), blue_size=(60, 18)),
                          seconds=14, rois=BIG_ROI)
            self.assertFalse(any(r.detected for r in reports), f"seed {seed} false positive")

    def test_slow_red_transit_with_periodic_blue_is_rejected(self) -> None:
        """A red object drifting through the ROI once (power below the band) next to a
        blue blinker must not pass as a burst, even for a single frame.

        Regression for a road4 near miss: the sparse red signal had a huge in-band
        peak-to-median ratio, but almost none of its power was in the band.
        """
        def make(t):
            f = blank()
            width = int(60 * np.exp(-(((t - 6.0) / 1.2) ** 2)))  # one slow red hump
            if width >= 2:
                paint(f, (285, 85, 285 + width, 95), RED)
            if (t * 0.75) % 1.0 < 0.4:                          # blue blinks at 0.75 Hz
                paint(f, (330, 100, 370, 110), BLUE)
            return f

        reports = run(make, seconds=14, rois=BIG_ROI)
        self.assertFalse(any(r.detected for r in reports))
        self.assertFalse(any(r.reason in ("confirming", "confirmed", "holding") for r in reports),
                         "pattern test must not pass even for one frame")
        # The colour/flash checks were passed, so it is the spectral gates that rejected it.
        self.assertTrue(any(r.reason == "no_beacon" for r in reports))

    def test_burst_confidence_boundary_is_exactly_accepted(self) -> None:
        # 0.45 + 0.25 + 0.10 is 0.7999999999999999 in floating point; it must still pass.
        base = beacon_confidence("burst", fft_agrees=False, contradicts=False)
        self.assertEqual(base, 0.8)
        self.assertGreaterEqual(base, 0.8)
        self.assertEqual(beacon_confidence("alternating", False, False), 0.8)
        self.assertEqual(beacon_confidence("burst", True, False), 1.0)
        # A strong out-of-band spectral peak still vetoes the pattern.
        self.assertLess(beacon_confidence("burst", False, True), 0.8)
        self.assertLess(beacon_confidence("alternating", True, True), 1.0)
        self.assertEqual(beacon_confidence("alternating", True, True), 0.65)


class FakeBox:
    def __init__(self, cls_id, xyxy):
        self.cls = [SimpleNamespace(item=lambda: cls_id)]
        self.xyxy = [SimpleNamespace(tolist=lambda: list(xyxy))]


class MainWiringTests(unittest.TestCase):
    def test_boxes_from_result_filters_classes(self) -> None:
        result = SimpleNamespace(boxes=[FakeBox(2, (1, 2, 3, 4)), FakeBox(9, (5, 6, 7, 8))])
        self.assertEqual(traffic_main.boxes_from_result(result, {2}), [(1.0, 2.0, 3.0, 4.0)])
        self.assertEqual(len(traffic_main.boxes_from_result(result)), 2)
        self.assertEqual(traffic_main.boxes_from_result(None), [])

    def test_emergency_class_kinds(self) -> None:
        kinds = traffic_main.emergency_class_kinds({0: "lightbar", 1: "emergency_vehicle"})
        self.assertEqual(kinds, {0: "lightbar", 1: "vehicle"})

    def test_resolve_emergency_model(self) -> None:
        self.assertIsNone(traffic_main.resolve_emergency_model("none"))
        self.assertEqual(traffic_main.resolve_emergency_model("x.pt"), "x.pt")
        with tempfile.TemporaryDirectory() as tmp:
            import os
            old = os.getcwd()
            os.chdir(tmp)
            try:
                found = traffic_main.resolve_emergency_model(None)
                # Script directory may hold the real file; otherwise nothing in cwd.
                if not (Path(traffic_main.__file__).resolve().parent / "emergency_lightbar.pt").exists():
                    self.assertIsNone(found)
                Path("emergency_lightbar.pt").write_bytes(b"x")
                self.assertTrue(traffic_main.resolve_emergency_model(None).endswith("emergency_lightbar.pt"))
            finally:
                os.chdir(old)

    def test_tracker_prefers_custom_boxes_then_holds_then_falls_back(self) -> None:
        tracker = traffic_main.BeaconRoiTracker(hold_seconds=0.75)
        vehicles = [(100, 100, 300, 300)]
        lightbar = [(150, 90, 190, 105)]
        rois = tracker.update(0.0, vehicles, lightbar_boxes=lightbar)
        self.assertEqual(len(rois), 1)
        self.assertLess(rois[0][1], 100)                       # lightbar ROI, not the roof strip
        self.assertEqual(len(tracker.update(0.5, vehicles)), 1)  # held through a miss
        fallback = tracker.update(2.0, vehicles)                 # hold expired -> vehicle roof strip
        self.assertEqual(len(fallback), 1)
        self.assertAlmostEqual(fallback[0][3], 100 + 0.2 * 200, delta=1.0)
        self.assertEqual(tracker.update(3.0, []), [])            # nothing at all -> no candidates

    def test_vehicle_roof_pipeline_detects_roof_beacon_not_tail_lights(self) -> None:
        vehicle = (250, 100, 400, 300)  # roof strip is y ~100-140

        def roof_beacon(t):
            f = blank()
            if int(t * 8) % 2 == 0:
                paint(f, (270, 105, 300, 120), RED)
            else:
                paint(f, (330, 105, 360, 120), BLUE)
            return f

        def tail_lights(t):
            f = blank()
            paint(f, (330, 105, 360, 120), BLUE)             # steady roof-height blue
            if int(t * 8) % 2 == 0:
                paint(f, (260, 260, 290, 275), RED)          # flashing, but low on the body
            return f

        for make, expect in ((roof_beacon, True), (tail_lights, False)):
            tracker, det, hit = traffic_main.BeaconRoiTracker(), EmergencyBeaconDetector(), False
            for i in range(150):
                t = i / 25
                rois = tracker.update(t, [vehicle])
                hit |= det.update(make(t), t, rois=rois).detected
            self.assertEqual(hit, expect, make.__name__)


if __name__ == "__main__":
    unittest.main()
