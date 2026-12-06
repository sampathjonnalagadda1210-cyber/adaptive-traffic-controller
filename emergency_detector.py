"""Camera-side emergency-beacon authentication.

ATLAS treats a real emergency beacon as saturated red *and* blue light that
flashes periodically. Brake lamps, traffic signals, blue signs and white
headlights do not match that pattern, so the detector requires, inside a short
sliding window:

- both a saturated red flash and a saturated blue flash, each of which really
  switches on/off (a steady blue sign or a steady brake lamp is rejected)
- the two colours close together in the image (one lamp cluster, not a red
  tail lamp in one lane and a blue sign somewhere else)
- a flash rate inside the beacon band (default 0.7-8 Hz), seen either as
  - ``alternating`` red/blue (anti-phase strobes, typically 2-8 Hz), or
  - ``burst`` red+blue (each colour independently pulses at the same rate,
    including in-phase bursts and slow ~1 Hz rotating/rear beacons). Burst
    rate comes from a spectral peak shared by the red, blue and combined
    signals, so jitter from a moving ROI is tolerated while random flicker,
    which has no dominant peak, is rejected.

An FFT of the red/blue signal confirms the rate when there are enough samples
and a strong out-of-band spectral peak vetoes it. Detection latches only after
the pattern holds, and drops only after it has been gone for a grace period.

``update(frame, timestamp)`` scans the whole frame (original behaviour).
``update(frame, timestamp, rois=[...])`` scans only the given pixel boxes
(``x1, y1, x2, y2``): lightbar detections, roof strips of emergency vehicles,
and roof strips of ordinary vehicles as a fallback. See ``build_beacon_rois``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional, Sequence

import cv2
import numpy as np

Box = tuple[float, float, float, float]

# Fraction of a vehicle box (from the top) that counts as "roof".
ROOF_FRACTION = 0.20


@dataclass(frozen=True)
class EmergencyReport:
    detected: bool
    confidence: float
    frequency_hz: float
    alternating: bool
    red_level: float
    blue_level: float
    reason: str
    mode: str = ""  # "alternating", "burst" or "" when nothing is detected


# --------------------------------------------------------------------------
# Colour masks / ROI helpers
# --------------------------------------------------------------------------

def _color_masks(hsv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    hue = hsv[:, :, 0]
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]
    red = ((hue <= 12) | (hue >= 168)) & (sat >= 90) & (val >= 140)
    blue = (hue >= 95) & (hue <= 135) & (sat >= 90) & (val >= 120)
    return red, blue


def beacon_energies(frame: np.ndarray) -> tuple[float, float]:
    """Return the fraction of pixels that look like a saturated red or blue lamp."""
    if frame is None or frame.size == 0 or frame.ndim != 3:
        return 0.0, 0.0
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    red, blue = _color_masks(hsv)
    area = float(red.size)
    return float(red.sum()) / area, float(blue.sum()) / area


def _clip_box(box: Sequence[float], width: int, height: int) -> Optional[tuple[int, int, int, int]]:
    x1, y1, x2, y2 = (float(v) for v in box[:4])
    ix1, iy1 = int(max(0, np.floor(min(x1, x2)))), int(max(0, np.floor(min(y1, y2))))
    ix2, iy2 = int(min(width, np.ceil(max(x1, x2)))), int(min(height, np.ceil(max(y1, y2))))
    if ix2 - ix1 < 2 or iy2 - iy1 < 2:
        return None
    return ix1, iy1, ix2, iy2


def roof_strip(box: Sequence[float], fraction: float = ROOF_FRACTION,
               min_height: float = 8.0) -> Box:
    """Top ``fraction`` of a vehicle box, slightly widened, at least ``min_height`` px tall."""
    x1, y1, x2, y2 = (float(v) for v in box[:4])
    height = max(0.0, y2 - y1)
    width = max(0.0, x2 - x1)
    strip_h = max(min_height, height * fraction)
    pad_x = width * 0.05
    return x1 - pad_x, y1 - strip_h * 0.15, x2 + pad_x, y1 + strip_h


def expand_box(box: Sequence[float], margin: float = 0.15) -> Box:
    """Grow a box by ``margin`` of its size on each side (lamp glow / box jitter)."""
    x1, y1, x2, y2 = (float(v) for v in box[:4])
    w, h = x2 - x1, y2 - y1
    return x1 - w * margin, y1 - h * margin, x2 + w * margin, y2 + h * margin


def build_beacon_rois(lightbar_boxes: Iterable[Sequence[float]] = (),
                      emergency_boxes: Iterable[Sequence[float]] = (),
                      vehicle_boxes: Iterable[Sequence[float]] = (),
                      use_vehicle_fallback: bool = True) -> list[Box]:
    """Candidate beacon regions.

    * every ``lightbar`` box (expanded a little),
    * the roof strip of every ``emergency_vehicle`` box,
    * the roof strip of every ``yolov8n`` vehicle box when ``use_vehicle_fallback``
      is true (used when the lightbar model found nothing, i.e. low recall).
    """
    rois: list[Box] = [expand_box(b) for b in lightbar_boxes]
    rois += [roof_strip(b) for b in emergency_boxes]
    if use_vehicle_fallback:
        rois += [roof_strip(b) for b in vehicle_boxes]
    return rois


def beacon_features(frame: np.ndarray,
                    rois: Optional[Sequence[Sequence[float]]] = None
                    ) -> tuple[float, float, tuple[float, float], tuple[float, float]]:
    """Return ``(red_fraction, blue_fraction, red_centroid, blue_centroid)``.

    Fractions are relative to the frame area (``rois is None``) or to the area
    of the union of the ROIs. Centroids are ``(x, y)`` in units of the frame
    diagonal, or ``(nan, nan)`` when that colour is absent.
    """
    nan2 = (float("nan"), float("nan"))
    if frame is None or frame.size == 0 or frame.ndim != 3:
        return 0.0, 0.0, nan2, nan2
    height, width = frame.shape[:2]
    diag = float(np.hypot(width, height))
    if rois is None:
        region = frame
        mask = None
        ox = oy = 0
    else:
        boxes = [b for b in (_clip_box(r, width, height) for r in rois) if b is not None]
        if not boxes:
            return 0.0, 0.0, nan2, nan2
        ox = min(b[0] for b in boxes)
        oy = min(b[1] for b in boxes)
        ex = max(b[2] for b in boxes)
        ey = max(b[3] for b in boxes)
        region = frame[oy:ey, ox:ex]
        mask = np.zeros(region.shape[:2], dtype=bool)
        for x1, y1, x2, y2 in boxes:
            mask[y1 - oy:y2 - oy, x1 - ox:x2 - ox] = True
    hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
    red, blue = _color_masks(hsv)
    if mask is not None:
        red = red & mask
        blue = blue & mask
        area = float(mask.sum())
    else:
        area = float(red.size)
    if area <= 0:
        return 0.0, 0.0, nan2, nan2

    def centroid(mask_: np.ndarray) -> tuple[float, float]:
        ys, xs = np.nonzero(mask_)
        if xs.size == 0:
            return nan2
        return (float(xs.mean()) + ox) / diag, (float(ys.mean()) + oy) / diag

    return float(red.sum()) / area, float(blue.sum()) / area, centroid(red), centroid(blue)


# --------------------------------------------------------------------------
# Detector
# --------------------------------------------------------------------------

class EmergencyBeaconDetector:
    def __init__(
        self,
        window_seconds: float = 4.0,
        min_span_seconds: float = 2.5,
        min_hz: float = 0.7,
        max_hz: float = 8.0,
        confirm_seconds: float = 0.5,
        clear_seconds: float = 1.2,
        min_energy: float = 0.0004,
        roi_min_energy: float = 0.02,
        max_separation: float = 0.25,
        min_depth: float = 0.5,
        max_interval_cv: float = 0.45,
        burst_peak_ratio: float = 14.0,
        burst_channel_ratio: float = 10.0,
        burst_min_share: float = 0.08,
        alt_peak_ratio: float = 15.0,
        burst_channel_share: float = 0.05,
        burst_channel_low: float = 2.0,
    ) -> None:
        if window_seconds < min_span_seconds:
            raise ValueError("window_seconds must be >= min_span_seconds")
        if min_hz <= 0 or max_hz <= min_hz:
            raise ValueError("beacon band must satisfy 0 < min_hz < max_hz")
        self.window_seconds = float(window_seconds)
        self.min_span_seconds = float(min_span_seconds)
        self.min_hz = float(min_hz)
        self.max_hz = float(max_hz)
        self.confirm_seconds = float(confirm_seconds)
        self.clear_seconds = float(clear_seconds)
        self.min_energy = float(min_energy)
        self.roi_min_energy = float(roi_min_energy)
        self.max_separation = float(max_separation)
        self.min_depth = float(min_depth)
        self.max_interval_cv = float(max_interval_cv)
        self.burst_peak_ratio = float(burst_peak_ratio)
        self.burst_channel_ratio = float(burst_channel_ratio)
        self.burst_min_share = float(burst_min_share)
        self.alt_peak_ratio = float(alt_peak_ratio)
        self.burst_channel_share = float(burst_channel_share)
        self.burst_channel_low = float(burst_channel_low)
        # (timestamp, red, blue, red_centroid, blue_centroid)
        self._samples: list[tuple] = []
        self._roi_mode: Optional[bool] = None
        self._latched = False
        self._hit_since: float | None = None
        self._miss_since: float | None = None
        self._frequency_hz = 0.0
        self._alternating = False
        self._confidence = 0.0
        self._mode = ""

    def reset(self) -> None:
        self._samples.clear()
        self._roi_mode = None
        self._latched = False
        self._hit_since = None
        self._miss_since = None
        self._frequency_hz = 0.0
        self._alternating = False
        self._confidence = 0.0
        self._mode = ""

    def update(self, frame: np.ndarray, timestamp: float,
               rois: Optional[Sequence[Sequence[float]]] = None) -> EmergencyReport:
        """Feed one frame.

        ``rois=None`` scans the whole frame. A list (possibly empty) scans only
        those ``x1, y1, x2, y2`` boxes; an empty list means "no candidate
        vehicle/lightbar this frame" and contributes no colour energy.
        """
        roi_mode = rois is not None
        if self._roi_mode is not None and roi_mode != self._roi_mode:
            self.reset()  # energies are normalised differently; do not mix them
        self._roi_mode = roi_mode
        red, blue, red_c, blue_c = beacon_features(frame, rois)
        self._samples.append((float(timestamp), red, blue, red_c, blue_c))
        cutoff = float(timestamp) - self.window_seconds
        if self._samples and self._samples[0][0] < cutoff:
            self._samples = [s for s in self._samples if s[0] >= cutoff]

        raw, reason = self._evaluate(float(timestamp))
        detected, reason = self._apply_hysteresis(raw, reason, float(timestamp))
        active = detected or raw
        return EmergencyReport(
            detected=detected,
            confidence=self._confidence if active else 0.0,
            frequency_hz=self._frequency_hz if active else 0.0,
            alternating=self._alternating if active else False,
            red_level=self._samples[-1][1],
            blue_level=self._samples[-1][2],
            reason=reason,
            mode=self._mode if active else "",
        )

    def _apply_hysteresis(self, raw: bool, reason: str, timestamp: float) -> tuple[bool, str]:
        if raw:
            self._miss_since = None
            if self._hit_since is None:
                self._hit_since = timestamp
            held = timestamp - self._hit_since
            if self._latched or held >= self.confirm_seconds:
                self._latched = True
                return True, "confirmed"
            return False, "confirming"
        self._hit_since = None
        if not self._latched:
            return False, reason
        if self._miss_since is None:
            self._miss_since = timestamp
        if timestamp - self._miss_since >= self.clear_seconds:
            self._latched = False
            self._miss_since = None
            self._confidence = 0.0
            self._frequency_hz = 0.0
            self._alternating = False
            self._mode = ""
            return False, "cleared"
        return True, "holding"

    def _evaluate(self, timestamp: float) -> tuple[bool, str]:
        self._mode = ""
        if len(self._samples) < 8:
            return False, "warming_up"
        times = np.asarray([s[0] for s in self._samples], dtype=np.float64)
        red = np.asarray([s[1] for s in self._samples], dtype=np.float64)
        blue = np.asarray([s[2] for s in self._samples], dtype=np.float64)
        red_xy = np.asarray([s[3] for s in self._samples], dtype=np.float64)
        blue_xy = np.asarray([s[4] for s in self._samples], dtype=np.float64)
        span = float(times[-1] - times[0])
        if span < self.min_span_seconds:
            return False, "warming_up"

        fps = (len(times) - 1) / span
        nyquist = 0.5 * fps
        band_max = min(self.max_hz, nyquist * 0.85)
        if band_max <= self.min_hz:
            return False, "fps_too_low"

        floor = self.roi_min_energy if self._roi_mode else self.min_energy
        if float(np.ptp(red)) < floor or float(np.ptp(blue)) < floor:
            return False, "color_missing"
        red_on = float(np.mean(red > floor * 0.5))
        blue_on = float(np.mean(blue > floor * 0.5))
        if red_on < 0.12 or blue_on < 0.12:
            return False, "color_missing"

        # Both colours must genuinely switch on/off (rejects steady signs/lamps).
        depth_r, depth_b = _depth(red), _depth(blue)
        if depth_r < self.min_depth or depth_b < self.min_depth:
            return False, "not_flashing"

        # Red and blue must come from the same place.
        # (median centroid of each colour over the window, so anti-phase
        # strobes that never share a frame are still compared)
        red_ok = np.isfinite(red_xy[:, 0])
        blue_ok = np.isfinite(blue_xy[:, 0])
        if red_ok.sum() >= 2 and blue_ok.sum() >= 2:
            gap = float(np.hypot(*(np.median(red_xy[red_ok], axis=0)
                                   - np.median(blue_xy[blue_ok], axis=0))))
            if gap > self.max_separation:
                return False, "colors_apart"

        # Red and blue lamps rarely cover the same area (a blue lamp can be 5x the
        # red one), so compare their *shapes*: scale each to [0, 1] on its own.
        red_n, blue_n = _normalize(red), _normalize(blue)
        dt = span / (len(times) - 1)

        rate_alt = _crossing_hz(red_n, blue_n, times)
        corr = _correlation(red_n, blue_n)
        alternating = bool(np.isfinite(corr) and corr <= -0.25)
        in_band_alt = self.min_hz <= rate_alt <= band_max
        # Chance anti-correlation of random flicker also crosses zero at a few Hz;
        # a real strobe has one dominant spectral peak in the band.
        _, _, alt_ratio, alt_low = _band_peak(red_n - blue_n, dt, self.min_hz, band_max)
        alt_coherent = alt_ratio >= self.alt_peak_ratio and alt_low <= 1.0

        # Burst mode: red, blue and red+blue all share one spectral peak in band.
        sum_hz, sum_share, sum_ratio, sum_low = _band_peak(red_n + blue_n, dt, self.min_hz, band_max)
        red_hz, red_share, red_ratio, red_low = _band_peak(red_n, dt, self.min_hz, band_max)
        blue_hz, blue_share, blue_ratio, blue_low = _band_peak(blue_n, dt, self.min_hz, band_max)
        burst_ok = False
        burst_rate = 0.0
        if red_hz > 0 and blue_hz > 0 and sum_hz > 0:
            burst_rate = sum_hz
            tol_b = min(1.5, max(0.4, 0.3 * burst_rate))
            burst_ok = (sum_ratio >= self.burst_peak_ratio
                        and sum_low <= 1.0  # fundamental is not below the band (harmonics only)
                        and sum_share >= self.burst_min_share
                        and red_ratio >= self.burst_channel_ratio
                        and blue_ratio >= self.burst_channel_ratio
                        # Each colour must itself flash in band. A single slow transit
                        # (a red or blue vehicle driving through the ROI) puts its power
                        # below the band and has a tiny in-band share, even though its
                        # peak-to-median ratio looks large on a sparse signal.
                        and red_share >= self.burst_channel_share
                        and blue_share >= self.burst_channel_share
                        and red_low <= self.burst_channel_low
                        and blue_low <= self.burst_channel_low
                        and abs(red_hz - blue_hz) <= tol_b
                        and abs(sum_hz - 0.5 * (red_hz + blue_hz)) <= tol_b)

        if alternating and in_band_alt and alt_coherent:
            mode, rate = "alternating", rate_alt
        elif burst_ok:
            mode, rate = "burst", burst_rate
        else:
            self._frequency_hz = float(rate_alt or burst_rate)
            self._alternating = alternating
            self._confidence = 0.0
            return False, "no_beacon"

        # Independent confirmation of the rate, and a veto from a strong
        # out-of-band spectral peak. Anti-phase colours differ; in-phase bursts add.
        series = (red_n - blue_n) if mode == "alternating" else (red_n + blue_n)
        fft_hz, fft_ratio = _dominant_hz(series, dt)
        tol = min(1.5, max(0.4, 0.3 * rate))
        fft_in_band = self.min_hz <= fft_hz <= band_max
        contradicts = (not fft_in_band) and fft_ratio >= 0.45 and abs(fft_hz - rate) > tol
        if mode == "alternating":
            fft_agrees = fft_in_band and abs(fft_hz - rate) <= tol
        else:
            # second opinion: regular rising edges of both colours at about the same rate
            rate_r = _periodic_rate(_rising_edges(red, times, floor), 0.6)
            rate_b = _periodic_rate(_rising_edges(blue, times, floor), 0.6)
            fft_agrees = (rate_r > 0 and rate_b > 0
                          and abs(rate_r - rate) <= tol and abs(rate_b - rate) <= tol)

        confidence = beacon_confidence(mode, fft_agrees, contradicts)
        self._frequency_hz = float(rate)
        self._alternating = alternating
        self._confidence = confidence
        if confidence >= CONFIDENCE_THRESHOLD and not contradicts:
            self._mode = mode
            return True, "pattern"
        return False, "no_beacon"


CONFIDENCE_THRESHOLD = 0.8


def beacon_confidence(mode: str, fft_agrees: bool, contradicts: bool) -> float:
    """Confidence in [0, 1], scored in whole points so a boundary value such as
    45 + 25 + 10 compares as exactly 0.80 (0.45 + 0.25 + 0.10 is 0.7999999999999999)."""
    points = 45                       # rate inside the beacon band
    if mode == "alternating":
        points += 35                  # anti-phase red/blue
    else:
        points += 25 + 10             # both colours pulse at one shared rate
    if fft_agrees:
        points += 20
    if contradicts:
        points -= 35
    return max(0, min(100, points)) / 100.0


# --------------------------------------------------------------------------
# Signal helpers
# --------------------------------------------------------------------------

def _normalize(series: np.ndarray) -> np.ndarray:
    """Scale a series to [0, 1] by its own 5th/95th percentile (robust to a glare frame)."""
    lo = float(np.percentile(series, 5))
    hi = float(np.percentile(series, 95))
    if hi - lo <= 1e-12:
        return np.zeros_like(series, dtype=np.float64)
    return np.clip((series - lo) / (hi - lo), 0.0, 1.0)


def _band_peak(series: np.ndarray, dt: float, fmin: float, fmax: float
               ) -> tuple[float, float, float, float]:
    """Strongest spectral peak inside [fmin, fmax].

    Returns ``(freq_hz, share_of_power, peak_to_median, low_ratio)``. A real
    periodic flash gives a peak far above the median spectrum bin (tens of
    times); random flicker only reaches single digits. ``low_ratio`` is the
    strongest power between 0.15 Hz and ``fmin`` divided by the in-band peak:
    above 1 means the fundamental lies below the band (a 0.4 Hz flasher whose
    harmonics land in band), which must not count.
    """
    if series.size < 12 or dt <= 0:
        return 0.0, 0.0, 0.0, 0.0
    centered = series - float(np.mean(series))
    if float(np.max(np.abs(centered))) <= 1e-12:
        return 0.0, 0.0, 0.0, 0.0
    power = np.abs(np.fft.rfft(centered * np.hanning(centered.size))) ** 2
    freqs = np.fft.rfftfreq(centered.size, d=dt)
    power[0] = 0.0
    band = (freqs >= fmin) & (freqs <= fmax)
    if not band.any():
        return 0.0, 0.0, 0.0, 0.0
    idx = int(np.argmax(np.where(band, power, 0.0)))
    median = float(np.median(power[1:])) + 1e-12
    low = (freqs >= 0.15) & (freqs < fmin)
    low_peak = float(power[low].max()) if low.any() else 0.0
    return (float(freqs[idx]), float(power[idx] / (power.sum() + 1e-12)),
            float(power[idx] / median), low_peak / (float(power[idx]) + 1e-12))


def _correlation(red: np.ndarray, blue: np.ndarray) -> float:
    if float(np.std(red)) < 1e-8 or float(np.std(blue)) < 1e-8:
        return 0.0
    return float(np.corrcoef(red, blue)[0, 1])


def _depth(series: np.ndarray) -> float:
    """Modulation depth in [0, 1]: ~0 for a steady level, ~1 for full on/off flashing."""
    hi = float(np.percentile(series, 90))
    lo = float(np.percentile(series, 10))
    if hi <= 1e-12:
        return 0.0
    return (hi - lo) / hi


def _rising_edges(series: np.ndarray, times: np.ndarray, floor: float) -> np.ndarray:
    """Times at which the series switches on (hysteresis at 50 %/30 % of its peak)."""
    peak = float(np.percentile(series, 95))
    if peak < floor:
        return np.empty(0)
    on_level, off_level = 0.5 * peak, 0.3 * peak
    state = bool(series[0] >= on_level)
    edges: list[float] = []
    for t, v in zip(times[1:], series[1:]):
        if not state and v >= on_level:
            state = True
            edges.append(float(t))
        elif state and v <= off_level:
            state = False
    return np.asarray(edges)


def _periodic_rate(edges: np.ndarray, max_cv: float) -> float:
    """Flash rate from regularly spaced edges (>= 3 edges), or 0 if irregular."""
    if edges.size < 3:
        return 0.0
    intervals = np.diff(edges)
    mean = float(np.mean(intervals))
    if mean <= 0:
        return 0.0
    if float(np.std(intervals)) / mean > max_cv:
        return 0.0
    return 1.0 / float(np.median(intervals))


def _crossing_hz(red: np.ndarray, blue: np.ndarray, times: np.ndarray) -> float:
    """Flash rate over the active part of the window, so a quiet lead-in does not dilute it."""
    diff = red - blue
    amplitude = float(np.percentile(np.abs(diff), 90))
    if amplitude <= 0:
        return 0.0
    level = diff / amplitude
    active = np.abs(level) >= 0.4
    if int(active.sum()) < 4:
        return 0.0
    indexes = np.flatnonzero(active)
    duration = float(times[indexes[-1]] - times[indexes[0]])
    if duration <= 0:
        return 0.0
    signs = np.sign(level)
    signs[~active] = 0
    nonzero = signs[signs != 0]
    crossings = int(np.count_nonzero(nonzero[1:] * nonzero[:-1] < 0))
    return float(crossings / duration / 2.0)


def _dominant_hz(series: np.ndarray, dt: float) -> tuple[float, float]:
    if series.size < 12 or dt <= 0:
        return 0.0, 0.0
    centered = series - float(np.mean(series))
    if float(np.max(np.abs(centered))) <= 0:
        return 0.0, 0.0
    window = np.hanning(centered.size)
    spectrum = np.abs(np.fft.rfft(centered * window)) ** 2
    freqs = np.fft.rfftfreq(centered.size, d=dt)
    spectrum[0] = 0.0
    total = float(spectrum.sum()) + 1e-12
    index = int(np.argmax(spectrum))
    return float(freqs[index]), float(spectrum[index] / total)
