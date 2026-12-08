"""
Clean, modern Desktop UI for the 4-road Adaptive Smart Traffic Light Controller.

Features:
- Streamlined, low-clutter dark dashboard layout (single compact toolbar per lane,
  subtle active-lane border highlight, clean top status bar).
- Per-lane video selector dropdown, previous/next buttons, '+ Add', and 'Delete'
  pinned cleanly below each video without crowding vertical video space.
- Manual "Equal Timing Fallback" toggle (uses --fallback-green fixed duration
  across all four lanes during mechanism/detection failure):
  - Preserves the exact lane-switching sequence (round-robin order & fairness
    round progress) when toggled on or off.
  - Keeps the currently active lane in motion without resetting or jumping, and
    starts any subsequent recheck/continuation directly from that active lane.
- Pausing videos also freezes the signal timer so remaining time does not count
  down while paused, and resumes seamlessly when unpaused.
- Lightweight background inference worker + frame caching so the UI stays smooth
  and responsive without blocking the Tkinter main thread.
"""
from __future__ import annotations

import argparse
import sys
import threading
import time
import tkinter as tk
from dataclasses import dataclass, field
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Optional

import cv2
import numpy as np
from ultralytics import YOLO

from emergency_detector import EmergencyBeaconDetector, EmergencyReport
from main import (
    BeaconRoiTracker,
    EMERGENCY_CONF,
    FairDemandScheduler,
    RoadState,
    VEHICLE_COCO_IDS,
    annotate_frame,
    boxes_from_result,
    emergency_class_kinds,
    resolve_emergency_model,
)


@dataclass
class LaneSlot:
    index: int
    name: str
    playlist: list[Path] = field(default_factory=list)
    active_video_idx: int = -1
    road: Optional[RoadState] = None
    detector: EmergencyBeaconDetector = field(default_factory=EmergencyBeaconDetector)
    roi_tracker: BeaconRoiTracker = field(default_factory=BeaconRoiTracker)
    last_result: object = None
    beacon_rois: list = field(default_factory=list)
    frame_index: int = 0
    next_frame_due: float = 0.0
    photo_image: Optional[tk.PhotoImage] = None
    last_render_key: tuple = ()
    infer_pending: bool = False


def bgr_to_photoimage(bgr_frame: np.ndarray, target_w: int, target_h: int) -> tk.PhotoImage:
    """Convert an OpenCV BGR frame to a letterboxed Tk PhotoImage via PPM bytes."""
    h, w = bgr_frame.shape[:2]
    if h <= 0 or w <= 0 or target_w <= 0 or target_h <= 0:
        canvas = np.zeros((max(1, target_h), max(1, target_w), 3), dtype=np.uint8)
    else:
        scale = min(target_w / w, target_h / h)
        nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
        resized = cv2.resize(bgr_frame, (nw, nh), interpolation=cv2.INTER_AREA)
        canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
        x, y = (target_w - nw) // 2, (target_h - nh) // 2
        canvas[y : y + nh, x : x + nw] = resized

    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    header = f"P6 {rgb.shape[1]} {rgb.shape[0]} 255\n".encode("ascii")
    return tk.PhotoImage(data=header + rgb.tobytes(), format="PPM")


class TrafficControllerUI:
    # Muted slate/emerald/amber/crimson palette for a clean, low-strain dashboard
    BG_ROOT = "#0f1115"
    BG_HEADER = "#161920"
    BG_CARD = "#181c24"
    BG_CARD_BAR = "#1f242e"
    BG_CANVAS = "#0b0d10"
    BORDER_IDLE = "#282e3b"
    BORDER_GREEN = "#2ea043"
    BORDER_YELLOW = "#d29922"
    TEXT_PRIMARY = "#f0f6fc"
    TEXT_MUTED = "#8b949e"

    def __init__(self, root: tk.Tk, args: argparse.Namespace) -> None:
        self.root = root
        self.args = args
        self.root.title("Adaptive Smart Traffic Controller")
        self.root.geometry(f"{args.display_width}x{args.display_height}")
        self.root.minsize(1060, 700)
        self.root.configure(bg=self.BG_ROOT)

        self._infer_lock = threading.Lock()
        self.model = YOLO(args.model)
        emergency_path = resolve_emergency_model(args.emergency_model)
        if args.emergency_model not in (None, "") and emergency_path is not None and not Path(emergency_path).exists():
            raise FileNotFoundError(f"Emergency model not found: {emergency_path}")
        self.emergency_model = YOLO(emergency_path) if emergency_path else None
        self.emergency_kinds = (
            emergency_class_kinds(self.emergency_model.names) if self.emergency_model is not None else {}
        )

        self.scheduler = FairDemandScheduler(
            min_green=args.min_green,
            max_green=args.max_green,
            yellow=args.yellow,
            preempt_floor=args.preempt_floor,
            preempt_green=args.preempt_green,
        )

        self.paused = False
        self._pause_started_at: Optional[float] = None
        self.loop_videos = tk.BooleanVar(value=True)
        self.auto_recheck = tk.BooleanVar(value=True)
        self.equal_fallback = tk.BooleanVar(value=False)

        self.slots: list[LaneSlot] = [
            LaneSlot(index=i, name=f"Road {i + 1}") for i in range(4)
        ]

        self.cards: list[tk.Frame] = []
        self.video_labels: list[tk.Label] = []
        self.signal_badges: list[tk.Label] = []
        self.lane_stats_labels: list[tk.Label] = []
        self.video_combos: list[ttk.Combobox] = []
        self.count_badges: list[tk.Label] = []

        self._build_ui()
        self._load_initial_videos(args.videos)

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self._tick()

    def _build_ui(self) -> None:
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure(
            "Clean.TCombobox",
            fieldbackground="#242934",
            background="#242934",
            foreground=self.TEXT_PRIMARY,
            bordercolor="#30363d",
            arrowcolor=self.TEXT_PRIMARY,
            padding=3,
        )
        style.map(
            "Clean.TCombobox",
            fieldbackground=[("readonly", "#242934")],
            selectbackground=[("readonly", "#242934")],
            selectforeground=[("readonly", self.TEXT_PRIMARY)],
        )

        # Clean Top Navigation & Status Bar
        top_bar = tk.Frame(self.root, bg=self.BG_HEADER, height=62, padx=16, pady=10)
        top_bar.pack(side=tk.TOP, fill=tk.X)
        top_bar.pack_propagate(False)

        self.phase_var = tk.StringVar(value="PHASE: STARTUP  •  ACTIVE: None  •  0.0s")
        self.round_var = tk.StringVar(value="Fairness Round: -  •  Mode: Adaptive Demand")

        left_info = tk.Frame(top_bar, bg=self.BG_HEADER)
        left_info.pack(side=tk.LEFT, fill=tk.Y)
        tk.Label(
            left_info, textvariable=self.phase_var, bg=self.BG_HEADER, fg=self.TEXT_PRIMARY,
            font=("Segoe UI", 12, "bold")
        ).pack(anchor="w")
        tk.Label(
            left_info, textvariable=self.round_var, bg=self.BG_HEADER, fg=self.TEXT_MUTED,
            font=("Segoe UI", 9)
        ).pack(anchor="w")

        # Right-aligned Global Controls
        controls = tk.Frame(top_bar, bg=self.BG_HEADER)
        controls.pack(side=tk.RIGHT)

        self.fallback_chk = tk.Checkbutton(
            controls,
            text=f"Equal Timing Fallback ({self.args.fallback_green:.0f}s)",
            variable=self.equal_fallback,
            command=self._on_fallback_toggle,
            bg=self.BG_HEADER,
            fg="#f2cc60",
            selectcolor="#242934",
            activebackground=self.BG_HEADER,
            activeforeground="#f2cc60",
            font=("Segoe UI", 9, "bold"),
            cursor="hand2",
        )
        self.fallback_chk.pack(side=tk.LEFT, padx=(0, 10))

        tk.Checkbutton(
            controls, text="Loop", variable=self.loop_videos,
            bg=self.BG_HEADER, fg=self.TEXT_PRIMARY, selectcolor="#242934",
            activebackground=self.BG_HEADER, activeforeground=self.TEXT_PRIMARY,
            font=("Segoe UI", 9), cursor="hand2"
        ).pack(side=tk.LEFT, padx=6)

        tk.Checkbutton(
            controls, text="Auto-Recheck", variable=self.auto_recheck,
            bg=self.BG_HEADER, fg=self.TEXT_PRIMARY, selectcolor="#242934",
            activebackground=self.BG_HEADER, activeforeground=self.TEXT_PRIMARY,
            font=("Segoe UI", 9), cursor="hand2"
        ).pack(side=tk.LEFT, padx=(6, 12))

        self._make_btn(controls, "Recheck Lanes", self.recheck_all_lanes, "#1f6feb").pack(side=tk.LEFT, padx=3)
        self._make_btn(controls, "Auto Mode", lambda: self.scheduler.request_manual(None), "#238636").pack(side=tk.LEFT, padx=3)
        self.pause_btn = self._make_btn(controls, "Pause", self._toggle_pause, "#30363d")
        self.pause_btn.pack(side=tk.LEFT, padx=(3, 0))

        # Subtle divider line
        tk.Frame(self.root, bg="#21262d", height=1).pack(side=tk.TOP, fill=tk.X)

        # 2x2 Grid for the 4 Roads
        grid_frame = tk.Frame(self.root, bg=self.BG_ROOT, padx=12, pady=12)
        grid_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        for r in range(2):
            grid_frame.rowconfigure(r, weight=1, uniform="lane_row")
        for c in range(2):
            grid_frame.columnconfigure(c, weight=1, uniform="lane_col")

        for i in range(4):
            row_idx, col_idx = divmod(i, 2)
            card = tk.Frame(
                grid_frame,
                bg=self.BG_CARD,
                highlightbackground=self.BORDER_IDLE,
                highlightthickness=2,
            )
            card.grid(row=row_idx, column=col_idx, sticky="nsew", padx=7, pady=7)
            card.columnconfigure(0, weight=1)
            card.rowconfigure(0, weight=0)  # Header
            card.rowconfigure(1, weight=1)  # Video viewport
            card.rowconfigure(2, weight=0)  # Single clean bottom toolbar
            self.cards.append(card)

            # Row 0: Clean Card Header
            header = tk.Frame(card, bg=self.BG_CARD_BAR, padx=10, pady=6)
            header.grid(row=0, column=0, sticky="ew")

            tk.Label(
                header, text=f"Road {i + 1}", bg=self.BG_CARD_BAR, fg=self.TEXT_PRIMARY,
                font=("Segoe UI", 10, "bold")
            ).pack(side=tk.LEFT)

            badge = tk.Label(
                header, text="RED", bg="#da3633", fg="#ffffff",
                font=("Segoe UI", 8, "bold"), padx=8, pady=2
            )
            badge.pack(side=tk.LEFT, padx=(10, 8))
            self.signal_badges.append(badge)

            stats_lbl = tk.Label(
                header, text="Vehicles: 0  •  Demand: 0.0", bg=self.BG_CARD_BAR, fg=self.TEXT_MUTED,
                font=("Segoe UI", 9)
            )
            stats_lbl.pack(side=tk.LEFT)
            self.lane_stats_labels.append(stats_lbl)

            self._make_btn(
                header, "Prioritize Next", lambda idx=i: self._prioritize_lane(idx),
                "#262c36", fg="#58a6ff", padx=8, pady=2, font_size=8
            ).pack(side=tk.RIGHT)

            # Row 1: Bounded Video Area
            vid_container = tk.Frame(card, bg=self.BG_CANVAS, height=140)
            vid_container.grid(row=1, column=0, sticky="nsew")
            vid_container.grid_propagate(False)
            vid_container.rowconfigure(0, weight=1)
            vid_container.columnconfigure(0, weight=1)

            vid_lbl = tk.Label(
                vid_container,
                text=f"Road {i + 1}\nClick '+ Add' below to load traffic video",
                bg=self.BG_CANVAS,
                fg="#484f58",
                font=("Segoe UI", 10),
            )
            vid_lbl.grid(row=0, column=0, sticky="nsew")
            self.video_labels.append(vid_lbl)

            # Row 2: Single Streamlined Bottom Toolbar (Dropdown + Nav + Add + Delete)
            footer = tk.Frame(card, bg=self.BG_CARD_BAR, padx=10, pady=6)
            footer.grid(row=2, column=0, sticky="ew")

            count_lbl = tk.Label(
                footer, text="0/0", bg="#262c36", fg=self.TEXT_MUTED,
                font=("Segoe UI", 8), padx=6, pady=2
            )
            count_lbl.pack(side=tk.LEFT, padx=(0, 6))
            self.count_badges.append(count_lbl)

            combo = ttk.Combobox(footer, state="readonly", style="Clean.TCombobox", font=("Segoe UI", 9))
            combo.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6))
            combo.bind("<<ComboboxSelected>>", lambda e, idx=i: self._on_combo_select(idx))
            self.video_combos.append(combo)

            self._make_btn(
                footer, "◀", lambda idx=i: self._cycle_video(idx, -1),
                "#262c36", padx=6, pady=2, font_size=8
            ).pack(side=tk.LEFT, padx=1)

            self._make_btn(
                footer, "▶", lambda idx=i: self._cycle_video(idx, 1),
                "#262c36", padx=6, pady=2, font_size=8
            ).pack(side=tk.LEFT, padx=(1, 6))

            self._make_btn(
                footer, "+ Add", lambda idx=i: self.add_videos_to_lane(idx),
                "#238636", padx=9, pady=2, font_size=8
            ).pack(side=tk.LEFT, padx=2)

            self._make_btn(
                footer, "Delete", lambda idx=i: self.remove_selected_video(idx),
                "#b62324", padx=8, pady=2, font_size=8
            ).pack(side=tk.LEFT, padx=(2, 0))

    def _make_btn(
        self,
        parent: tk.Widget,
        text: str,
        command,
        bg: str,
        fg: str = "#ffffff",
        padx: int = 10,
        pady: int = 4,
        font_size: int = 9,
    ) -> tk.Button:
        return tk.Button(
            parent,
            text=text,
            command=command,
            bg=bg,
            fg=fg,
            activebackground=bg,
            activeforeground=fg,
            relief="flat",
            bd=0,
            padx=padx,
            pady=pady,
            font=("Segoe UI", font_size, "bold"),
            cursor="hand2",
        )

    def _on_fallback_toggle(self) -> None:
        """
        Toggle Equal Timing Fallback while preserving:
        1. The currently active lane in motion (`scheduler.current` and `scheduler.phase`).
        2. The exact lane-switching sequence (`round_robin_cursor`, `served_in_round`,
           `last_served`, `manual_next`, and `emergency_queue`) so subsequent
           rechecking continues directly from the active lane in order.
        """
        now = time.monotonic()
        active_lane = self.scheduler.current

        # Keep the cursor anchored right after the lane currently in motion
        if active_lane is not None:
            self.scheduler.round_robin_cursor = (active_lane + 1) % len(self.slots)

        if self.auto_recheck.get():
            # Recheck starting from the active lane in motion without resetting the scheduler
            self.recheck_all_lanes(reset_scheduler=False, start_lane=active_lane)

        self._apply_fallback_to_current_phase(now)

    def _apply_fallback_to_current_phase(self, now: float) -> None:
        """Keep the active lane/phase in motion and update its duration cleanly."""
        cur = self.scheduler.current
        if cur is None:
            return
        if self.scheduler.phase == "GREEN":
            slot = self.slots[cur]
            demand = 0.0 if (slot.road is None or slot.road.ended) else slot.road.demand
            new_dur = self._effective_green_duration(demand)
            elapsed = max(0.0, now - self.scheduler.phase_started)
            self.scheduler.phase_duration = max(new_dur, elapsed + 1.0)
        elif self.scheduler.phase == "PREEMPT":
            elapsed = max(0.0, now - self.scheduler.phase_started)
            self.scheduler.phase_duration = max(float(self.args.preempt_green), elapsed + 1.0)

    def _effective_green_duration(self, demand: float) -> float:
        if self.equal_fallback.get():
            return float(self.args.fallback_green)
        return self.scheduler.green_duration(demand)

    def _ordered_slots_from(self, start_lane: Optional[int] = None) -> list[LaneSlot]:
        """Return slots ordered starting from `start_lane` (the lane in motion) and wrapping around."""
        n = len(self.slots)
        if start_lane is None or not (0 <= start_lane < n):
            return list(self.slots)
        return [self.slots[(start_lane + offset) % n] for offset in range(n)]

    def _load_initial_videos(self, cli_videos: Optional[list[str]]) -> None:
        base_dir = Path(__file__).resolve().parent
        candidates = cli_videos if cli_videos else [str(base_dir / f"road{i}.mp4") for i in (1, 2, 3, 4)]
        for i, vpath in enumerate(candidates[:4]):
            p = Path(vpath)
            if p.exists():
                self.slots[i].playlist.append(p)
                self._refresh_lane_widgets(i)
                self.switch_lane_video(i, 0, trigger_recheck=False)
        self.recheck_all_lanes(reset_scheduler=True)

    def add_videos_to_lane(self, lane_idx: int) -> None:
        paths = filedialog.askopenfilenames(
            title=f"Select Video File(s) for Road {lane_idx + 1}",
            filetypes=[
                ("Video files", "*.mp4 *.avi *.mov *.mkv *.webm *.m4v"),
                ("All files", "*.*"),
            ],
        )
        if not paths:
            return
        slot = self.slots[lane_idx]
        first_new_index = None
        for p_str in paths:
            p = Path(p_str)
            if p not in slot.playlist:
                slot.playlist.append(p)
                if first_new_index is None:
                    first_new_index = len(slot.playlist) - 1
            elif first_new_index is None:
                first_new_index = slot.playlist.index(p)

        self._refresh_lane_widgets(lane_idx)
        if first_new_index is not None:
            self.switch_lane_video(lane_idx, first_new_index, trigger_recheck=self.auto_recheck.get())

    def remove_selected_video(self, lane_idx: int) -> None:
        slot = self.slots[lane_idx]
        if not slot.playlist or slot.active_video_idx < 0:
            return
        removed_idx = slot.active_video_idx
        slot.playlist.pop(removed_idx)
        if not slot.playlist:
            if slot.road is not None:
                slot.road.cap.release()
                slot.road = None
            slot.active_video_idx = -1
            slot.last_result = None
            slot.last_render_key = ()
            slot.detector.reset()
            self._refresh_lane_widgets(lane_idx)
            if self.auto_recheck.get():
                self.recheck_all_lanes(reset_scheduler=False, start_lane=self.scheduler.current)
        else:
            next_idx = min(removed_idx, len(slot.playlist) - 1)
            self._refresh_lane_widgets(lane_idx)
            self.switch_lane_video(lane_idx, next_idx, trigger_recheck=self.auto_recheck.get())

    def _refresh_lane_widgets(self, lane_idx: int) -> None:
        slot = self.slots[lane_idx]
        total = len(slot.playlist)
        current_num = slot.active_video_idx + 1 if 0 <= slot.active_video_idx < total else 0
        self.count_badges[lane_idx].config(text=f"{current_num}/{total}")

        display_names = [p.name for p in slot.playlist]
        combo = self.video_combos[lane_idx]
        combo["values"] = display_names
        if 0 <= slot.active_video_idx < len(display_names):
            combo.current(slot.active_video_idx)
        else:
            combo.set("No video selected")

    def _on_combo_select(self, lane_idx: int) -> None:
        idx = self.video_combos[lane_idx].current()
        if idx >= 0 and idx != self.slots[lane_idx].active_video_idx:
            self.switch_lane_video(lane_idx, idx, trigger_recheck=self.auto_recheck.get())

    def _cycle_video(self, lane_idx: int, step: int) -> None:
        slot = self.slots[lane_idx]
        if not slot.playlist:
            return
        next_idx = (slot.active_video_idx + step) % len(slot.playlist)
        self.switch_lane_video(lane_idx, next_idx, trigger_recheck=self.auto_recheck.get())

    def switch_lane_video(self, lane_idx: int, video_idx: int, trigger_recheck: bool = True) -> None:
        slot = self.slots[lane_idx]
        if not (0 <= video_idx < len(slot.playlist)):
            return
        video_path = slot.playlist[video_idx]
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            messagebox.showerror("Video Error", f"Could not open video file:\n{video_path}")
            return

        if slot.road is not None:
            slot.road.cap.release()

        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(fps) or fps <= 0.1:
            fps = 25.0

        slot.active_video_idx = video_idx
        slot.road = RoadState(name=f"Road {lane_idx + 1}", cap=cap, fps=fps)
        slot.detector = EmergencyBeaconDetector()
        slot.roi_tracker = BeaconRoiTracker()
        slot.last_result = None
        slot.beacon_rois = []
        slot.frame_index = 0
        slot.last_render_key = ()
        slot.next_frame_due = time.monotonic()

        self._refresh_lane_widgets(lane_idx)
        self._step_lane_frame(slot, time.monotonic(), sync_infer=True)

        if trigger_recheck:
            # Recheck starting from the lane currently in motion without resetting sequence
            self.recheck_all_lanes(reset_scheduler=False, start_lane=self.scheduler.current)

    def _run_inference_on_frame(self, slot: LaneSlot, frame: np.ndarray, video_ts: float) -> None:
        with self._infer_lock:
            result = self.model.predict(
                frame, verbose=False, conf=self.args.conf, classes=sorted(VEHICLE_COCO_IDS)
            )[0]
            lightbars, emergency_vehicles = [], []
            if self.emergency_model is not None:
                em = self.emergency_model.predict(frame, verbose=False, conf=EMERGENCY_CONF)[0]
                lightbars = boxes_from_result(
                    em, {c for c, k in self.emergency_kinds.items() if k == "lightbar"}
                )
                emergency_vehicles = boxes_from_result(
                    em, {c for c, k in self.emergency_kinds.items() if k == "vehicle"}
                )

        road = slot.road
        if road is None:
            return
        slot.last_result = result
        road.count = len(result.boxes) if result.boxes is not None else 0
        road.demand = float(road.count)
        slot.beacon_rois = slot.roi_tracker.update(
            video_ts,
            boxes_from_result(result, VEHICLE_COCO_IDS),
            lightbars,
            emergency_vehicles,
        )
        slot.last_render_key = ()

    def _async_infer_worker(self, slot: LaneSlot, frame_copy: np.ndarray, video_ts: float) -> None:
        try:
            self._run_inference_on_frame(slot, frame_copy, video_ts)
        finally:
            slot.infer_pending = False

    def _step_lane_frame(self, slot: LaneSlot, now: float, sync_infer: bool = False) -> None:
        road = slot.road
        if road is None or road.ended:
            return
        ok, frame = road.cap.read()
        if not ok and self.loop_videos.get():
            road.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            slot.detector.reset()
            slot.roi_tracker = BeaconRoiTracker()
            slot.frame_index = 0
            ok, frame = road.cap.read()

        if not ok:
            road.ended = True
            road.count = 0
            road.demand = 0.0
            road.emergency = EmergencyReport(False, 0.0, 0.0, False, 0.0, 0.0, "video_finished")
            slot.last_render_key = ()
            return

        road.frame = frame
        slot.frame_index += 1
        slot.next_frame_due = now + (1.0 / road.fps)
        video_ts = slot.frame_index / road.fps

        need_infer = sync_infer or (slot.frame_index % max(1, self.args.infer_every) == 0) or slot.last_result is None
        if need_infer:
            if sync_infer:
                self._run_inference_on_frame(slot, frame, video_ts)
            elif not slot.infer_pending:
                slot.infer_pending = True
                threading.Thread(
                    target=self._async_infer_worker,
                    args=(slot, frame.copy(), video_ts),
                    daemon=True,
                ).start()

        road.emergency = slot.detector.update(frame, video_ts, rois=slot.beacon_rois)

    def recheck_all_lanes(
        self,
        reset_scheduler: bool = False,
        start_lane: Optional[int] = None,
    ) -> None:
        """
        Re-evaluate lanes starting from `start_lane` (defaults to the lane currently
        in motion, `self.scheduler.current`) and continue in sequence without disrupting
        the active lane or fairness round unless `reset_scheduler=True` is explicitly requested.
        """
        now = time.monotonic()
        anchor_lane = self.scheduler.current if start_lane is None else start_lane

        for slot in self._ordered_slots_from(anchor_lane):
            road = slot.road
            if road is not None and not road.ended:
                if road.frame is None:
                    self._step_lane_frame(slot, now, sync_infer=True)
                else:
                    video_ts = max(1, slot.frame_index) / road.fps
                    self._run_inference_on_frame(slot, road.frame, video_ts)
                    road.emergency = slot.detector.update(road.frame, video_ts, rois=slot.beacon_rois)

        if reset_scheduler:
            self.scheduler = FairDemandScheduler(
                min_green=self.args.min_green,
                max_green=self.args.max_green,
                yellow=self.args.yellow,
                preempt_floor=self.args.preempt_floor,
                preempt_green=self.args.preempt_green,
            )
            if anchor_lane is not None and 0 <= anchor_lane < len(self.slots):
                self.scheduler.round_robin_cursor = anchor_lane

        demands, emergency_flags, active_flags = self._collect_lane_metrics()
        self.scheduler.update(demands, now, emergency_flags, active_flags)

    def _collect_lane_metrics(self) -> tuple[list[float], list[bool], list[bool]]:
        """
        Collect lane demands, emergency flags, and active flags.

        When Equal Timing Fallback is enabled, preserve the exact lane-switching
        sequence by adding a tiny deterministic sequence tie-breaker aligned with
        `round_robin_cursor` (while keeping every lane's green duration equal to
        `--fallback-green` = 30s) so the lane order never jumps unpredictably.
        """
        demands: list[float] = []
        emergency_flags: list[bool] = []
        active_flags: list[bool] = []
        use_equal = self.equal_fallback.get()
        n = len(self.slots)
        cursor = self.scheduler.round_robin_cursor % n

        for i, slot in enumerate(self.slots):
            if slot.road is None or slot.road.ended:
                demands.append(0.0)
                emergency_flags.append(False)
                active_flags.append(False)
            else:
                if use_equal:
                    base_eq_demand = max(
                        0.0,
                        (float(self.args.fallback_green) - float(self.scheduler.min_green))
                        / max(1e-6, float(self.scheduler.demand_quantum)),
                    )
                    # Tiny order-preserving offset (<= 0.0004) keeps the exact round-robin
                    # sequence starting from the current lane without altering the 30s duration.
                    seq_rank = (n - ((i - cursor) % n)) * 1e-4
                    demands.append(base_eq_demand + seq_rank)
                else:
                    demands.append(slot.road.demand)
                emergency_flags.append(bool(slot.road.emergency and slot.road.emergency.detected))
                active_flags.append(True)
        return demands, emergency_flags, active_flags

    def _prioritize_lane(self, lane_idx: int) -> None:
        self.scheduler.request_manual(lane_idx)

    def _toggle_pause(self) -> None:
        now = time.monotonic()
        if not self.paused:
            self.paused = True
            self._pause_started_at = now
            self.pause_btn.config(text="Resume")
        else:
            if self._pause_started_at is not None:
                paused_delta = max(0.0, now - self._pause_started_at)
                self.scheduler.phase_started += paused_delta
                for slot in self.slots:
                    if slot.next_frame_due > 0.0:
                        slot.next_frame_due += paused_delta
            self._pause_started_at = None
            self.paused = False
            self.pause_btn.config(text="Pause")

    def _tick(self) -> None:
        now = time.monotonic()
        if not self.paused:
            # Step frames in sequence starting from the lane currently in motion
            for slot in self._ordered_slots_from(self.scheduler.current):
                if slot.road is not None and not slot.road.ended and now >= slot.next_frame_due:
                    self._step_lane_frame(slot, now, sync_infer=False)

            demands, emergency_flags, active_flags = self._collect_lane_metrics()
            self.scheduler.update(demands, now, emergency_flags, active_flags)
            effective_now = now
        else:
            effective_now = self._pause_started_at if self._pause_started_at is not None else now

        self._render_ui(effective_now)
        self.root.after(25, self._tick)

    def _render_ui(self, now: float) -> None:
        phase = self.scheduler.phase
        current_name = (
            f"Road {self.scheduler.current + 1}" if self.scheduler.current is not None else "None"
        )
        pause_suffix = " (PAUSED)" if self.paused else ""
        self.phase_var.set(
            f"PHASE: {phase}  •  ACTIVE: {current_name}  •  Remaining: {self.scheduler.remaining(now):.1f}s{pause_suffix}"
        )
        served = ", ".join(str(x + 1) for x in sorted(self.scheduler.served_in_round)) or "-"
        if self.equal_fallback.get():
            mode_txt = f"Equal Fallback ({self.args.fallback_green:.0f}s fixed • Sequence Locked)"
        elif self.scheduler.manual_next is not None:
            mode_txt = f"Next Queued: Road {self.scheduler.manual_next + 1}"
        else:
            mode_txt = "Adaptive Demand-Fair"
        self.round_var.set(
            f"Served This Round: [{served}]  •  Green Window: {self.args.min_green:.0f}–{self.args.max_green:.0f}s  •  {mode_txt}"
        )

        for i, slot in enumerate(self.slots):
            signal = self.scheduler.phase if self.scheduler.current == i else "RED"

            badge = self.signal_badges[i]
            card = self.cards[i]
            if signal in ("GREEN", "PREEMPT"):
                badge.config(text=signal, bg="#238636")
                card.config(highlightbackground=self.BORDER_GREEN)
            elif signal == "YELLOW":
                badge.config(text="YELLOW", bg="#9e6a03")
                card.config(highlightbackground=self.BORDER_YELLOW)
            else:
                badge.config(text="RED", bg="#da3633")
                card.config(highlightbackground=self.BORDER_IDLE)

            vid_lbl = self.video_labels[i]
            if slot.road is None:
                self.lane_stats_labels[i].config(text="No video loaded", fg=self.TEXT_MUTED)
                if slot.photo_image is not None:
                    vid_lbl.config(
                        image="",
                        text=f"Road {i + 1}\nClick '+ Add' below to load traffic video",
                    )
                    slot.photo_image = None
                    slot.last_render_key = ()
                continue

            em_active = bool(slot.road.emergency is not None and slot.road.emergency.detected)
            if em_active:
                self.lane_stats_labels[i].config(
                    text=f"Vehicles: {slot.road.count}  •  SIREN DETECTED ({slot.road.emergency.frequency_hz:.1f}Hz)",
                    fg="#ffa657",
                )
            else:
                self.lane_stats_labels[i].config(
                    text=f"Vehicles: {slot.road.count}  •  Demand: {slot.road.demand:.1f}",
                    fg=self.TEXT_MUTED,
                )

            if slot.road.frame is not None:
                w = max(180, vid_lbl.winfo_width())
                h = max(110, vid_lbl.winfo_height())
                render_key = (slot.frame_index, signal, w, h, slot.road.count, em_active)
                if render_key != slot.last_render_key:
                    annotated = annotate_frame(slot.road.frame, slot.last_result, slot.road, signal)
                    photo = bgr_to_photoimage(annotated, w, h)
                    slot.photo_image = photo
                    slot.last_render_key = render_key
                    vid_lbl.config(image=photo, text="")

    def _on_close(self) -> None:
        for slot in self.slots:
            if slot.road is not None:
                slot.road.cap.release()
        self.root.destroy()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Clean UI for 4-road Adaptive Traffic Controller")
    parser.add_argument(
        "--videos", nargs="*", default=None,
        help="Optional initial video paths (up to 4) for Road 1..4"
    )
    parser.add_argument("--model", default="yolov8n.pt", help="Ultralytics vehicle model weights")
    parser.add_argument("--min-green", type=float, default=15.0)
    parser.add_argument("--fallback-green", type=float, default=30.0,
                        help="Fixed green duration per lane when Equal Timing Fallback is enabled (default 30s)")
    parser.add_argument("--max-green", type=float, default=45.0)
    parser.add_argument("--yellow", type=float, default=3.0)
    parser.add_argument("--preempt-floor", type=float, default=5.0)
    parser.add_argument("--preempt-green", type=float, default=50.0)
    parser.add_argument("--display-width", type=int, default=1340)
    parser.add_argument("--display-height", type=int, default=820)
    parser.add_argument("--infer-every", type=int, default=3)
    parser.add_argument("--conf", type=float, default=0.30)
    parser.add_argument("--emergency-model", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = tk.Tk()
    try:
        TrafficControllerUI(root, args)
    except Exception as exc:
        messagebox.showerror("Startup Error", str(exc))
        root.destroy()
        sys.exit(1)
    root.mainloop()


if __name__ == "__main__":
    main()