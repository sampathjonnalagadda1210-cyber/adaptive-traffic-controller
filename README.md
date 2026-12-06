# Adaptive Smart Traffic Light Controller (4-video backend)

A local Python prototype using OpenCV + YOLOv8n. It displays four traffic videos in a 2x2 grid, detects/counts vehicles per road, and schedules green phases using weighted demand with a fairness rule.

## Important safety note
This is a **simulation/prototype** for prerecorded videos. It is not certified for controlling real traffic signals. Real deployments require validated detection, fail-safe hardware, pedestrian/emergency handling, clearance intervals, and approval by traffic authorities.

## Setup

Python 3.10+ recommended.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
```

YOLOv8n weights (`yolov8n.pt`) are downloaded by Ultralytics on first run if not present.

## Run

Put four videos anywhere and run:

```bash
python main.py --videos road1.mp4 road2.mp4 road3.mp4 road4.mp4
```

Optional settings:

```bash
python main.py --videos a.mp4 b.mp4 c.mp4 d.mp4 --min-green 15 --max-green 45 --yellow 3 --model yolov8n.pt --display-width 1280
```

Press `q` or Esc to quit. Video files can have different FPS; each stream is advanced independently using its own FPS and wall-clock pacing. Scheduling uses elapsed wall time, not frame counts.

## Controller behavior

- Detects COCO vehicle classes: car, motorcycle, bus, and truck.
- Uses per-road vehicle count as the primary demand signal, plus a small queue persistence term.
- Every green phase lasts at least `--min-green` seconds (default 15).
- A road cannot receive another green until every other road has had a turn. The scheduler chooses the highest-demand eligible road, with round-robin tie-breaking.
- After green, a yellow/clearance interval is shown before the next green.
- If all roads have zero detections, the scheduler still rotates fairly.
- Press `1`-`4` to manually select a road for the next phase only (it does not bypass the fairness lock); press `a` for automatic selection.
- Prerecorded videos play once. At end-of-file, that approach is removed from scheduling and the simulation stops after all four clips finish.
- Emergency beacon detection looks for red **and** blue lamps that each really flash, close together, at 0.7-8 Hz, either alternating (anti-phase strobes) or as in-phase bursts. Steady blue signs, dense brake lights and red-only flashing are rejected. Detection is scoped to candidate regions: `lightbar` boxes, the top ~20% roof strip of `emergency_vehicle` boxes, and, when the emergency model finds nothing, the roof strips of the YOLOv8n vehicle boxes. A confirmed beacon can shorten another road's green after the 5 second floor and a 3 second yellow clearance. Because the detector looks at a ~4 s window, detection of a new beacon takes a few seconds to confirm.
- The emergency road receives one 50 second green (configurable with `--preempt-green`), above the normal 45 second maximum. The same continuous beacon does not enqueue repeated overrides; after clearance, regular demand scheduling resumes.

Optional emergency model (default `emergency_lightbar.pt` next to `main.py` or in the working directory, if present; `--emergency-model none` disables it):

```bash
python main.py --videos road1.mp4 road2.mp4 road3.mp4 road4.mp4 --emergency-model emergency_lightbar.pt
```

Run with a different emergency duration or clearance floor:

```bash
python main.py --videos road1.mp4 road2.mp4 road3.mp4 road4.mp4 --preempt-green 50 --preempt-floor 5
```

## Emergency detection checks

Run the focused detector and scheduler checks with:

```bash
python -m unittest test_emergency_preemption.py test_emergency_roi.py
```

## Notes / limitations

- This uses detection counts in the current frame, not multi-object tracking, so a vehicle may be counted in successive frames. This is a **live vehicle estimate**, not a unique trip count.
- Camera angle, occlusion, night scenes, and resolution affect detection quality. The beacon prototype scans each approach frame for the HSV pattern and can be fooled by unrelated red/blue flashing in that frame; validate on local clips and add vehicle/lightbar regions of interest before any real-world use. Real deployments also need tracking, per-lane queue estimation, pedestrian phases, emergency preemption validation, and hardware interlocks.
- The scheduler's fairness guarantee is strict: after a road gets green, that road is excluded from eligibility until the other three roads have each received a green. A waiting road with no demand is still given a turn.
