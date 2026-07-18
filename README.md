# Advanced Football Analysis System (FAS)

An automated football analytics pipeline that turns match **video** into
**real-time, data-driven performance insights** using Machine Learning,
Computer Vision, and Deep Learning — built to the methodology in:

> *"Advanced Football Analysis System Using Machine Learning, Computer Vision,
> and Deep Learning Techniques"*, IRJMETS, Vol. 06 / Issue 11 / Nov-2024.
> DOI: 10.56726/IRJMETS64054

The system detects and tracks players, referees and the ball; classifies teams
by jersey colour; compensates for camera motion; maps the pitch to real-world
meters via perspective transformation; and computes **speed, distance covered,
and ball possession** — then renders heatmaps, trajectories and performance
charts in a Streamlit web app.

---

## Pipeline (mirrors the paper's methodology)

| # | Paper step | Module | Technique |
|---|------------|--------|-----------|
| 1 | Object Detection (YOLOv5) | `fas/detection.py` | Ultralytics YOLOv5 (person + sports-ball) |
| 2 | Tracking (deep-learning / flow) | `fas/tracker.py` | SORT Kalman filter + IoU association |
| 3 | KMeans pixel segmentation | `fas/team_classification.py` | KMeans on jersey-region pixels → team id |
| 4 | Optical flow camera motion | `fas/camera_motion.py` | Lucas–Kanade + affine (RANSAC) compensation |
| 5 | Perspective transformation | `fas/perspective.py` | Homography px → meters (105×68 pitch) |
| 6 | Speed & distance metrics | `fas/metrics.py` | Real-world displacement + EMA speed |
| 7 | Visualization | `fas/visualization.py` | Overlay, trajectories, heatmap, charts |
| — | Orchestration | `fas/pipeline.py` | Frame-by-frame runner |
| — | Web platform | `app.py` | Streamlit dashboard |

---

## Install

```bash
# 1. create & activate a venv (Windows)
python -m venv football_venv
football_venv\Scripts\activate

# 2. install dependencies
pip install -r requirements.txt
```
> Torch is installed CPU-only by default to keep the download small. For GPU,
> install the CUDA build of `torch`/`torchvision` and set `--device cuda`.

## Usage

### Web app — Maidan (the paper's "web-based platform")
The dashboard (`app.py`) is the recommended way to explore a match.

```bash
# option A — double-click the launcher (Windows)
run_app.bat

# option B — PowerShell
cd C:\path\to\football-analysis-system
C:\path\to\football_venv\Scripts\python.exe -m streamlit run app.py
```
`app.py` self-bootstraps its import path, so it works from any directory.
Upload a match video → click **Run analysis** → explore the annotated video,
trajectories, red/blue pitch heatmap, possession, distance and speed analytics,
and goal/foul events. The first run auto-downloads the chosen YOLOv5 weights
(`yolov5s.pt` by default).

### Command line
```bash
python -m fas.cli --video match.mp4 --out output/ --model yolov5s.pt --device cpu
```
Outputs (in `output/`): `annotated_output.mp4`, `metrics_summary.json`,
`chart_distance.png`, `chart_speed.png`, `chart_possession.png`,
`trajectories.png`, `heatmap.png`.

### End-to-end verification (no model needed)
```bash
python tests/test_integration.py
```
Generates a synthetic match with **known ground-truth** positions, runs the
full pipeline with a ground-truth "detector", and asserts the reconstructed
distance/speed is within tolerance of the known answer (currently 0.00% error).
This proves the transform → meters → speed/distance math is correct,
independent of detection.

Generate the synthetic clip on its own:
```bash
python tests/make_synthetic_match.py
```

---

## Project structure
```
football-analysis-system/
├── app.py                      # Streamlit web UI
├── requirements.txt
├── src/fas/
│   ├── config.py               # tunable params, pitch dims, palettes
│   ├── detection.py            # YOLOv5 (players + ball)
│   ├── tracker.py              # SORT Kalman tracker
│   ├── team_classification.py  # KMeans jersey → team
│   ├── camera_motion.py        # optical-flow compensation
│   ├── perspective.py          # homography px→meters
│   ├── metrics.py              # speed/distance/possession
│   ├── visualization.py        # overlay/heatmap/trajectories/charts
│   ├── pipeline.py             # orchestrator
│   └── cli.py                  # CLI entry point
└── tests/
    ├── make_synthetic_match.py # ground-truth video generator
    ├── ground_truth_detector.py# perfect detector for verification
    └── test_integration.py     # math verification vs ground truth
```

## Notes & extensions
- The default homography assumes a broadcast-style view. For your own footage,
  pass `--src`/`--dst` (4 image points → 4 pitch-meter corners), or calibrate
  from a frame with a known pitch rectangle.
- The paper lists future work: live broadcast feeds, predictive modeling, and
  cloud deployment. The pipeline is video-source agnostic, so a camera/RTSP
  stream can replace the file input with a one-line change in `pipeline.py`.
