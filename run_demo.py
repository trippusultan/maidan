"""
Run a full populated demo of the Football Analysis System.

Uses the synthetic match video (with a ground-truth detector, so players,
teams, possession and per-player metrics are all populated) and writes the
annotated video + charts + heatmap + trajectories + metrics summary.

Usage:
  set PYTHONPATH=%CD%\src
  football_venv\Scripts\python.exe run_demo.py
"""
from __future__ import annotations
import json, os, sys
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)

from tests.make_synthetic_match import generate, m2px, homography_pairs
from tests.ground_truth_detector import GroundTruthDetector
from fas.pipeline import FootballAnalysisPipeline
from fas.config import AnalysisConfig

vid = os.path.join(ROOT, "tests", "sample_match.mp4")
gtp = os.path.join(ROOT, "tests", "sample_match_gt.json")
out = os.path.join(ROOT, "demo_output")
os.makedirs(out, exist_ok=True)

src_pts, dst_pts = homography_pairs()  # match the rendered video's transform

print("[1/4] generating synthetic match (with ground-truth) ...")
generate(vid, gtp, n_frames=120)

print("[2/4] building pipeline with ground-truth detector ...")
det = GroundTruthDetector(gtp, m2px)
cfg = AnalysisConfig(out_dir=out, model_name="ground-truth",
                      src_points=src_pts, dst_points=dst_pts,
                      team_anchors=[(200, 30, 30), (30, 60, 200)])  # red, blue
pipe = FootballAnalysisPipeline(cfg, detector=det)

print("[3/4] analyzing 120 frames ...")
summary = pipe.process_video(vid)
print("   summary:", json.dumps(summary, indent=2))

print("[4/4] artifacts written to:", out)
for f in sorted(os.listdir(out)):
    p = os.path.join(out, f)
    print(f"   {f:28s} {os.path.getsize(p):>9,} bytes")
print("\nDEMO OK")
