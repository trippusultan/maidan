"""
Command-line entry point for the Football Analysis System.

Usage:
    python -m fas.cli --video path/to/match.mp4 --out output/
    python -m fas.cli --video match.mp4 --model yolov5s --device cpu

Runs the full pipeline and writes: annotated_output.mp4, charts, heatmap,
trajectories.png, and a metrics JSON summary.
"""
from __future__ import annotations

import argparse
import json
import os

from .config import AnalysisConfig
from .pipeline import FootballAnalysisPipeline


def main(argv=None):
    ap = argparse.ArgumentParser(description="Advanced Football Analysis System (FAS)")
    ap.add_argument("--video", required=True, help="path to match video")
    ap.add_argument("--out", default="output", help="output directory")
    ap.add_argument("--model", default="yolov5s.pt", help="YOLOv5 model name or .pt path")
    ap.add_argument("--ball-model", default=None, help="optional separate ball model")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--src", default=None, nargs=8, type=float,
                    help="8 numbers: 4 src points (x y x y x y x y) in image px")
    ap.add_argument("--dst", default=None, nargs=8, type=float,
                    help="8 numbers: 4 dst points (x y x y x y x y) in meters")
    ap.add_argument("--no-video", action="store_true")
    args = ap.parse_args(argv)

    cfg = AnalysisConfig(
        model_name=args.model, ball_model_name=args.ball_model,
        device=args.device, conf=args.conf, fps=args.fps, out_dir=args.out,
        save_video=not args.no_video)
    if args.src and args.dst:
        cfg.src_points = [args.src[0:2], args.src[2:4], args.src[4:6], args.src[6:8]]
        cfg.dst_points = [args.dst[0:2], args.dst[2:4], args.dst[4:6], args.dst[6:8]]

    print(f"FAS: analyzing {args.video} with model {args.model} on {args.device}")
    pipe = FootballAnalysisPipeline(cfg)
    summary = pipe.process_video(args.video)

    # strip unserialisable / large fields
    clean = {k: v for k, v in summary.items() if k != "output_video"}
    with open(os.path.join(args.out, "metrics_summary.json"), "w") as f:
        json.dump(clean, f, indent=2, default=str)
    print("FAS: done. Outputs in", os.path.abspath(args.out))
    print("  frames:", summary.get("frames"))
    print("  team distance (m):", summary.get("team_distance"))
    print("  team possession (%):", summary.get("team_possession"))
    print("  top speeds (km/h):", summary.get("top_speed"))


if __name__ == "__main__":
    main()
