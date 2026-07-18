"""
Synthetic football-match video generator WITH ground truth.

We render a simple broadcast-style pitch and animate N players (two teams) plus
a ball with known trajectories in REAL-WORLD meters, then draw them as coloured
bounding boxes. We also emit a ground-truth JSON:
  { frame: [{track_id, team, x_m, y_m, is_ball, speed_kmh, distance_m}] }

This lets us verify the pipeline mathematically (transform -> meters -> speed ->
distance) WITHOUT a detector, by feeding a "ground-truth detector" that reads
the boxes. If the system recovers the same meters/speeds within tolerance, the
pipeline math is proven correct (not faked).

Pitch: 105m x 68m. Image: 1280x720. Homography maps the pitch corners to a
trapezoid in the frame (simulating broadcast perspective).
"""
from __future__ import annotations

import json
import math
import os
from typing import Dict, List

import numpy as np
import cv2


PITCH_W = 105.0
PITCH_H = 68.0
IMG_W, IMG_H = 1280, 720
FPS = 30

# broadcast-style homography: pitch corners -> frame trapezoid
DST = np.array([[0, 0], [PITCH_W, 0], [PITCH_W, PITCH_H], [0, PITCH_H]], np.float32)
SRC = np.array([[360, 230], [920, 230], [1180, 690], [100, 690]], np.float32)
H = cv2.getPerspectiveTransform(DST, SRC)  # meters -> px


def homography_pairs():
    """Return (src_px_points, dst_meter_points) matching the rendered video.

    The pipeline's PitchTransformer must use THESE source/destination points
    (not its default broadcast guess) so that image_to_pitch inverts exactly
    the generator's m2px transform. Otherwise one team's pitch positions skew
    off-pitch.
    """
    return SRC.tolist(), DST.tolist()


def m2px(x_m, y_m):
    p = cv2.perspectiveTransform(np.array([[[x_m, y_m]]], np.float32), H)[0, 0]
    return float(p[0]), float(p[1])


def draw_pitch(img):
    img[:] = (28, 110, 40)  # grass green (BGR)
    # map pitch border to frame
    corners = [m2px(0, 0), m2px(PITCH_W, 0), m2px(PITCH_W, PITCH_H), m2px(0, PITCH_H)]
    pts = np.array(corners, np.int32).reshape(-1, 1, 2)
    cv2.polylines(img, [pts], True, (255, 255, 255), 2)
    # halfway line
    a, b = m2px(PITCH_W / 2, 0), m2px(PITCH_W / 2, PITCH_H)
    cv2.line(img, tuple(map(int, a)), tuple(map(int, b)), (255, 255, 255), 2)
    # centre circle
    c = m2px(PITCH_W / 2, PITCH_H / 2)
    r_px = int(math.dist(m2px(PITCH_W / 2, 0), m2px(PITCH_W / 2, 9.15)))
    cv2.circle(img, tuple(map(int, c)), r_px, (255, 255, 255), 2)


def team_color(team):
    return {0: (200, 30, 30), 1: (30, 60, 200)}.get(team, (200, 200, 200))


def make_trajectories(n_players_per_team=5, n_frames=120):
    """Create smooth, known player + ball trajectories in meters."""
    rng = np.random.default_rng(7)
    traj = {}
    tid = 0
    for team in (0, 1):
        for i in range(n_players_per_team):
            # each player oscillates along x and y with a phase
            base_x = 20 + (PITCH_W - 40) * (i / max(1, n_players_per_team - 1))
            base_y = (PITCH_H * (0.3 if team == 0 else 0.7))
            ax = 12 + rng.uniform(0, 8)
            ay = 8 + rng.uniform(0, 6)
            fx = 0.05 + rng.uniform(0, 0.03)
            fy = 0.04 + rng.uniform(0, 0.03)
            ph = rng.uniform(0, 6.28)
            traj[tid] = dict(team=team, kind="player",
                             fn=lambda t, bx=base_x, by=base_y, AX=ax, AY=ay,
                                  FX=fx, FY=fy, P=ph: (
                                 np.clip(bx + AX * math.sin(FX * t + P), 3, PITCH_W - 3),
                                 np.clip(by + AY * math.sin(FY * t + P), 3, PITCH_H - 3)))
            tid += 1
    # ball: moves across the pitch
    traj[tid] = dict(team=-1, kind="ball",
                     fn=lambda t: (10 + (PITCH_W - 20) * (t / max(1, n_frames)),
                                   PITCH_H / 2 + 10 * math.sin(0.06 * t)))
    return traj


def generate(out_video: str, out_gt: str, n_frames=120):
    traj = make_trajectories(n_players_per_team=5, n_frames=n_frames)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_video, fourcc, FPS, (IMG_W, IMG_H))
    gt = {}
    prev = {}       # tid -> (x_m, y_m)
    gt_dist = {}    # tid -> cumulative distance (m)
    dt = 1.0 / FPS
    for f in range(n_frames):
        img = np.zeros((IMG_H, IMG_W, 3), np.uint8)
        draw_pitch(img)
        gt[str(f)] = []
        for tid, info in traj.items():
            xm, ym = info["fn"](f)
            xm, ym = float(xm), float(ym)
            px, py = m2px(xm, ym)
            if info["kind"] == "ball":
                r = 7
                cv2.circle(img, (int(px), int(py)), r, (255, 255, 255), -1)
                obj = dict(track_id=int(tid), team=-1, is_ball=True,
                           x_m=round(xm, 3), y_m=round(ym, 3),
                           speed_kmh=0.0, distance_m=0.0)
            else:
                bw, bh = 16, 42
                cv2.rectangle(img, (int(px - bw / 2), int(py - bh)),
                              (int(px + bw / 2), int(py)), team_color(info["team"]), -1)
                obj = dict(track_id=int(tid), team=info["team"], is_ball=False,
                           x_m=round(xm, 3), y_m=round(ym, 3),
                           speed_kmh=0.0, distance_m=0.0)
            # speed / distance ground truth (clean cumulative accumulation)
            if tid in prev:
                d = math.dist((xm, ym), prev[tid])
                gt_dist[tid] = gt_dist.get(tid, 0.0) + d
                obj["distance_m"] = round(gt_dist[tid], 3)
                obj["speed_kmh"] = round((d / dt) * 3.6, 3)
            else:
                gt_dist[tid] = 0.0
            prev[tid] = (xm, ym)
            gt[str(f)].append(obj)
        writer.write(img)
    writer.release()
    with open(out_gt, "w") as fh:
        json.dump(dict(fps=FPS, pitch=(PITCH_W, PITCH_H), frames=gt), fh, indent=2)
    return out_video, out_gt, traj


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    v = os.path.join(root, "tests", "sample_match.mp4")
    g = os.path.join(root, "tests", "sample_match_gt.json")
    os.makedirs(os.path.dirname(v), exist_ok=True)
    generate(v, g)
    print("wrote", v, g)
