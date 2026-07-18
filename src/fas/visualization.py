"""
Visualization utilities.

Produces the paper's result images:
  * detection/tracking overlay on video frames (boxes, ids, team colors)
  * per-player movement trajectories
  * per-team/per-player heatmaps (accumulated presence on the pitch)
  * performance charts (distance bar chart, speed chart, possession pie)

All drawing uses OpenCV / matplotlib and returns BGR/ RGB images so the web UI
can display them directly in Streamlit.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import cv2

from .config import TEAM_COLORS, TEAM_NAMES, BALL_COLOR, REAL_FIELD_LENGTH_M, REAL_FIELD_WIDTH_M
from .config import Roster


def draw_detections(frame: np.ndarray, dets: List, transformer=None,
                    roster: Optional[Roster] = None) -> np.ndarray:
    """Draw tracked detections (players + ball) with names and team colors."""
    out = frame.copy()
    if roster is None:
        roster = Roster()
    for d in dets:
        x1, y1, x2, y2 = [int(round(v)) for v in d.bbox]
        if getattr(d, "class_id", 0) == 32:  # ball
            cv2.circle(out, (int((x1 + x2) / 2), int((y1 + y2) / 2)),
                       max(4, int((x2 - x1) / 2)), BALL_COLOR, 2)
            continue
        team = getattr(d, "team", 3) or 3
        color = TEAM_COLORS.get(team, TEAM_COLORS[3])
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        tid = getattr(d, "track_id", None)
        if tid is not None:
            name = roster.label(team, getattr(d, "jersey", None))
            cv2.putText(out, name, (x1, max(12, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return out


def build_heatmap(trajectories: Dict[int, List[List[float]]],
                  dims=(REAL_FIELD_LENGTH_M, REAL_FIELD_WIDTH_M),
                  resolution=(105, 68), team_of: Optional[Dict[int, int]] = None):
    """
    Accumulate player presence into a pitch-meter heatmap, SEPARATED BY TEAM
    in red (team 0) and blue (team 1) so the two sides are visually distinct.

    trajectories: {track_id: [[x_m, y_m], ...]}
    Returns an RGB image (height=W meters scaled, width=L meters scaled).
    """
    Wpix, Hpix = resolution
    red = np.zeros((Hpix, Wpix), dtype=np.float32)
    blue = np.zeros((Hpix, Wpix), dtype=np.float32)
    for tid, pts in trajectories.items():
        team = team_of.get(tid, 0) if team_of else 0
        acc = red if team == 0 else blue
        for (xm, ym) in pts:
            if 0 <= xm < dims[0] and 0 <= ym < dims[1]:
                px = int(xm / dims[0] * (Wpix - 1))
                py = int(ym / dims[1] * (Hpix - 1))
                acc[py, px] += 1.0
    # normalise each channel independently
    if red.max() > 0:
        red = red / red.max()
    if blue.max() > 0:
        blue = blue / blue.max()
    # red channel = team 0, blue channel = team 1 (BGR: [blue, green, red])
    heat = np.zeros((Hpix, Wpix, 3), dtype=np.float32)
    heat[:, :, 2] = red       # BGR red plane
    heat[:, :, 0] = blue      # BGR blue plane
    heat = (np.clip(heat, 0, 1) * 255).astype(np.uint8)
    return heat


def draw_events(frame: np.ndarray, metrics, frame_idx: int) -> np.ndarray:
    """
    Draw goal / foul banners on the annotated frame.
    - A GOAL banner shows for ~2s after a goal event at that frame.
    - A FOUL (heuristic) banner shows for ~2s after a foul event.
    """
    out = frame.copy()
    h = out.shape[0]
    # recent goal?
    for g in metrics.goals:
        if abs(g["frame"] - frame_idx) <= int(2 * getattr(metrics, "fps", 30)):
            side = "LEFT" if g["side"] == "left" else "RIGHT"
            cv2.rectangle(out, (0, 0), (out.shape[1], 70), (0, 200, 0), -1)
            cv2.putText(out, f"GOAL! ({side} side)", (20, 45),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 3, cv2.LINE_AA)
            break
    # recent foul?
    for f in metrics.fouls:
        if abs(f["frame"] - frame_idx) <= int(2 * getattr(metrics, "fps", 30)):
            cv2.rectangle(out, (0, h - 50), (out.shape[1], h), (0, 0, 220), -1)
            cv2.putText(out, f"POTENTIAL FOUL (heuristic): {f['reason']}",
                        (20, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (255, 255, 255), 2, cv2.LINE_AA)
            break
    return out


def draw_trajectories_on_pitch(trajectories: Dict[int, List[List[float]]],
                               dims=(REAL_FIELD_LENGTH_M, REAL_FIELD_WIDTH_M),
                               scale=8, team_of: Optional[Dict[int, int]] = None):
    """Render trajectories onto a blank pitch image."""
    W, H = int(dims[0] * scale), int(dims[1] * scale)
    canvas = np.ones((H, W, 3), dtype=np.uint8) * 28
    # pitch lines
    cv2.rectangle(canvas, (4, 4), (W - 4, H - 4), (220, 220, 220), 2)
    cv2.line(canvas, (W // 2, 4), (W // 2, H - 4), (220, 220, 220), 2)
    # centre circle
    cv2.circle(canvas, (W // 2, H // 2), int(9.15 * scale), (220, 220, 220), 2)

    def to_pix(p):
        xm, ym = p
        return (int(xm / dims[0] * (W - 8)) + 4, int(ym / dims[1] * (H - 8)) + 4)

    for tid, pts in trajectories.items():
        if len(pts) < 2:
            continue
        team = team_of.get(tid, 0) if team_of else 0
        color = TEAM_COLORS.get(team, TEAM_COLORS[0])
        for i in range(1, len(pts)):
            cv2.line(canvas, to_pix(pts[i - 1]), to_pix(pts[i]), color, 2)
    return canvas


def make_charts(metrics) -> Dict[str, np.ndarray]:
    """Return dict of matplotlib figures rendered as RGB images."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    charts = {}

    # Distance bar chart per player
    players = list(metrics.players.values())
    if players:
        players_sorted = sorted(players, key=lambda s: -s.distance_m)[:10]
        ids = [f"P{s.track_id}" for s in players_sorted]
        dist = [s.distance_m for s in players_sorted]
        colors = [np.array(TEAM_COLORS.get(s.team, TEAM_COLORS[3]))[::-1] / 255.0 for s in players_sorted]
        fig, ax = plt.subplots(figsize=(6, 3.2))
        ax.barh(ids[::-1], dist[::-1], color=colors[::-1])
        ax.set_xlabel("Distance covered (m)")
        ax.set_title("Top distance covered")
        fig.tight_layout()
        charts["distance"] = _fig_to_rgb(fig)
        plt.close(fig)

    # Possession pie
    poss = metrics.team_possession_pct()
    if poss:
        labels = [TEAM_NAMES.get(k, str(k)) for k in poss.keys()]
        vals = list(poss.values())
        cols = [np.array(TEAM_COLORS.get(k, TEAM_COLORS[3]))[::-1] / 255.0 for k in poss.keys()]
        fig, ax = plt.subplots(figsize=(4, 4))
        ax.pie(vals, labels=[f"{l}\n{v:.1f}%" for l, v in zip(labels, vals)],
               colors=cols, startangle=90)
        ax.set_title("Ball possession")
        fig.tight_layout()
        charts["possession"] = _fig_to_rgb(fig)
        plt.close(fig)

    # Speed line for top speedsters
    top = metrics.top_speedsters(5)
    if top:
        fig, ax = plt.subplots(figsize=(6, 3.2))
        for tid, team, _ in top:
            st = metrics.players[tid]
            sp = [s for s in st._speeds] or [0]
            ax.plot(sp, label=f"P{tid} ({TEAM_NAMES.get(team,'?')[:1]})",
                    color=np.array(TEAM_COLORS.get(team, TEAM_COLORS[3]))[::-1] / 255.0)
        ax.set_xlabel("frame")
        ax.set_ylabel("speed (km/h)")
        ax.set_title("Top speeds over time")
        ax.legend(fontsize=7)
        fig.tight_layout()
        charts["speed"] = _fig_to_rgb(fig)
        plt.close(fig)

    return charts


def _fig_to_rgb(fig):
    fig.canvas.draw()
    buf = fig.canvas.buffer_rgba()
    img = np.asarray(buf)[:, :, :3]
    return img
