"""
Pipeline orchestrator.

Runs the full FAS pipeline on a video (file or camera) frame-by-frame:

  capture -> optical-flow camera compensation -> YOLOv5 detection
  -> KMeans team classification -> SORT tracking
  -> perspective transform (px -> meters) -> speed/distance/possession metrics
  -> visualization (overlay + optional output video)

It is model-agnostic: any Ultralytics YOLO checkpoint works, and the homography
can be supplied or auto-estimated. The result is a MetricsEngine plus rendered
charts/heatmaps for the web UI.
"""
from __future__ import annotations

import os
from typing import Dict, List, Optional

import numpy as np
import cv2

from .config import AnalysisConfig, PERSON_CLASS, BALL_CLASS
from .config import Roster
from .detection import YOLODetector, Detection
from .detection import read_jersey_number
from .tracker import Tracker
from .team_classification import TeamClassifier, jersey_crop
from .camera_motion import CameraMotionEstimator
from .perspective import PitchTransformer
from .metrics import MetricsEngine
from .visualization import (
    draw_detections, build_heatmap, draw_trajectories_on_pitch, make_charts,
    draw_events,
)


class FootballAnalysisPipeline:
    def __init__(self, config: AnalysisConfig, detector=None):
        config.resolve_paths()
        self.cfg = config
        # detector may be injected (e.g. a ground-truth detector for testing)
        self.detector = detector or YOLODetector(
            model_name=config.model_name,
            ball_model_name=config.ball_model_name,
            conf=config.conf, iou=config.iou, device=config.device)
        self.team_clf = TeamClassifier(n_clusters=config.kmeans_clusters,
                                        team_anchors=config.team_anchors)
        self.camera = CameraMotionEstimator()
        self.tracker = Tracker()
        self.transformer = PitchTransformer(
            src_pts=config.src_points, dst_pts=config.dst_points,
            pitch_dims=config.measure_pitch_dims)
        self.metrics = MetricsEngine(fps=config.fps)
        # roster for real names (None -> team-coloured "#number" labels)
        self.roster = config.roster if getattr(config, "roster", None) else Roster()

        # trajectories in pitch meters keyed by track id
        self.trajectories: Dict[int, List[List[float]]] = {}
        self.ball_traj: List[Optional[List[float]]] = []
        self._jerseys: Dict[int, int] = {}
        self.frame_count = 0

    # ---- main loop ---------------------------------------------------------
    def process_video(self, video_path: str) -> dict:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise IOError(f"Cannot open video: {video_path}")
        fps = cap.get(cv2.CAP_PROP_FPS) or self.cfg.fps
        self.metrics.fps = fps
        self.metrics.dt = 1.0 / fps
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        writer = None
        if self.cfg.save_video:
            out_path = os.path.join(self.cfg.out_dir, "annotated_output.mp4")
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(out_path, fourcc, fps, (w, h))

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            annotated = self.step(frame)
            if writer is not None:
                writer.write(annotated)
            self.frame_count += 1
            if n and self.frame_count % 30 == 0:
                print(f"  processed frame {self.frame_count}/{n}", flush=True)

        cap.release()
        if writer is not None:
            writer.release()

        # build analytics artifacts
        team_of = {tid: self.metrics.players[tid].team
                   for tid in self.trajectories if tid in self.metrics.players}
        charts = make_charts(self.metrics)
        heatmap = build_heatmap(self.trajectories, team_of=team_of) if self.cfg.draw_heatmap else None
        pitch = draw_trajectories_on_pitch(self.trajectories, team_of=team_of)

        # persist outputs
        self._save(charts, heatmap, pitch)

        summary = self.metrics.summary()
        summary["frames"] = self.frame_count
        summary["output_video"] = os.path.join(self.cfg.out_dir, "annotated_output.mp4") if self.cfg.save_video else None
        summary["charts"] = list(charts.keys())
        return summary

    # ---- single frame ------------------------------------------------------
    def step(self, frame: np.ndarray) -> np.ndarray:
        # 1) camera motion compensation (warp current frame to prev viewpoint)
        W = self.camera.estimate(frame)
        comp = self.camera.apply(frame, W)

        # 2) detection on the compensated frame
        dets = self.detector.detect_frame(comp)

        # 3) tracking (associate detections across frames, assigns track ids)
        def is_ball(d):
            return d.class_id == BALL_CLASS
        tracked = self.tracker.update(dets, is_ball=is_ball)

        # 4) team classification per player (uses original-frame colours) and
        #    register votes keyed by the now-assigned track id
        tracked_by_id = {t["id"]: t for t in tracked}
        for d in dets:
            if d.track_id is None or tracked_by_id.get(d.track_id) is None:
                continue
            if d.class_id == PERSON_CLASS:
                crop = jersey_crop(frame, d.bbox)
                cluster = self.team_clf.classify_crop(crop)
                self.team_clf.register(d.track_id, cluster)

        # 5) perspective-transform, feed metrics, annotate
        for d in dets:
            if d.track_id is None or tracked_by_id.get(d.track_id) is None:
                continue
            x1, y1, x2, y2 = d.bbox
            # Use the player's FEET (bottom-center) for the pitch position:
            # the box is drawn with feet at the ground point and head above.
            if d.class_id == BALL_CLASS:
                cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            else:
                cx, cy = (x1 + x2) / 2.0, y2
            pm = self.transformer.image_to_pitch([[cx, cy]])[0]
            if d.class_id == BALL_CLASS:
                self.ball_traj.append(pm.tolist())
                self.metrics.update_player(d.track_id, 3, pm, self.frame_count)  # ball track (team 3)
            else:
                # Prefer a team already supplied by the detector (e.g. a
                # ground-truth / annotated source); otherwise use KMeans.
                if d.team is not None and d.team in (0, 1, 2, 3):
                    team = d.team
                else:
                    team = self.team_clf.team_of(d.track_id)
                d.team = team
                self.metrics.update_player(d.track_id, team, pm, self.frame_count)
                self.trajectories.setdefault(d.track_id, []).append(pm.tolist())

        # 6) possession: ball vs nearest player
        if self.ball_traj:
            ball_pm = self.ball_traj[-1]
            player_positions = {tid: traj[-1] for tid, traj in self.trajectories.items() if traj}
            self.metrics.update_possession(ball_pm, player_positions)

            # 7) events: goal (geometric) + foul (heuristic)
            self.metrics.update_goal(ball_pm, self.frame_count)
            pos_team = {tid: (traj[-1], self.metrics.players[tid].team)
                        for tid, traj in self.trajectories.items() if traj and tid in self.metrics.players}
            self.metrics.update_fouls(pos_team, self.frame_count)

        # jersey numbers (only on confident person tracks, sampled lightly)
        if self.frame_count % 5 == 0:
            for d in dets:
                if d.class_id == PERSON_CLASS and d.track_id is not None:
                    crop = jersey_crop(frame, d.bbox)
                    jn = read_jersey_number(crop)
                    if jn is not None:
                        self._jerseys[d.track_id] = jn
                        d.jersey = jn
            # re-tag dets with remembered jerseys for other frames
            for d in dets:
                if d.class_id == PERSON_CLASS and d.track_id in self._jerseys and getattr(d, "jersey", None) is None:
                    d.jersey = self._jerseys[d.track_id]

        annotated = draw_detections(frame, dets, roster=self.roster)
        annotated = draw_events(annotated, self.metrics, self.frame_count)
        return annotated

    # ---- persistence -------------------------------------------------------
    def _save(self, charts, heatmap, pitch):
        for name, img in charts.items():
            path = os.path.join(self.cfg.out_dir, f"chart_{name}.png")
            cv2.imwrite(path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        if heatmap is not None:
            cv2.imwrite(os.path.join(self.cfg.out_dir, "heatmap.png"), heatmap)
        cv2.imwrite(os.path.join(self.cfg.out_dir, "trajectories.png"), pitch)
