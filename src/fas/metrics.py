"""
Performance metrics: speed, distance covered, ball possession.

Given per-frame track positions in pitch-meter coordinates (from the
perspective transform), we compute:
  * distance covered (m) per player = sum of per-frame displacement
  * instantaneous speed (m/s and km/h) with EMA smoothing
  * ball possession (% of frames the ball is closest to a team) and
    possession by team
  * goal events (ball crossing the goal mouth) -- geometric, reliable
  * foul events (heuristic: opposing players in close contact with a sharp
    deceleration) -- clearly labelled as a heuristic, NOT a verdict

This is the paper's "Speed and Distance Calculation" + ball possession step,
extended with event detection.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np


# Goal geometry: the goal mouth is 7.32 m wide, centred at y = 34 m, at each
# end of the 105 m pitch (x = 0 and x = 105).
GOAL_HALF_WIDTH_M = 3.66
GOAL_LINE_TOL_M = 0.6          # ball must be within this of the goal line
GOAL_DEBOUNCE_SEC = 2.0        # min seconds between counted goals

# Foul heuristic thresholds.
FOUL_CONTACT_M = 1.2           # opposing players closer than this = "contact"
FOUL_DECEL_KMH = 6.0           # a player slowing by this much = potential foul
FOUL_LOOKBACK_FRAMES = 6
FOUL_DEBOUNCE_SEC = 3.0


@dataclass
class PlayerStats:
    track_id: int
    team: int
    positions: List[List[float]] = field(default_factory=list)  # pitch meters
    frames: List[int] = field(default_factory=list)             # frame index per position
    distance_m: float = 0.0
    max_speed_kmh: float = 0.0
    avg_speed_kmh: float = 0.0
    frames_seen: int = 0
    _speeds: List[float] = field(default_factory=list)

    def add_position(self, p, dt: float, frame_idx: int, smooth: float = 0.6,
                     max_plausible_kmh: float = 45.0):
        if self.positions:
            prev = np.array(self.positions[-1])
            cur = np.array(p)
            d = float(np.linalg.norm(cur - prev))
            self.distance_m += d
            if dt > 0:
                speed_kmh = (d / dt) * 3.6
                # Clamp physically implausible per-frame speeds (e.g. from a one-
                # frame track swap). Real football sprints top out ~40 km/h.
                if speed_kmh > max_plausible_kmh:
                    speed_kmh = max_plausible_kmh
                if self._speeds:
                    speed_kmh = smooth * self._speeds[-1] + (1 - smooth) * speed_kmh
                self._speeds.append(speed_kmh)
                self.max_speed_kmh = max(self.max_speed_kmh, speed_kmh)
        self.positions.append(p)
        self.frames.append(frame_idx)
        self.frames_seen += 1
        if self._speeds:
            self.avg_speed_kmh = float(np.mean(self._speeds))


class MetricsEngine:
    def __init__(self, fps: float = 30.0, smooth: float = 0.6):
        self.fps = fps
        self.dt = 1.0 / fps if fps > 0 else 1.0 / 30.0
        self.smooth = smooth
        self.players: Dict[int, PlayerStats] = {}
        # possession bookkeeping
        self.possession_closest: List[int] = []  # team id per frame (or -1 ball lost)
        self.frame_count = 0
        # events
        self.goals: List[dict] = []            # {frame, side:'left'/'right', team}
        self.fouls: List[dict] = []            # {frame, players:[tid,tid], reason}
        self._last_goal_frame = None
        self._last_foul_frame = None

    def update_player(self, track_id: int, team: int, pitch_pos, frame_idx: int = 0):
        if track_id not in self.players:
            self.players[track_id] = PlayerStats(track_id=track_id, team=team)
        st = self.players[track_id]
        if st.team == 3 and team != 3:
            st.team = team  # refine team once known
        st.add_position(pitch_pos, self.dt, frame_idx, self.smooth)

    def update_possession(self, ball_pitch_pos, player_pitch_positions: Dict[int, list]):
        """
        Record which team possessed the ball this frame: the team of the
        nearest tracked player to the ball (within a radius). -1 if no one.
        """
        self.frame_count += 1
        if ball_pitch_pos is None or not player_pitch_positions:
            self.possession_closest.append(-1)
            return -1
        best_tid, best_d = None, float("inf")
        for tid, pos in player_pitch_positions.items():
            if pos is None:
                continue
            d = float(np.linalg.norm(np.array(pos) - np.array(ball_pitch_pos)))
            if d < best_d:
                best_d = d
                best_tid = tid
        # possession radius: a player must be within ~2.5m of the ball
        POSS_RADIUS = 2.5
        if best_tid is not None and best_d <= POSS_RADIUS:
            team = self.players[best_tid].team
            self.possession_closest.append(team)
            return team
        self.possession_closest.append(-1)
        return -1

    # ---- goal detection (geometric) ---------------------------------------
    def update_goal(self, ball_pitch_pos, frame: int) -> Optional[str]:
        """
        Detect a goal when the ball centre crosses inside the goal mouth.
        Returns the side ('left' / 'right') if a goal was counted this frame,
        else None. Debounced so a single goal isn't counted many times.
        """
        if ball_pitch_pos is None:
            return None
        x, y = float(ball_pitch_pos[0]), float(ball_pitch_pos[1])
        side = None
        if x <= GOAL_LINE_TOL_M and abs(y - 34.0) <= GOAL_HALF_WIDTH_M:
            side = "left"
        elif x >= 105.0 - GOAL_LINE_TOL_M and abs(y - 34.0) <= GOAL_HALF_WIDTH_M:
            side = "right"
        if side is None:
            return None
        debounce = int(GOAL_DEBOUNCE_SEC * self.fps)
        if self._last_goal_frame is None or (frame - self._last_goal_frame) > debounce:
            self._last_goal_frame = frame
            self.goals.append(dict(frame=frame, side=side))
            return side
        return None

    # ---- foul detection (heuristic) ---------------------------------------
    def update_fouls(self, players_pos_team: Dict[int, tuple], frame: int) -> Optional[dict]:
        """
        Heuristic foul flag: two OPPOSING players (teams 0 vs 1) in close
        contact (< FOUL_CONTACT_M) where at least one sharply decelerates.
        Clearly a heuristic -- jostling also triggers it.
        players_pos_team: {track_id: (np.pos, team)}
        """
        tids = list(players_pos_team.keys())
        contacts = []
        for i in range(len(tids)):
            ti = tids[i]
            pi, teami = players_pos_team[ti]
            if teami not in (0, 1):
                continue
            for j in range(i + 1, len(tids)):
                tj = tids[j]
                pj, teamj = players_pos_team[tj]
                if teamj not in (0, 1) or teamj == teami:
                    continue
                dist = float(np.linalg.norm(np.array(pi) - np.array(pj)))
                if dist > FOUL_CONTACT_M:
                    continue
                # decel check on either player
                decel = self._deceleration(ti) or self._deceleration(tj)
                reason = "opposing players in close contact"
                if decel and decel >= FOUL_DECEL_KMH:
                    reason = (f"opposing players in close contact + sharp "
                              f"deceleration (~{decel:.0f} km/h)")
                contacts.append((ti, tj, reason))
        if not contacts:
            return None
        debounce = int(FOUL_DEBOUNCE_SEC * self.fps)
        if self._last_foul_frame is not None and (frame - self._last_foul_frame) <= debounce:
            return None
        self._last_foul_frame = frame
        ev = dict(frame=frame, players=[c[0] for c in contacts], reason=contacts[0][2])
        self.fouls.append(ev)
        return ev

    def _deceleration(self, track_id: int) -> Optional[float]:
        sp = self.players.get(track_id)
        if sp is None or len(sp._speeds) <= FOUL_LOOKBACK_FRAMES:
            return None
        recent = sp._speeds[-1]
        past = sp._speeds[-(FOUL_LOOKBACK_FRAMES + 1)]
        drop = past - recent
        return float(drop) if drop > 0 else None

    # ---- aggregates ---------------------------------------------------------
    def team_distance(self) -> Dict[int, float]:
        out = defaultdict(float)
        for st in self.players.values():
            if st.team in (0, 1):
                out[st.team] += st.distance_m
        return dict(out)

    def team_possession_pct(self) -> Dict[int, float]:
        counts = defaultdict(int)
        for t in self.possession_closest:
            counts[t] += 1
        total = max(1, len(self.possession_closest))
        return {k: 100.0 * v / total for k, v in counts.items()}

    def top_speedsters(self, n: int = 5):
        ranked = sorted(self.players.values(), key=lambda s: -s.max_speed_kmh)
        return [(s.track_id, s.team, round(s.max_speed_kmh, 2)) for s in ranked[:n]]

    def summary(self) -> dict:
        return dict(
            n_players=len([s for s in self.players.values() if s.team in (0, 1)]),
            team_distance={k: round(v, 1) for k, v in self.team_distance().items()},
            team_possession={k: round(v, 1) for k, v in self.team_possession_pct().items()},
            top_speed=self.top_speedsters(5),
            goals=[g for g in self.goals],
            fouls=[f for f in self.fouls],
            n_goals=len(self.goals),
            n_fouls=len(self.fouls),
        )
