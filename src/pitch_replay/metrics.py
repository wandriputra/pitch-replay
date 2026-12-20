"""Per-frame match metrics for the analyst dashboard.

Every running total is computed once per clip as an array with one row per
frame (columns home, away), so the dashboard can seek in either direction.
"Now" metrics are cheap functions of a single frame.

Definitions (visible players only; nothing is inferred off-screen):

* Team distance: sum of every track's measured step distance.
* High-speed running: distance covered while the smoothed speed is at least
  20 km/h.
* Pass: the existing ownership-change heuristic (same team, new owner).
  Progressive: the ball moves at least 10 m toward the opponent's goal.
  Line-breaking: forward pass that passes at least two opponents along the
  length of the pitch (opponent x strictly between start and end).
* Ball carry: one owner keeps the ball (gaps up to 0.4 s allowed) while it
  moves at least 3 m from where the carry started; progressive once it has
  moved at least 5 m toward the opponent's goal. Counted when reached.
* Pressure: opponents within 5 m of the current ball carrier, and the nearest.
* Field tilt: share of each team's on-ball frames spent in its attacking third.

Directional metrics need a known attacking direction; without one they are
None and the dashboard shows a dash.
"""

import numpy as np
import pandas as pd

from . import stats
from .tracking import Clip

ROLES = ("home", "away")
HSR_MPS = 20 / 3.6
PROGRESSIVE_PASS_M = 10.0
LINE_BREAK_OPPONENTS = 2
CARRY_M = 3.0
PROGRESSIVE_CARRY_M = 5.0
CARRY_GAP_S = 0.4
PRESSURE_M = 5.0


def _cumulative(n: int, frames, roles, values) -> np.ndarray:
    out = np.zeros((n, 2))
    columns = np.array([ROLES.index(r) for r in roles], dtype=int)
    np.add.at(out, (np.asarray(frames, dtype=int), columns), np.asarray(values, float))
    return out.cumsum(axis=0)


class MatchMetrics:
    def __init__(self, clip: Clip):
        self.clip = clip
        n = self.n = clip.meta.n_frames
        fps = clip.meta.fps
        self.directions = stats.attack_directions(clip)
        self.possession, self.passes = stats.cumulative_team_stats(clip)

        series = stats.position_series(clip)
        self.space = series[["home_space", "away_space"]].to_numpy()
        self.area = series[["home_area", "away_area"]].to_numpy()
        self.shape = {
            role: series[
                [f"{role}_width", f"{role}_length", f"{role}_area", f"{role}_n"]
            ].to_numpy()
            for role in ROLES
        }

        role_of = clip.frames.drop_duplicates("track_id").set_index("track_id").role
        team = clip.frames.loc[clip.frames.role.isin(ROLES)]
        team_tracks = set(team.track_id.unique())

        k = stats.track_kinematics(clip)
        k = k.loc[k.track_id.isin(team_tracks)]
        step = k.groupby("track_id").cum_distance_m.diff().fillna(k.cum_distance_m)
        self.distance = _cumulative(n, k.frame, k.track_id.map(role_of), step)

        speed = stats.smoothed_speed(clip)
        fast = speed.loc[speed.speed_mps >= HSR_MPS]
        self.hsr = _cumulative(
            n, fast.frame, fast.track_id.map(role_of), fast.speed_mps / fps
        )

        self._ball_metrics(stats.possession(clip))

    # Ball-based metrics ----------------------------------------------------
    def _ball_metrics(self, owners: pd.DataFrame) -> None:
        clip, n, fps = self.clip, self.n, self.clip.meta.fps
        usable = stats._usable_rows(clip)
        balls = usable.loc[usable.role == "ball"].drop_duplicates("frame")
        self.ball_xy = np.full((n, 2), np.nan)
        self.ball_xy[balls.frame.to_numpy()] = balls[["x", "y"]].to_numpy(float)
        self.owner_track = owners.owner_track_id.astype("float").to_numpy()
        self.owner_role = owners.owner_role.astype("object").to_numpy()

        d = self.directions
        third = clip.meta.pitch_length / 6
        progressive, line_breaks, carries, prog_carries, tilt = [], [], [], [], []
        previous = None  # (frame, track, role) of the last known owner
        carry = None  # [track, start_xy, last_frame, counted, progressive]
        gap = max(1, round(CARRY_GAP_S * fps))
        for f in np.flatnonzero(~pd.isna(self.owner_track)):
            track, role = int(self.owner_track[f]), self.owner_role[f]
            xy = self.ball_xy[f]
            sign = d[role] if d else None
            if sign is not None and np.isfinite(xy[0]) and sign * xy[0] > third:
                tilt.append((f, role))
            # Passes: the same rule as stats._pass_events, plus geometry.
            if previous is not None and previous[1] != track and previous[2] == role:
                start = self.ball_xy[previous[0]]
                if (
                    sign is not None
                    and np.isfinite(start).all()
                    and np.isfinite(xy).all()
                ):
                    forward = sign * (xy[0] - start[0])
                    if forward >= PROGRESSIVE_PASS_M:
                        progressive.append((f, role))
                    if forward > 0:
                        lo, hi = sorted((sign * start[0], sign * xy[0]))
                        opponents = stats._position_points(clip).get(
                            (int(previous[0]), "away" if role == "home" else "home"),
                            np.empty((0, 2)),
                        )
                        between = np.count_nonzero(
                            (sign * opponents[:, 0] > lo)
                            & (sign * opponents[:, 0] < hi)
                        )
                        if between >= LINE_BREAK_OPPONENTS:
                            line_breaks.append((f, role))
            previous = (f, track, role)
            # Carries: one owner, short gaps allowed, counted when reached.
            if not np.isfinite(xy).all():
                continue
            if carry is None or carry[0] != track or f - carry[2] > gap:
                carry = [track, xy.copy(), f, False, False]
                continue
            carry[2] = f
            moved = xy - carry[1]
            if not carry[3] and np.hypot(*moved) >= CARRY_M:
                carry[3] = True
                carries.append((f, role))
            if (
                sign is not None
                and not carry[4]
                and sign * moved[0] >= PROGRESSIVE_CARRY_M
            ):
                carry[4] = True
                prog_carries.append((f, role))

        def total(events):
            frames = [f for f, _ in events]
            return _cumulative(n, frames, [r for _, r in events], np.ones(len(events)))

        self.carries = total(carries)
        if d:
            self.progressive_passes = total(progressive)
            self.line_breaks = total(line_breaks)
            self.progressive_carries = total(prog_carries)
            self._tilt = total(tilt)
        else:
            self.progressive_passes = self.line_breaks = None
            self.progressive_carries = self._tilt = None

    # "Now" metrics ---------------------------------------------------------
    def thirds(self, frame: int) -> dict:
        """Visible players per third: home defensive, middle, home attacking."""
        third = self.clip.meta.pitch_length / 6
        points = stats._position_points(self.clip)
        counts = {}
        for role in ROLES:
            x = points.get((frame, role), np.empty((0, 2)))[:, 0]
            counts[role] = (
                int(np.count_nonzero(x < -third)),
                int(np.count_nonzero((x >= -third) & (x <= third))),
                int(np.count_nonzero(x > third)),
            )
        if not self.directions:
            labels = ("Sepertiga kiri", "Tengah", "Sepertiga kanan")
        else:
            labels = ("Pertahanan kandang", "Tengah", "Serangan kandang")
            if self.directions["home"] < 0:  # home attacks left: its defence is right
                counts = {r: c[::-1] for r, c in counts.items()}
        return {"labels": labels, **counts}

    def pressure(self, frame: int) -> dict | None:
        if not 0 <= frame < self.n or pd.isna(self.owner_track[frame]):
            return None
        role, track = self.owner_role[frame], int(self.owner_track[frame])
        rows = self.clip.at(frame)
        carrier = rows.loc[rows.track_id == track, ["x", "y"]].to_numpy(float)
        if not len(carrier):
            return None
        opponents = stats._position_points(self.clip).get(
            (frame, "away" if role == "home" else "home"), np.empty((0, 2))
        )
        distances = np.hypot(*(opponents - carrier[0]).T) if len(opponents) else []
        return {
            "role": role,
            "track": track,
            "count": int(np.count_nonzero(np.asarray(distances) <= PRESSURE_M)),
            "nearest_m": float(np.min(distances)) if len(opponents) else None,
        }

    def field_tilt(self, frame: int) -> tuple[float, float] | None:
        if self._tilt is None:
            return None
        counts = self._tilt[frame]
        total = counts.sum()
        return None if total == 0 else (counts[0] / total, counts[1] / total)
