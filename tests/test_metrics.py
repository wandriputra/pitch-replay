import numpy as np
import pytest

from pitch_replay.metrics import MatchMetrics
from pitch_replay.tracking import Clip
from test_stats import point
from test_tracking import meta, rows


def build(points, n, direction="right"):
    m = meta(n)
    m.home_attacks = direction
    return Clip(m, rows(points))


def ball(f, x, y=0.0):
    return point(f, x, y, 0, "ball")


def test_team_distance_and_high_speed_running():
    n = 51  # a home player runs 7 m/s (25 km/h) for 2 s; an away player stands
    pts = [point(f, -10 + f * 7 / 25, 0, 1, "home") for f in range(n)]
    pts += [point(f, 20, 0, 11, "away") for f in range(n)]
    m = MatchMetrics(build(pts, n))
    assert m.distance[25, 0] == pytest.approx(7.0, rel=1e-3)
    assert m.distance[-1, 0] == pytest.approx(14.0, rel=1e-3)
    assert m.distance[-1, 1] == 0
    assert 0.6 * 14 < m.hsr[-1, 0] <= 14.0 + 1e-6
    assert m.hsr[-1, 1] == 0


def test_jogging_is_not_high_speed_running():
    n = 51  # 4 m/s = 14.4 km/h
    pts = [point(f, -10 + f * 4 / 25, 0, 1, "home") for f in range(n)]
    m = MatchMetrics(build(pts, n))
    assert m.distance[-1, 0] > 7.5 and m.hsr[-1, 0] == 0


def test_players_per_third_follow_attack_direction():
    pts = [
        point(0, -40, 0, 1, "home"),
        point(0, -30, 5, 2, "home"),
        point(0, 0, 0, 3, "home"),
        point(0, 40, 0, 11, "away"),
        point(0, 5, 5, 12, "away"),
    ]
    right = MatchMetrics(build(pts, 1, "right")).thirds(0)
    assert right["labels"] == ("Pertahanan kandang", "Tengah", "Serangan kandang")
    assert right["home"] == (2, 1, 0) and right["away"] == (0, 1, 1)
    left = MatchMetrics(build(pts, 1, "left")).thirds(0)
    assert left["home"] == (0, 1, 2) and left["away"] == (1, 1, 0)
    unknown = MatchMetrics(build(pts, 1, None)).thirds(0)
    assert unknown["labels"] == ("Sepertiga kiri", "Tengah", "Sepertiga kanan")
    assert unknown["home"] == (2, 1, 0)


def _pass_clip(direction="right"):
    """Home #1 holds the ball at x=-20, then home #2 receives it at x=0.

    Away players stand at x=-10 and -5 (between passer and receiver) and +10.
    """
    pts = []
    for f in range(20):
        x = -20 if f < 10 else 0
        pts.append(ball(f, x))
        pts.append(point(f, -20, 0.5, 1, "home"))
        pts.append(
            point(f, 0, 0.5, 2, "home") if f >= 10 else point(f, 0, 30, 2, "home")
        )
        for i, ax in enumerate((-10, -5, 10)):
            pts.append(point(f, ax, 15, 11 + i, "away"))
    return build(pts, 20, direction)


def test_progressive_and_line_breaking_pass():
    m = MatchMetrics(_pass_clip())
    assert tuple(m.passes[9]) == (0, 0) and tuple(m.passes[-1]) == (1, 0)
    assert tuple(m.progressive_passes[-1]) == (1, 0)
    assert tuple(m.line_breaks[-1]) == (1, 0)


def test_backward_pass_is_neither_progressive_nor_line_breaking():
    m = MatchMetrics(_pass_clip("left"))
    assert tuple(m.passes[-1]) == (1, 0)
    assert tuple(m.progressive_passes[-1]) == (0, 0)
    assert tuple(m.line_breaks[-1]) == (0, 0)


def test_ball_carry_counts_when_threshold_reached():
    pts = []
    for f in range(20):  # home #1 dribbles 0.3 m per frame: 5.7 m forward
        x = -20 + 0.3 * f
        pts += [ball(f, x), point(f, x, 0.5, 1, "home"), point(f, 30, 30, 11, "away")]
    m = MatchMetrics(build(pts, 20))
    assert tuple(m.carries[5]) == (0, 0)
    assert tuple(m.carries[-1]) == (1, 0)
    assert tuple(m.progressive_carries[-1]) == (1, 0)
    assert tuple(m.progressive_carries[12]) == (0, 0)


def test_pressure_on_ball_carrier():
    pts = [
        ball(0, 0),
        point(0, 0, 0.5, 1, "home"),
        point(0, 3, 0.5, 11, "away"),
        point(0, 0, 4.5, 12, "away"),
        point(0, 10, 0, 13, "away"),
        point(1, 0, 0.5, 1, "home"),
    ]
    m = MatchMetrics(build(pts, 2))
    p = m.pressure(0)
    assert p["role"] == "home" and p["count"] == 2
    assert p["nearest_m"] == pytest.approx(3.0)
    assert m.pressure(1) is None  # no ball, no carrier


def test_field_tilt_shares_attacking_third_possession():
    pts = []
    for f in range(30):
        if f < 10:  # home on the ball in its attacking third (x > 17.5)
            pts += [ball(f, 30), point(f, 30, 0.5, 1, "home")]
        elif f < 20:  # away on the ball at x=30: its own defensive third
            pts += [ball(f, 30), point(f, 30, 0.5, 11, "away")]
        else:  # away on the ball in its attacking third (x < -17.5)
            pts += [ball(f, -30), point(f, -30, 0.5, 11, "away")]
    m = MatchMetrics(build(pts, 30))
    assert m.field_tilt(9) == pytest.approx((1.0, 0.0))
    assert m.field_tilt(29) == pytest.approx((0.5, 0.5))
    assert MatchMetrics(build(pts, 30, None)).field_tilt(29) is None


def test_metrics_without_direction_leave_directional_counts_unknown():
    m = MatchMetrics(_pass_clip(None))
    assert tuple(m.passes[-1]) == (1, 0)
    assert m.progressive_passes is None and m.line_breaks is None
    assert m.progressive_carries is None


def test_space_and_area_timelines_have_one_value_per_frame():
    from pitch_replay.synthetic import synthetic_clip

    clip = synthetic_clip(2.0)
    m = MatchMetrics(clip)
    assert m.space.shape == (clip.meta.n_frames, 2)
    assert m.area.shape == (clip.meta.n_frames, 2)
    assert np.isfinite(m.area).any()
