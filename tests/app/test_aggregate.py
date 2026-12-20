import pytest

from pitch_replay.app.aggregate import align, chunk_stats, combine, is_fallback
from pitch_replay.synthetic import synthetic_clip
from pitch_replay.tracking import DEFAULT_TEAM_COLOURS

RED, BLUE, GREY1, GREY2 = "#D01010", "#1030D0", "#808080", "#858585"


def chunk(home, away, poss=(0, 0), width=(None, None), frames=(0, 0), sprints=(0, 0)):
    team = lambda w, n: {  # noqa: E731
        "mean_width_m": w, "mean_length_m": None, "mean_area_m2": None,
        "mean_line_height_m": None, "mean_space_share": None,
        "frames_measured": n, "line_frames": 0, "space_frames": 0,
    }  # fmt: skip
    return {
        "colours": {"home": home, "away": away},
        "possession_frames": {"home": poss[0], "away": poss[1]},
        "passes": {"home": 0, "away": 0},
        "teams": {"home": team(width[0], frames[0]), "away": team(width[1], frames[1])},
        "sprints": {"home": sprints[0], "away": sprints[1]},
        "frames": 100,
    }


def test_chunk_stats_on_synthetic_clip():
    clip = synthetic_clip()
    s = chunk_stats(clip)
    assert set(s) == {
        "colours",
        "possession_frames",
        "passes",
        "teams",
        "sprints",
        "frames",
    }
    assert s["frames"] == clip.meta.n_frames
    assert sum(s["possession_frames"].values()) <= s["frames"]
    assert s["colours"] == {
        "home": clip.meta.home.colour,
        "away": clip.meta.away.colour,
    }
    assert set(s["teams"]["home"]) >= {"mean_width_m", "frames_measured"}


def test_is_fallback():
    assert is_fallback(
        chunk(DEFAULT_TEAM_COLOURS["home"].lower(), DEFAULT_TEAM_COLOURS["away"])
    )
    assert not is_fallback(chunk(RED, BLUE))


def test_align_detects_swap_and_same():
    assert align(chunk(RED, BLUE), chunk(BLUE, RED)) is True
    assert align(chunk(RED, BLUE), chunk(RED, BLUE)) is False


def test_align_ambiguous_returns_none():
    assert align(chunk(RED, BLUE), chunk(GREY1, GREY2)) is None


def test_combine_weights_by_frames():
    result = combine(
        [
            (0, chunk(RED, BLUE, poss=(60, 40), width=(40.0, 30.0), frames=(100, 100))),
            (1, chunk(RED, BLUE, poss=(20, 80), width=(50.0, None), frames=(300, 0))),
        ]
    )
    assert result["included"] == [0, 1] and result["excluded"] == []
    assert result["teams"]["home"]["mean_width_m"] == pytest.approx(47.5)
    assert result["teams"]["away"]["mean_width_m"] == pytest.approx(30.0)
    assert result["teams"]["home"]["mean_area_m2"] is None
    assert result["possession_share"] == {"home": 0.4, "away": 0.6}


def test_combine_skips_fallback_reference():
    d = DEFAULT_TEAM_COLOURS
    result = combine(
        [(0, chunk(d["home"], d["away"])), (1, chunk(RED, BLUE, sprints=(2, 3)))]
    )
    assert result["reference"] == 1
    assert result["included"] == [1] and result["excluded"] == [0]
    assert result["sprints"] == {"home": 2, "away": 3}


def test_combine_swaps_and_excludes():
    result = combine(
        [
            (0, chunk(RED, BLUE, poss=(10, 0), sprints=(1, 0))),
            (1, chunk(BLUE, RED, poss=(30, 0), sprints=(5, 0))),
            (2, chunk(GREY1, GREY2, poss=(99, 0))),
        ]
    )
    assert result["included"] == [0, 1] and result["excluded"] == [2]
    assert result["possession_share"] == {"home": 0.25, "away": 0.75}
    assert result["sprints"] == {"home": 1, "away": 5}
    assert result["colours"] == {"home": RED, "away": BLUE}


def test_combine_empty():
    result = combine([])
    assert result["included"] == [] and result["possession_share"] is None
