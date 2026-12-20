import numpy as np
import pytest

pytest.importorskip("cv2")

from pitch_replay.app.calib import calibration_ready, seed_from_previous  # noqa: E402
from pitch_replay.extract.calibrate_ui import CalibrationSession  # noqa: E402
from pitch_replay.extract.calibration import (  # noqa: E402
    Calibration,
    Keyframe,
    load_calibration,
    save_calibration,
)
from pitch_replay.extract.homography import unproject  # noqa: E402
from pitch_replay.extract.pitch_model import LANDMARKS  # noqa: E402
from pitch_replay.extract.video import VideoReader  # noqa: E402
from pitch_replay.synthetic import synthetic_clip  # noqa: E402
from synthetic_broadcast import make_broadcast  # noqa: E402

NAMES = ["left_corner_far", "right_corner_far", "left_corner_near",
         "right_corner_near", "centre_spot", "left_penalty_spot"]  # fmt: skip


@pytest.fixture
def video(tmp_path):
    clip = synthetic_clip(2.1, fps=10)
    path = tmp_path / "chunk_000.mp4"
    hs, _ = make_broadcast(clip, path)
    return path, hs


def points(h):
    return dict(zip(NAMES, map(tuple, unproject(h, [LANDMARKS[n] for n in NAMES]))))


def test_ready_false_when_missing(tmp_path, video):
    ok, reason = calibration_ready(tmp_path / "none.json", video[0])
    assert not ok and reason == "belum dikalibrasi"


def test_ready_reports_unconfirmed_keyframe(tmp_path, video):
    path, hs = video
    c = Calibration("x", 10, 105, 68, [Keyframe(0, points(hs[0]), [])])
    save_calibration(c, tmp_path / "c.json")
    ok, reason = calibration_ready(tmp_path / "c.json", path)
    assert not ok and "keyframe 0" in reason


def test_ready_reports_fps_mismatch(tmp_path, video):
    path, hs = video
    save_calibration(
        Calibration("x", 25, 105, 68, [Keyframe(0, points(hs[0]))]), tmp_path / "c.json"
    )
    ok, reason = calibration_ready(tmp_path / "c.json", path)
    assert not ok and "fps" in reason


def test_ready_true_for_valid_calibration(tmp_path, video):
    path, hs = video
    c = Calibration("x", 10, 105, 68, [Keyframe(f, points(hs[f])) for f in (0, 20)])
    save_calibration(c, tmp_path / "c.json")
    assert calibration_ready(tmp_path / "c.json", path) == (True, None)


def test_seed_copies_last_points_unconfirmed(tmp_path, video):
    path, hs = video
    previous = tmp_path / "prev.json"
    last = points(hs[20])
    save_calibration(
        Calibration("x", 10, 105, 68, [Keyframe(0, points(hs[0])), Keyframe(20, last)]),
        previous,
    )
    out = tmp_path / "out.json"
    assert seed_from_previous(path, out, previous, every_s=1.0)
    seeded = load_calibration(out)
    with VideoReader(path) as r:
        expected = CalibrationSession(r.info, 1.0).keyframe_frames
    assert [k.frame for k in seeded.keyframes] == expected
    assert seeded.keyframes[0].confirmed == []
    assert np.allclose(list(seeded.keyframes[0].points.values()), list(last.values()))
    assert all(not k.points for k in seeded.keyframes[1:])


def test_seed_skips_existing_or_missing_previous(tmp_path, video):
    path, _ = video
    out = tmp_path / "out.json"
    assert not seed_from_previous(path, out, tmp_path / "missing.json")
    out.write_text("{}")
    assert not seed_from_previous(path, out, out)
