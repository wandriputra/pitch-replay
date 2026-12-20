import pytest

pytest.importorskip("cv2")

from pitch_replay.app.media import library_rows, thumbnail, video_info  # noqa: E402
from pitch_replay.synthetic import synthetic_clip  # noqa: E402
from pitch_replay.tracking import save_clip  # noqa: E402
from synthetic_broadcast import make_broadcast  # noqa: E402


@pytest.fixture
def video(tmp_path):
    path = tmp_path / "videos" / "game.mp4"
    path.parent.mkdir()
    make_broadcast(synthetic_clip(1.0, 10), path, size=(320, 180))
    return path


def test_video_info_reads_duration_rate_size_and_bytes(video):
    info = video_info(video)
    assert info["fps"] == pytest.approx(10)
    assert info["frames"] == 10 and info["duration_s"] == pytest.approx(1.0)
    assert (info["width"], info["height"]) == (320, 180)
    assert info["bytes"] == video.stat().st_size


def test_thumbnail_is_an_rgb_image_of_the_requested_size(video):
    image = thumbnail(video, (112, 63))
    assert image.shape == (63, 112, 3) and image.dtype.name == "uint8"
    assert image.std() > 1  # a real frame, not a blank


def test_unreadable_video_has_no_info(tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_text("nope")
    assert video_info(bad) is None and thumbnail(bad, (112, 63)) is None


def test_library_lists_videos_with_their_results_and_data_only_clips(tmp_path, video):
    save_clip(synthetic_clip(1.0), tmp_path / "build" / "videos" / "game" / "tracking")
    save_clip(synthetic_clip(1.0), tmp_path / "build" / "demo")
    save_clip(
        synthetic_clip(1.0),
        tmp_path / "build" / "live" / "s1" / "chunk_000" / "tracking",
    )
    rows = library_rows(tmp_path)
    assert [(r["kind"], r["name"]) for r in rows] == [
        ("video", "game.mp4"),
        ("clip", "demo"),
    ]
    game = rows[0]
    assert game["tracking"] == tmp_path / "build" / "videos" / "game" / "tracking"
    assert (
        game["calibration"]
        == tmp_path / "build" / "videos" / "game" / "calibration.json"
    )
    assert (
        rows[1]["tracking"] == tmp_path / "build" / "demo" and rows[1]["video"] is None
    )
