import os
import time

from pitch_replay.app.library import (
    check_video,
    find_clips,
    find_videos,
    video_workspace,
)


def test_find_videos_filters_and_sorts(tmp_path):
    for name in ("b.mov", "a.MP4", "notes.txt"):
        (tmp_path / name).write_bytes(b"x")
    assert find_videos(tmp_path) == [tmp_path / "a.MP4", tmp_path / "b.mov"]
    assert find_videos(tmp_path / "missing") == []


def test_find_clips_skips_cache_newest_first(tmp_path):
    for folder in ("old", "new", "new/.cache/x", "s/.staging/y"):
        (tmp_path / folder).mkdir(parents=True)
        (tmp_path / folder / "match.json").write_text("{}")
    past = time.time() - 100
    os.utime(tmp_path / "old" / "match.json", (past, past))
    assert find_clips(tmp_path) == [tmp_path / "new", tmp_path / "old"]


def test_video_workspace(tmp_path):
    assert video_workspace(tmp_path, tmp_path / "videos" / "game.mp4") == (
        tmp_path / "build" / "videos" / "game"
    )


def test_check_video_rejects_unreadable(tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_text("not a video")
    assert isinstance(check_video(bad), str)
    assert isinstance(check_video(tmp_path / "x.txt"), str)
    assert isinstance(check_video(tmp_path / "missing.mp4"), str)
