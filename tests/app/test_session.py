import json
import os
from datetime import datetime

import pytest

from pitch_replay.app import session as session_mod
from pitch_replay.app.session import ChunkState, LiveSession, list_sessions

NOW = datetime(2026, 12, 17, 19, 30)


def make(tmp_path, **kw):
    return LiveSession.create(tmp_path, (10, 20, 640, 360), 2, now=NOW, **kw)


def test_create_and_reload_roundtrip(tmp_path):
    s = make(tmp_path, chunk_s=120.0)
    assert s.folder == tmp_path / "build" / "live" / "2026-12-17_1930"
    assert s.every_s == 6.0
    s.save()
    loaded = LiveSession.load(s.folder)
    assert (loaded.crop, loaded.screen, loaded.chunk_s) == (
        (10, 20, 640, 360),
        2,
        120.0,
    )
    assert list_sessions(tmp_path) == [s.folder]


def test_create_avoids_existing_folder(tmp_path):
    first = make(tmp_path)
    first.save()
    assert make(tmp_path).folder.name == "2026-12-17_1930_2"


def test_save_is_atomic(tmp_path, monkeypatch):
    s = make(tmp_path)
    s.save()
    before = (s.folder / "session.json").read_text()
    s.chunk_s = 1.0

    def boom(*a):
        raise OSError("disk full")

    monkeypatch.setattr(session_mod.os, "replace", boom)
    with pytest.raises(OSError):
        s.save()
    assert (s.folder / "session.json").read_text() == before


def test_completed_indices_from_segment_list(tmp_path):
    s = make(tmp_path)
    s.save()
    (s.folder / "segments.csv").write_text(
        "chunk_000.mp4,0.000000,300.000000\nchunk_001.mp4,300.000000,600.000000\n"
    )
    for i in range(3):
        s.video(i).write_bytes(b"x")
    assert s.completed_indices() == [0, 1]


def _ready_for(names):
    def ready(calibration, video):
        ok = calibration.parent.name in names
        return (
            ok,
            None if ok else "keyframe 0: at least four confirmed landmarks required",
        )

    return ready


def test_refresh_derives_states(tmp_path):
    s = make(tmp_path)
    s.save()
    (s.folder / "segments.csv").write_text(
        "".join(f"chunk_{i:03d}.mp4,0,1\n" for i in range(3))
    )
    s.tracking(0).mkdir(parents=True)
    (s.tracking(0) / "match.json").write_text("{}")
    s.stats(0).write_text("{}")
    s.refresh(_ready_for({"chunk_001"}))
    states = [c.state for c in s.chunks]
    assert states == [ChunkState.READY, ChunkState.QUEUED, ChunkState.NEEDS_CALIBRATION]
    assert "keyframe 0" in s.chunks[2].message


def test_refresh_keeps_skipped_and_running(tmp_path):
    s = make(tmp_path)
    (s.folder).mkdir(parents=True)
    (s.folder / "segments.csv").write_text("chunk_000.mp4,0,1\nchunk_001.mp4,1,2\n")
    s.refresh(_ready_for(set()))
    s.chunks[0].state = ChunkState.SKIPPED
    s.chunks[1].state = ChunkState.EXTRACTING
    s.refresh(_ready_for({"chunk_000", "chunk_001"}))
    assert [c.state for c in s.chunks] == [ChunkState.SKIPPED, ChunkState.EXTRACTING]


def test_load_requeues_interrupted_extract(tmp_path):
    s = make(tmp_path)
    (s.folder).mkdir(parents=True)
    (s.folder / "segments.csv").write_text("chunk_000.mp4,0,1\n")
    s.refresh(_ready_for({"chunk_000"}))
    s.chunks[0].state = ChunkState.EXTRACTING
    s.save()
    loaded = LiveSession.load(s.folder)
    loaded.refresh(_ready_for({"chunk_000"}))
    assert loaded.chunks[0].state == ChunkState.QUEUED


def test_failed_stays_failed_until_retry(tmp_path):
    s = make(tmp_path)
    (s.folder).mkdir(parents=True)
    (s.folder / "segments.csv").write_text("chunk_000.mp4,0,1\n")
    s.refresh(_ready_for({"chunk_000"}))
    s.chunks[0].state, s.chunks[0].message = ChunkState.FAILED, "boom"
    s.refresh(_ready_for({"chunk_000"}))
    assert s.chunks[0].state == ChunkState.FAILED
    s.retry(0)
    s.refresh(_ready_for({"chunk_000"}))
    assert s.chunks[0].state == ChunkState.QUEUED


def test_session_json_stores_state_strings(tmp_path):
    s = make(tmp_path)
    (s.folder).mkdir(parents=True)
    (s.folder / "segments.csv").write_text("chunk_000.mp4,0,1\n")
    s.refresh(_ready_for(set()))
    s.save()
    data = json.loads((s.folder / "session.json").read_text())
    assert data["chunks"][0]["state"] == "needs_calibration"
    assert not any(p.name.endswith(".tmp") for p in s.folder.iterdir())
    assert os.path.exists(s.folder / "session.json")
