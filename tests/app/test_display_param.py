import pytest

from pitch_replay.synthetic import synthetic_clip
from pitch_replay.viewer import run_viewer


def record_set_mode(monkeypatch):
    import pygame

    real, seen = pygame.display.set_mode, []

    def set_mode(size, flags=0, *args, display=0, **kw):
        seen.append(display)
        return real(size, flags)

    monkeypatch.setattr(pygame.display, "set_mode", set_mode)
    return seen


def test_viewer_opens_on_requested_display(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    seen = record_set_mode(monkeypatch)
    run_viewer(synthetic_clip(1.0), max_frames=1, display=1)
    assert seen == [1]


def test_calibration_opens_on_requested_display(tmp_path, monkeypatch):
    pytest.importorskip("cv2")
    from pitch_replay.extract.calibrate_ui import _run_calibrate
    from pitch_replay.extract.video import VideoReader
    from synthetic_broadcast import make_broadcast

    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    path = tmp_path / "v.mp4"
    make_broadcast(synthetic_clip(0.4, 10), path)
    seen = record_set_mode(monkeypatch)
    with VideoReader(path) as r:
        _run_calibrate(r, tmp_path / "c.json", max_frames=1, display=1)
    assert seen == [1]
