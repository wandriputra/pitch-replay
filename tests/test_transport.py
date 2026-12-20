import pytest

from pitch_replay.playback import Playback
from pitch_replay.renderer import RenderOptions
from pitch_replay.synthetic import synthetic_clip
from pitch_replay.transport import BAR_H, Transport
from pitch_replay.viewer import run_viewer


def test_seek_to_sets_an_absolute_frame_and_clamps():
    p = Playback(251, 25)
    p.seek_to(100)
    assert p.frame == 100
    p.seek_to(-5)
    assert p.frame == 0
    p.seek_to(10_000)
    assert p.frame == 250


def test_transport_hit_targets_and_seek_fraction():
    t = Transport()
    lay = t.layout(1200, 700)
    assert lay["bar"] == (0, 700 - BAR_H, 1200, BAR_H)
    centre = lambda r: (r[0] + r[2] // 2, r[1] + r[3] // 2)  # noqa: E731
    for name in ("back", "play", "rewind", "forward", "speed"):
        assert t.hit(centre(lay[name]), 1200, 700) == (name, None)
    x, y, w, h = lay["track"]
    name, fraction = t.hit((x + w // 4, y + h // 2), 1200, 700)
    assert name == "seek" and fraction == pytest.approx(0.25, abs=0.01)
    assert t.hit((5, 5), 1200, 700) is None  # content area, not the bar


def _click(pos):
    import pygame

    return pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=pos)


def _render_frames(monkeypatch):
    from pitch_replay import renderer as renderer_module

    calls, original = [], renderer_module.Renderer.frame_image

    def counted(self, frame, opts):
        calls.append((frame, opts.width, opts.height))
        return original(self, frame, opts)

    monkeypatch.setattr(renderer_module.Renderer, "frame_image", counted)
    return calls


def test_back_button_closes_the_viewer(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    import pygame

    calls = _render_frames(monkeypatch)
    lay = Transport().layout(640, 400)
    back = (lay["back"][0] + 4, lay["back"][1] + 4)
    batches = iter([[_click(back)]])
    monkeypatch.setattr(pygame.event, "get", lambda: next(batches, []))
    run_viewer(synthetic_clip(2.0), RenderOptions(width=640, height=400), max_frames=10)
    assert calls == []  # closed before drawing anything


def test_clicking_the_seek_bar_jumps_and_content_leaves_room_for_it(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    import pygame

    clip = synthetic_clip(4.0)
    calls = _render_frames(monkeypatch)
    lay = Transport().layout(640, 400)
    x, y, w, h = lay["track"]
    batches = iter([[_click((x + w // 2, y + h // 2))]])
    monkeypatch.setattr(pygame.event, "get", lambda: next(batches, []))
    run_viewer(clip, RenderOptions(width=640, height=400), max_frames=1)
    frame, width, height = calls[0]
    assert abs(frame - (clip.meta.n_frames - 1) / 2) <= 2
    assert (width, height) == (640, 400 - BAR_H)
