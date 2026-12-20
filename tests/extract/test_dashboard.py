import numpy as np
import pytest

from pitch_replay.renderer import Renderer, RenderOptions
from pitch_replay.synthetic import synthetic_clip
from synthetic_broadcast import make_broadcast


@pytest.fixture
def clip_with_video(tmp_path):
    p = tmp_path / "source.mp4"
    make_broadcast(synthetic_clip(0.8, 10), p, size=(320, 180))
    c = synthetic_clip(0.8, 10)
    c.meta.source_video = str(p)
    return c


def _overlap(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return ax < bx + bw and bx < ax + aw and ay < by + bh and by < ay + ah


@pytest.mark.parametrize("size", [(1920, 1080), (1440, 900), (1280, 720)])
def test_layout_has_video_pitch_and_four_cards(size):
    from pitch_replay.dashboard import dashboard_layout

    w, h = size
    lay = dashboard_layout(w, h)
    regions = [lay["video"], lay["pitch"], *lay["cards"]]
    assert len(lay["cards"]) == 4
    for i, a in enumerate(regions):
        x, y, rw, rh = a
        assert 0 <= x and 0 <= y and x + rw <= w and y + rh <= h and rw > 0 and rh > 0
        for b in regions[i + 1 :]:
            assert not _overlap(a, b)
    assert lay["video"][2] > lay["pitch"][2] * 0.9  # footage gets the wider half


def test_dashboard_without_video_draws_placeholder_pitch_and_cards():
    from pitch_replay.dashboard import Dashboard, dashboard_layout

    clip = synthetic_clip(2.0)
    opts = RenderOptions(width=1600, height=900)
    image = Dashboard(clip, Renderer(clip)).compose(30, opts)
    assert image.shape == (900, 1600, 3)
    lay = dashboard_layout(1600, 900)
    for name in ("pitch",):
        x, y, w, h = lay[name]
        assert image[y : y + h, x : x + w].std() > 5
    for x, y, w, h in lay["cards"]:
        assert image[y : y + h, x : x + w].std() > 5  # text and bars drawn


def test_dashboard_shows_footage_when_available(clip_with_video):
    from pitch_replay.dashboard import Dashboard, dashboard_layout
    from pitch_replay.side_by_side import SideBySide

    opts = RenderOptions(width=1280, height=720)
    r = Renderer(clip_with_video)
    plain = Dashboard(clip_with_video, r).compose(3, opts)
    with SideBySide(clip_with_video, r) as sbs:
        with_video = Dashboard(clip_with_video, r, sbs).compose(3, opts)
    x, y, w, h = dashboard_layout(1280, 720)["video"]
    assert not np.array_equal(
        plain[y : y + h, x : x + w], with_video[y : y + h, x : x + w]
    )


def test_dashboard_click_on_pitch_selects_track():
    from dataclasses import replace

    from pitch_replay.dashboard import Dashboard, dashboard_layout

    clip = synthetic_clip(2.0)
    r = Renderer(clip)
    d = Dashboard(clip, r)
    opts = RenderOptions(width=1600, height=900)
    px, py, pw, ph = dashboard_layout(1600, 900)["pitch"]
    row = clip.at(10).iloc[0]
    tx, ty = r.pitch_to_px(row.x, row.y, replace(opts, width=pw, height=ph, hud=False))
    assert d.track_at(10, px + tx, py + ty, opts) == int(row.track_id)
    assert d.track_at(10, 2, opts.height - 2, opts) is None  # cards area


def _count(monkeypatch, cls_path, name):
    import importlib

    module_name, cls_name = cls_path.rsplit(".", 1)
    cls = getattr(importlib.import_module(module_name), cls_name)
    calls, original = [], getattr(cls, name)

    def wrapped(self, *a, **k):
        calls.append(1)
        return original(self, *a, **k)

    monkeypatch.setattr(cls, name, wrapped)
    return calls


def test_viewer_starts_on_dashboard_and_v_cycles_views(clip_with_video, monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    import pygame
    from pitch_replay.viewer import run_viewer

    dash = _count(monkeypatch, "pitch_replay.dashboard.Dashboard", "compose_rgba")
    side = _count(monkeypatch, "pitch_replay.side_by_side.SideBySide", "compose")
    v = pygame.event.Event(pygame.KEYDOWN, key=pygame.K_v)
    batches = iter([[], [v], [v], [v]])
    monkeypatch.setattr(pygame.event, "get", lambda: next(batches, []))
    run_viewer(clip_with_video, max_frames=4, view="dashboard")
    # frame 1 dashboard · frame 2 side-by-side · frame 3 pitch only · frame 4 dashboard
    assert len(dash) == 2 and len(side) == 1


def test_timelines_are_smoothed_against_single_frame_spikes():
    from pitch_replay.dashboard import smooth_series

    values = np.full(100, 100.0)
    values[50] = 10.0
    values[70:75] = np.nan
    out = smooth_series(values, window=25)
    assert out[50] == pytest.approx(100.0)
    assert np.isnan(out[72])  # long gaps stay gaps rather than being invented
    assert out.shape == values.shape
