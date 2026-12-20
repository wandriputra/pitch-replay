import numpy as np
import pytest

from pitch_replay.renderer import Renderer, RenderOptions
from pitch_replay.synthetic import synthetic_clip
from synthetic_broadcast import make_broadcast


@pytest.fixture
def clip_with_video(tmp_path):
    p = tmp_path / "source.mp4"
    make_broadcast(synthetic_clip(0.4, 10), p, size=(320, 180))
    c = synthetic_clip(0.4, 10)
    c.meta.source_video = str(p)
    return c


def test_composer_puts_video_left_and_pitch_right(clip_with_video):
    from pitch_replay.side_by_side import SideBySide

    with SideBySide(clip_with_video, Renderer(clip_with_video)) as sbs:
        image = sbs.compose(0, RenderOptions(width=640, height=180))
    assert image.shape == (180, 640, 3) and image.dtype == np.uint8
    assert image[:, :320].mean() != pytest.approx(image[:, 320:].mean(), abs=2)


def test_composer_requires_source_video():
    from pitch_replay.side_by_side import SideBySide, source_video

    c = synthetic_clip(0.4, 10)
    assert source_video(c) is None
    with pytest.raises(ValueError, match="source video"):
        SideBySide(c, Renderer(c))


def _events(monkeypatch, first):
    import pygame

    batches = iter([first])
    monkeypatch.setattr(pygame.event, "get", lambda: next(batches, []))


def _count_compose(monkeypatch):
    import pitch_replay.side_by_side as sbs

    calls = []
    original = sbs.SideBySide.compose

    def compose(self, frame, opts):
        calls.append((opts.width, opts.height))
        return original(self, frame, opts)

    monkeypatch.setattr(sbs.SideBySide, "compose", compose)
    return calls


def test_viewer_opens_side_by_side_when_video_exists(clip_with_video, monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    from pitch_replay.viewer import run_viewer

    calls = _count_compose(monkeypatch)
    run_viewer(clip_with_video, max_frames=2, view="side")
    assert len(calls) >= 1  # unchanged frames are not redrawn


def test_v_key_toggles_side_by_side(clip_with_video, monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    import pygame
    from pitch_replay.viewer import run_viewer

    calls = _count_compose(monkeypatch)
    _events(monkeypatch, [pygame.event.Event(pygame.KEYDOWN, key=pygame.K_v)])
    run_viewer(clip_with_video, max_frames=2, view="side")  # V: side -> pitch
    assert calls == []


def test_viewer_without_video_ignores_v(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    import pygame
    from pitch_replay.viewer import run_viewer

    _events(monkeypatch, [pygame.event.Event(pygame.KEYDOWN, key=pygame.K_v)])
    run_viewer(synthetic_clip(0.4, 10), max_frames=2)


@pytest.fixture
def extracted(tmp_path):
    from pitch_replay.extract.calibration import KeyframeFlowMapper
    from pitch_replay.extract.detect import FakeDetector
    from pitch_replay.extract.pipeline import ExtractConfig, run_extract
    from pitch_replay.tracking import load_clip
    from test_calibration import calibration

    p = tmp_path / "source.mp4"
    hs, b = make_broadcast(synthetic_clip(1.1, 10), p)
    out = tmp_path / "tracking"
    run_extract(
        p,
        out,
        ExtractConfig(
            detector=FakeDetector(b),
            mapper=KeyframeFlowMapper(calibration(hs, 10, [0, 10])),
        ),
    )
    return load_clip(out)


def _a_box(sbs, frame=5):
    box = sbs._by_frame[frame].iloc[0]
    return int(box.track_id), box


def test_click_on_player_in_video_selects_it(extracted):
    from pitch_replay.side_by_side import SideBySide

    opts = RenderOptions(width=1920, height=540)
    with SideBySide(extracted, Renderer(extracted)) as sbs:
        track, box = _a_box(sbs)
        x, y, w, h, scale = sbs.pane(opts)
        px = x + (box.x1 + box.x2) / 2 * scale
        py = y + (box.y1 + box.y2) / 2 * scale
        assert sbs.track_at(5, px, py, opts) == track
        assert sbs.track_at(5, 3, 3, opts) is None
        assert sbs.track_at(5, opts.width - 3, py, opts) is None  # pitch half


def test_selected_player_gets_brackets_and_speed_callout(extracted):
    from dataclasses import replace

    from pitch_replay.side_by_side import SideBySide

    opts = RenderOptions(width=1920, height=540)
    with SideBySide(extracted, Renderer(extracted)) as sbs:
        track, box = _a_box(sbs)
        plain = sbs.compose(5, opts)
        chosen = sbs.compose(5, replace(opts, selected_track=track))
        x, y, w, h, scale = sbs.pane(opts)
        bx1, by1 = int(x + box.x1 * scale), int(y + box.y1 * scale)
        corner = (slice(max(0, by1 - 12), by1 + 12), slice(max(0, bx1 - 12), bx1 + 12))
        assert not np.array_equal(plain[corner], chosen[corner])
        callout = (slice(y + 8, y + 120), slice(x + 8, x + 300))
        assert not np.array_equal(plain[callout], chosen[callout])


def test_viewer_click_on_video_selects_player(extracted, monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    import pygame
    from pitch_replay.side_by_side import SideBySide
    from pitch_replay.viewer import run_viewer

    opts = RenderOptions(width=1920, height=540)
    with SideBySide(extracted, Renderer(extracted)) as sbs:
        track, box = _a_box(sbs, frame=0)
        x, y, w, h, scale = sbs.pane(opts)
        pos = (
            round(x + (box.x1 + box.x2) / 2 * scale),
            round(y + (box.y1 + box.y2) / 2 * scale),
        )
    _events(
        monkeypatch, [pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=pos)]
    )
    run_viewer(extracted, opts, max_frames=1, view="side")
    assert opts.selected_track == track


def test_brackets_have_a_minimum_size_for_distant_players(extracted):
    from dataclasses import replace

    import pandas as pd
    from pitch_replay.side_by_side import SideBySide

    opts = RenderOptions(width=1920, height=540)
    with SideBySide(extracted, Renderer(extracted)) as sbs:
        track, _ = _a_box(sbs)
        # A far-away player: 6 x 12 source pixels around the pane centre.
        cx, cy = sbs.reader.info.width / 2, sbs.reader.info.height / 2
        tiny = pd.DataFrame(
            [
                {
                    "frame": 5,
                    "track_id": track,
                    "x1": cx - 3,
                    "y1": cy - 6,
                    "x2": cx + 3,
                    "y2": cy + 6,
                }
            ]
        )
        sbs._by_frame[5] = tiny
        plain = sbs.compose(5, opts)
        chosen = sbs.compose(5, replace(opts, selected_track=track))
        x, y, w, h, scale = sbs.pane(opts)
        px, py = round(x + cx * scale), round(y + cy * scale)
        # The bracket corners sit well outside the tiny box (at least 14 px away).
        ring = np.zeros(plain.shape[:2], bool)
        ring[py - 40 : py + 41, px - 40 : px + 41] = True
        ring[py - 14 : py + 15, px - 14 : px + 15] = False
        changed = (plain != chosen).any(axis=2) & ring
        assert changed.sum() > 40


def test_prefetching_reader_returns_the_same_frames(clip_with_video):
    from pitch_replay.extract.video import VideoReader
    from pitch_replay.side_by_side import SideBySide, source_video

    with VideoReader(source_video(clip_with_video)) as direct:
        expected = [direct.read(f).copy() for f in (0, 1, 2, 3, 1, 2)]
    with SideBySide(clip_with_video, Renderer(clip_with_video)) as sbs:
        got = [
            sbs.read(f).copy() for f in (0, 1, 2, 3, 1, 2)
        ]  # sequential, then a seek
    for a, b in zip(expected, got):
        assert np.array_equal(a, b)


def _count_seeks(monkeypatch):
    from pitch_replay.extract import video as video_mod

    seeks, original = [], video_mod.VideoReader.read

    def traced(self, frame):
        if self._next != self.first + frame:
            seeks.append(frame)
        return original(self, frame)

    monkeypatch.setattr(video_mod.VideoReader, "read", traced)
    return seeks


def test_repeating_a_frame_does_not_seek(clip_with_video, monkeypatch):
    from pitch_replay.side_by_side import SideBySide

    seeks = _count_seeks(monkeypatch)
    with SideBySide(clip_with_video, Renderer(clip_with_video)) as sbs:
        first = sbs.read(0).copy()
        for _ in range(3):
            assert np.array_equal(sbs.read(0), first)  # a redraw of the same frame
        sbs.read(1)
    assert seeks == [0] or seeks == []  # only the very first positioning, if any


def test_small_forward_jumps_decode_forward_instead_of_seeking(
    clip_with_video, monkeypatch
):
    from pitch_replay.extract.video import VideoReader
    from pitch_replay.side_by_side import SideBySide, source_video

    with VideoReader(source_video(clip_with_video)) as direct:
        expected = {f: direct.read(f).copy() for f in range(4)}
    seeks = _count_seeks(monkeypatch)
    with SideBySide(clip_with_video, Renderer(clip_with_video)) as sbs:
        sbs.read(0)
        jumped = sbs.read(3).copy()  # playback skipped frames 1 and 2
    assert np.array_equal(jumped, expected[3])
    assert all(f == 0 for f in seeks)
