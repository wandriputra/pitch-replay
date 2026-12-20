import os
import time

import numpy as np
import pandas as pd
import pytest

from pitch_replay.renderer import Renderer, RenderOptions
from pitch_replay.synthetic import synthetic_clip
from pitch_replay.tracking import Clip, Segment
from test_tracking import meta, rows


def single(observed=True):
    return Clip(meta(), rows([(0, 0, 1, "home", 0, 0, observed, float(observed))]))


def test_shape_and_dtype():
    image = Renderer(synthetic_clip(1)).frame_image(
        0, RenderOptions(width=640, height=360)
    )
    assert image.shape == (360, 640, 3) and image.dtype == np.uint8
    assert image.flags.c_contiguous


def test_pitch_to_px_centre_and_corners():
    r, opts = Renderer(single()), RenderOptions(width=640, height=360, hud=False)
    assert r.pitch_to_px(0, 0, opts) == pytest.approx((320, 180))
    for x in [-52.5, 52.5]:
        for y in [-34, 34]:
            px, py = r.pitch_to_px(x, y, opts)
            assert 0 < px < 640 and 0 < py < 360
    opts.hud = True
    assert r.pitch_to_px(0, 0, opts)[0] < 320


def test_player_pixel_has_team_colour():
    r, opts = Renderer(single()), RenderOptions(hud=False, labels=False)
    x, y = map(round, r.pitch_to_px(0, 0, opts))
    np.testing.assert_allclose(
        r.frame_image(0, opts)[y, x].astype(int),
        [int(r.colours["home"][i : i + 2], 16) for i in (1, 3, 5)],
        atol=12,
    )


def test_unobserved_player_is_fainter():
    r, opts = Renderer(single(False)), RenderOptions(hud=False, labels=False)
    x, y = map(round, r.pitch_to_px(0, 0, opts))
    base = Renderer(Clip(meta(), rows([]))).frame_image(0, opts)
    faded = r.frame_image(0, opts)
    # At the right edge of the hollow ring, require a 35% team-colour blend.
    background = base[y, x + 8].astype(float)
    ring = faded[y, x + 8].astype(float)
    team = np.array([int(r.colours["home"][i : i + 2], 16) for i in (1, 3, 5)])
    alpha = (ring[0] - background[0]) / (team[0] - background[0])
    assert 0.20 < alpha < 0.45
    np.testing.assert_allclose(ring, background * (1 - alpha) + team * alpha, atol=3)
    np.testing.assert_array_equal(faded[y, x], base[y, x])


def test_empty_frame_renders_pitch_only():
    opts = RenderOptions(width=640, height=360, hud=False)
    np.testing.assert_array_equal(
        Renderer(single()).frame_image(5, opts),
        Renderer(Clip(meta(), rows([]))).frame_image(5, opts),
    )


def test_empty_clip_renders():
    r = Renderer(Clip(meta(), rows([])))
    assert r.frame_image(0, RenderOptions()).shape == (1080, 1920, 3)


def test_no_ball_hud_renders(monkeypatch):
    opts = RenderOptions()
    no_ball = Renderer(single())
    texts = capture_text(no_ball, monkeypatch)
    unknown = no_ball.frame_image(0, opts)
    assert "—" in texts
    c = Clip(
        meta(),
        rows([(0, 0, 1, "home", 0, 0, True, 1), (0, 0, 0, "ball", 0.1, 0, True, 1)]),
    )
    known = Renderer(c).frame_image(0, opts)
    # Limit the comparison to possession text and its bar, excluding the pitch.
    assert np.any(unknown[430:505, 1450:1880] != known[430:505, 1450:1880])


def test_track_at_px_hit_and_miss():
    r, opts = Renderer(single()), RenderOptions()
    assert r.track_at_px(0, *r.pitch_to_px(0, 0, opts), opts) == 1
    assert r.track_at_px(0, 0, 0, opts) is None
    assert r.track_at_px(9, *r.pitch_to_px(0, 0, opts), opts) is None


@pytest.mark.parametrize("role", ["home", "away"])
def test_options_do_not_crash(role):
    c = Clip(
        meta(segments=[Segment(0, 0, False)]),
        rows([(0, 0, 1, "home", 0, 0, True, 1), (0, 0, 2, "home", 2, 2, True, 1)]),
    )
    r = Renderer(c)
    opts = RenderOptions(
        labels=True,
        trails=True,
        heatmap=role,
        shape=True,
        selected_track=1,
        playback_speed=2,
    )
    assert r.frame_image(0, opts).shape == (1080, 1920, 3)
    assert r.frame_image(1, opts).shape == (1080, 1920, 3)


def many_track_clip():
    c = synthetic_clip()
    base = c.frames.query("track_id == 1")
    extras = [
        base.assign(
            track_id=track, x=base.x + track % 6, role="home" if track % 2 else "away"
        )
        for track in range(25, 203)
    ]
    return Clip(c.meta, pd.concat([c.frames, *extras], ignore_index=True))


@pytest.mark.slow
@pytest.mark.parametrize(
    "many_tracks,trails", [(False, False), (False, True), (True, True)]
)
def test_frame_time_budget(many_tracks, trails):
    c = many_track_clip() if many_tracks else synthetic_clip()
    r, opts = (
        Renderer(c),
        RenderOptions(
            trails=trails,
            selected_track=1,
            control=not many_tracks,
            lines=not many_tracks,
            labels="speed",
            shape=not many_tracks,
            heatmap="home" if not many_tracks else None,
        ),
    )
    r.frame_image(150, opts)
    start = time.perf_counter()
    for f in range(150, 170):
        r.frame_image(f, opts)
    average = (time.perf_counter() - start) / 20
    assert average < 0.040 * (3 if os.environ.get("CI") else 1), (
        f"{average * 1000:.2f} ms/frame"
    )


def capture_text(renderer, monkeypatch):
    texts = []
    original = renderer._text

    def record(canvas, text, *args, **kwargs):
        texts.append(str(text))
        return original(canvas, text, *args, **kwargs)

    monkeypatch.setattr(renderer, "_text", record)
    return texts


@pytest.mark.parametrize(
    "frame,expected", [(1498, "00:59.9"), (1499, "01:00.0"), (1500, "01:00.0")]
)
def test_hud_clock_rounds_before_splitting(frame, expected, monkeypatch):
    r = Renderer(Clip(meta(1501), rows([])))
    texts = capture_text(r, monkeypatch)
    r.frame_image(frame, RenderOptions())
    assert expected in texts
    assert not any("00:60.0" in text for text in texts)


def test_labels_are_above_ball():
    # The label of track 8 overlaps the ball; label pixels must survive.
    c = Clip(meta(), rows([(0, 0, 8, "home", 0, 0, True, 1)]))
    opts = RenderOptions(hud=False, labels=True)
    r = Renderer(c)
    with_label = r.frame_image(0, opts)
    opts.labels = False
    without_label = r.frame_image(0, opts)
    mask = np.any(with_label != without_label, axis=2)
    ys, xs = np.nonzero(mask)
    assert len(xs) > 0
    # Put the ball underneath the brightest label pixel.
    i = np.argmax(with_label[ys, xs].sum(axis=1))
    cx, cy = r.pitch_to_px(0, 0, opts)
    scale = r.pitch_to_px(1, 0, opts)[0] - cx
    ball_x, ball_y = (xs[i] - cx) / scale, (ys[i] - cy) / scale
    c = Clip(
        meta(),
        rows(
            [
                (0, 0, 8, "home", 0, 0, True, 1),
                (0, 0, 0, "ball", ball_x, ball_y, True, 1),
            ]
        ),
    )
    r = Renderer(c)
    no_label = r.frame_image(0, opts)
    opts.labels = True
    label_above_ball = r.frame_image(0, opts)
    assert np.any(label_above_ball[ys[i], xs[i]] != no_label[ys[i], xs[i]])


def test_zero_frame_clip_is_not_camera_away(monkeypatch):
    opts = RenderOptions()
    zero = Renderer(Clip(meta(0), rows([])))
    texts = capture_text(zero, monkeypatch)
    image = zero.frame_image(0, opts)
    expected = Renderer(Clip(meta(1), rows([]))).frame_image(0, opts)
    np.testing.assert_array_equal(image, expected)
    assert not any("camera away" in t for t in texts)


def test_fonts_try_portable_fallbacks(monkeypatch):
    from types import SimpleNamespace
    import skia

    make = skia.Typeface.MakeFromName
    calls = []

    def lookup(name, style):
        calls.append(name)
        return None if name in ("Helvetica Neue", "Menlo") else make(name, style)

    monkeypatch.setattr(skia, "Typeface", SimpleNamespace(MakeFromName=lookup))
    r = Renderer(single())
    assert r._font is not None and r._mono is not None
    assert any(name not in ("Helvetica Neue", "Menlo") for name in calls)
    assert r.frame_image(0, RenderOptions()).any()


def ownership_clip():
    # No data initially; no-owner gap at frame 3; unusable frame 5.
    owners = {
        1: (1, "home"),
        2: (2, "home"),
        4: (3, "away"),
        5: (2, "home"),
        6: (4, "away"),
    }
    data = []
    for f, (track, role) in owners.items():
        data.extend(
            [
                (f, f / 25, track, role, 0, 0, True, 1),
                (f, f / 25, 0, "ball", 0.1, 0, True, 1),
            ]
        )
    return Clip(meta(7, [Segment(5, 5, False)]), rows(data))


def test_hud_running_totals_inclusive_and_seekable(monkeypatch):
    from pitch_replay import stats

    c = ownership_clip()
    totals = stats.summary(c)
    assert totals["possession_share"] == {"home": 0.5, "away": 0.5}
    assert totals["pass_count"] == {"home": 1, "away": 1}
    r = Renderer(c)
    texts = capture_text(r, monkeypatch)

    # No statistics functions may be called while rendering, including after seeks.
    def recomputed(*args, **kwargs):
        pytest.fail("HUD totals must be precomputed")

    for name in ("summary", "possession", "possession_share", "pass_count"):
        monkeypatch.setattr(stats, name, recomputed)
    for frame, share, passes in [
        (0, "—", "0   /   0"),
        (1, "100%   /   0%", "0   /   0"),
        (2, "100%   /   0%", "1   /   0"),
        (3, "100%   /   0%", "1   /   0"),
        (4, "67%   /   33%", "1   /   0"),
        (5, "67%   /   33%", "1   /   0"),
        (6, "50%   /   50%", "1   /   1"),
        (1, "100%   /   0%", "0   /   0"),
    ]:
        texts.clear()
        r.frame_image(frame, RenderOptions())
        assert share in texts and passes in texts, (frame, texts)


def test_dark_kits_are_readable_and_similar_teams_distinct():
    from pitch_replay.colours import display_colours, contrast, delta_e

    for home, away in [
        ("#1E2850", "#22264C"),
        ("#FEFEFE", "#FFFFFF"),
        ("#E63946", "#2A6FDB"),
    ]:
        colours = display_colours({"home": home, "away": away})
        for role in ("home", "away"):
            assert contrast(colours[role], "#183D35") >= 4.5
            assert contrast(colours[role], "#1C443B") >= 4.5
        assert delta_e(colours["home"], colours["away"]) >= 25
        assert colours["unknown"] not in (colours["home"], colours["away"])


def test_mapping_failure_message_and_old_segment_compatibility(monkeypatch):
    c = Clip(meta(1, [Segment(0, 0, False, "mapping")]), rows([]))
    r = Renderer(c)
    texts = capture_text(r, monkeypatch)
    r.frame_image(0, RenderOptions())
    assert any("no pitch mapping" in text for text in texts)
    assert not any("camera away" in text for text in texts)


def test_compact_hud_leaves_full_pitch_width():
    r = Renderer(single())
    opts = RenderOptions(width=1920, height=1080, compact_hud=True)
    assert r.pitch_to_px(0, 0, opts)[0] == 960
    assert r.pitch_to_px(52.5, 34, opts)[0] > 1600


def test_heatmap_image_is_one_team_on_an_empty_pitch():
    import numpy as np
    from pitch_replay.renderer import Renderer
    from pitch_replay.synthetic import synthetic_clip

    clip = synthetic_clip(2.0)
    r = Renderer(clip)
    home = r.heatmap_image("home", 420, 280)
    away = r.heatmap_image("away", 420, 280)
    assert home.shape == (280, 420, 3) and home.dtype == np.uint8
    assert not np.array_equal(home, away)
    # Same picture whatever frame the viewer is on: no players, no HUD.
    assert np.array_equal(home, Renderer(clip).heatmap_image("home", 420, 280))


def test_heatmap_image_is_smoothed_into_areas():
    import numpy as np
    from pitch_replay.renderer import smooth_heat

    h = np.zeros((68, 105))
    h[34, 52] = 10
    s = smooth_heat(h, sigma_cells=3)
    assert s.shape == h.shape
    assert s[34, 52] == s.max() and s[34, 55] > 0 and s[34, 70] < s.max() * 0.01
    assert np.isclose(s.sum(), h.sum(), rtol=0.05)
