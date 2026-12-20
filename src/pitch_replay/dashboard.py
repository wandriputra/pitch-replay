"""Analyst dashboard: footage, pitch and four metric cards in one frame.

Layout: annotated footage top-left, the pitch (space control, team shapes,
speeds) top-right, and four cards underneath: match state, on-ball actions,
territory and running, and two timelines with a playhead.
"""

from dataclasses import replace

import numpy as np
import skia

from .app import ui
from .metrics import MatchMetrics
from .renderer import Renderer, RenderOptions, _colour, _paint
from .tracking import Clip

# The app's colour tokens (pitch_replay.app.ui), as hex for skia.
PAPER = ui.hex_colour(ui.PAPER)
CARD = ui.hex_colour(ui.PANEL)
RULE = ui.hex_colour(ui.RULE)
INK = ui.hex_colour(ui.INK)
INK_2 = ui.hex_colour(ui.INK_2)
INK_3 = ui.hex_colour(ui.INK_3)
ACCENT = ui.hex_colour(ui.ACCENT)


def dashboard_layout(width: int, height: int) -> dict:
    """Pixel rectangles (x, y, w, h) for the video, pitch and four cards."""
    top_h = round(height * 0.56)
    video_w = round(width * 0.57)
    margin = max(8, round(width * 0.012))
    gap = margin
    cards_y = top_h + margin
    cards_h = height - cards_y - margin
    card_w = (width - 2 * margin - 3 * gap) // 4
    cards = [(margin + i * (card_w + gap), cards_y, card_w, cards_h) for i in range(4)]
    return {
        "video": (0, 0, video_w, top_h),
        "pitch": (video_w, 0, width - video_w, top_h),
        "cards": cards,
    }


def smooth_series(values: np.ndarray, window: int) -> np.ndarray:
    """Centred rolling median for display; samples that were missing stay missing."""
    import pandas as pd

    window = max(1, int(window))
    out = (
        pd.Series(values, dtype=float)
        .rolling(window, center=True, min_periods=max(1, window // 4))
        .median()
        .to_numpy(copy=True)  # pandas may hand back a read-only view
    )
    out[~np.isfinite(values)] = np.nan
    return out


def _fmt_pct(v) -> str:
    return "–" if v is None or not np.isfinite(v) else f"{100 * v:.0f}%"


class Dashboard:
    def __init__(self, clip: Clip, renderer: Renderer, footage=None):
        self.clip, self.renderer, self.footage = clip, renderer, footage
        self.metrics = MatchMetrics(clip)
        self._timeline_cache: dict = {}
        self._buffer = None
        self._surface = None

    # Geometry and picking --------------------------------------------------
    def _pitch_opts(self, opts: RenderOptions, rect) -> RenderOptions:
        return replace(
            opts, width=rect[2], height=rect[3], hud=False, compact_hud=False
        )

    def track_at(self, frame: int, px: float, py: float, opts: RenderOptions):
        lay = dashboard_layout(opts.width, opts.height)
        vx, vy, vw, vh = lay["video"]
        if vx <= px < vx + vw and vy <= py < vy + vh:
            if self.footage is None:
                return None
            return self.footage.track_at_in(frame, px - vx, py - vy, vw, vh)
        x, y, w, h = lay["pitch"]
        if x <= px < x + w and y <= py < y + h:
            return self.renderer.track_at_px(
                frame, px - x, py - y, self._pitch_opts(opts, lay["pitch"])
            )
        return None

    # Drawing ---------------------------------------------------------------
    def compose(self, frame: int, opts: RenderOptions) -> np.ndarray:
        """The dashboard as an RGB image."""
        return np.ascontiguousarray(self.compose_rgba(frame, opts)[:, :, :3])

    def compose_rgba(self, frame: int, opts: RenderOptions) -> np.ndarray:
        """The dashboard drawn into a reused RGBA buffer (valid until next call).

        The viewer blits this directly; reusing one buffer and one skia
        surface avoids allocating and copying a full frame several times.
        """
        size = (opts.height, opts.width)
        if self._buffer is None or self._buffer.shape[:2] != size:
            self._buffer = np.full((*size, 4), 255, np.uint8)
            self._surface = skia.Surface(
                self._buffer, colorType=skia.ColorType.kRGBA_8888_ColorType
            )
        rgba = self._buffer
        lay = dashboard_layout(opts.width, opts.height)
        vx, vy, vw, vh = lay["video"]
        if self.footage is not None:
            rgba[vy : vy + vh, vx : vx + vw, :3] = self.footage.footage(
                frame, opts, vw, vh
            )
        px, py, pw, ph = lay["pitch"]
        rgba[py : py + ph, px : px + pw, :3] = self.renderer.frame_image(
            frame, self._pitch_opts(opts, lay["pitch"])
        )
        canvas = self._surface.getCanvas()
        canvas.drawRect(
            skia.Rect.MakeXYWH(0, vh, opts.width, opts.height - vh),
            _paint(_colour(PAPER)),
        )
        canvas.drawLine(0, vh, opts.width, vh, _paint(_colour(RULE), 1))
        unit = max(0.6, min(opts.width / 1920, opts.height / 1080))
        if self.footage is None:
            self._placeholder(canvas, lay["video"], unit)
        cards = lay["cards"]
        self._card_state(canvas, cards[0], frame, unit)
        self._card_actions(canvas, cards[1], frame, unit)
        self._card_territory(canvas, cards[2], frame, unit)
        self._card_timelines(canvas, cards[3], frame, unit)
        self._surface.flushAndSubmit()
        return rgba

    # Text helpers
    def _text(self, c, text, x, y, size, colour=INK, mono=False, bold=False):
        font = skia.Font(self.renderer._mono if mono else self.renderer._font, size)
        font.setEmbolden(bold)
        c.drawString(str(text), x, y, font, _paint(_colour(colour)))
        return font.measureText(str(text))

    def _label(self, c, text, x, y, unit):
        return self._text(c, text.upper(), x, y, 14 * unit, INK_2)

    def _bar(self, c, x, y, w, h, home_share, unit):
        c.drawRRect(
            skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(x, y, w, h), h / 2, h / 2),
            _paint(_colour(RULE)),
        )
        if home_share is None or not np.isfinite(home_share):
            return
        cols = self.renderer.colours
        split = x + w * float(np.clip(home_share, 0, 1))
        c.save()
        c.clipRRect(skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(x, y, w, h), h / 2, h / 2))
        c.drawRect(
            skia.Rect.MakeLTRB(x, y, split, y + h), _paint(_colour(cols["home"]))
        )
        c.drawRect(
            skia.Rect.MakeLTRB(split, y, x + w, y + h), _paint(_colour(cols["away"]))
        )
        c.restore()

    def _card(self, c, rect, unit):
        x, y, w, h = rect
        c.drawRRect(
            skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(x, y, w, h), 8 * unit, 8 * unit),
            _paint(_colour(CARD)),
        )
        c.drawRRect(
            skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(x, y, w, h), 8 * unit, 8 * unit),
            _paint(_colour(RULE), 1),
        )
        c.save()
        c.clipRect(skia.Rect.MakeXYWH(x, y, w, h))
        return x + 24 * unit, y + 36 * unit, w - 48 * unit

    def _placeholder(self, c, rect, unit):
        x, y, w, h = rect
        c.drawRect(skia.Rect.MakeXYWH(x, y, w, h), _paint(_colour(PAPER)))
        text = "Video sumber tidak tersedia untuk klip ini"
        font = skia.Font(self.renderer._font, 18 * unit)
        c.drawString(
            text,
            x + (w - font.measureText(text)) / 2,
            y + h / 2,
            font,
            _paint(_colour(INK_3)),
        )

    # Cards -----------------------------------------------------------------
    def _card_state(self, c, rect, frame, unit):
        m, clip = self.metrics, self.clip
        x, y, w = self._card(c, rect, unit)
        seconds = frame / clip.meta.fps
        clock = f"{int(seconds // 60):02d}:{seconds % 60:04.1f}"
        cw = self._text(
            c, clock, x, y + 30 * unit, 54 * unit, INK, mono=True, bold=True
        )
        self._text(
            c, "TRACKING REPLAY", x + cw + 12 * unit, y + 24 * unit, 13 * unit, INK_2
        )
        y += 62 * unit
        cols = self.renderer.colours
        for i, (role, name) in enumerate(
            (("home", clip.meta.home.name), ("away", clip.meta.away.name))
        ):
            lx = x + i * w / 2
            c.drawCircle(
                lx + 6 * unit, y - 6 * unit, 6 * unit, _paint(_colour(cols[role]))
            )
            self._text(c, name, lx + 20 * unit, y, 18 * unit, INK)
        y += 44 * unit
        share = m.possession[frame] if m.possession[frame].sum() > 0 else None
        self._label(c, "Penguasaan bola", x, y, unit)
        y += 32 * unit
        self._pair(c, x, y, share, _fmt_pct, unit)
        self._bar(
            c, x, y + 14 * unit, w, 8 * unit, None if share is None else share[0], unit
        )
        y += 58 * unit
        space = m.space[frame]
        self._label(c, "Ruang terlihat (saat ini)", x, y, unit)
        y += 32 * unit
        known = np.isfinite(space).all()
        self._pair(c, x, y, space if known else None, _fmt_pct, unit)
        total = space.sum() if known else 0
        self._bar(
            c, x, y + 14 * unit, w, 8 * unit, space[0] / total if total else None, unit
        )
        y += 58 * unit
        self._label(c, "Field tilt (sepertiga serang)", x, y, unit)
        y += 32 * unit
        tilt = m.field_tilt(frame)
        self._pair(c, x, y, tilt, _fmt_pct, unit)
        c.restore()

    def _pair(self, c, x, y, pair, fmt, unit, size=26):
        if pair is None:
            self._text(c, "–", x, y, size * unit, INK, mono=True)
            return
        self._text(
            c, f"{fmt(pair[0])}  /  {fmt(pair[1])}", x, y, size * unit, INK, mono=True
        )

    def _card_actions(self, c, rect, frame, unit):
        m = self.metrics
        x, y, w = self._card(c, rect, unit)
        whole = lambda v: f"{v:.0f}"  # noqa: E731
        self._label(c, "Umpan (progresif / pemecah lini)", x, y, unit)
        y += 40 * unit
        self._pair(c, x, y, m.passes[frame], whole, unit, size=34)
        y += 32 * unit
        if m.progressive_passes is None:
            detail = "Prog: –    Pemecah lini: –   (arah serang belum diketahui)"
        else:
            p, lb = m.progressive_passes[frame], m.line_breaks[frame]
            detail = (
                f"Prog: {p[0]:.0f}/{p[1]:.0f}    Pemecah lini: {lb[0]:.0f}/{lb[1]:.0f}"
            )
        self._text(c, detail, x, y, 17 * unit, ACCENT, mono=True)
        y += 50 * unit
        self._label(c, "Ball carry (≥3 m / prog ≥5 m)", x, y, unit)
        y += 34 * unit
        carry = m.carries[frame]
        prog = (
            "–"
            if m.progressive_carries is None
            else f"{m.progressive_carries[frame][0]:.0f} / {m.progressive_carries[frame][1]:.0f}"
        )
        self._text(
            c,
            f"{carry[0]:.0f} / {carry[1]:.0f}   (prog {prog})",
            x,
            y,
            24 * unit,
            INK,
            mono=True,
        )
        y += 50 * unit
        self._label(c, "Tekanan ke pembawa bola (saat ini)", x, y, unit)
        y += 34 * unit
        p = m.pressure(frame)
        if p is None:
            self._text(c, "–", x, y, 24 * unit, INK, mono=True)
        else:
            nearest = "–" if p["nearest_m"] is None else f"{p['nearest_m']:.1f} m"
            colour = self.renderer.colours[p["role"]]
            self._text(
                c,
                f"{p['count']} lawan ≤5 m · terdekat {nearest}",
                x,
                y,
                20 * unit,
                colour,
                mono=True,
            )
        y += 50 * unit
        self._label(c, "Bentuk tim (saat ini): L × P / luas", x, y, unit)
        for role, tag in (("home", "H"), ("away", "A")):
            y += 30 * unit
            width_m, length_m, area, n = m.shape[role][frame]
            text = (
                f"{tag}: –"
                if not np.isfinite(width_m)
                else f"{tag}: {width_m:.0f}×{length_m:.0f}m  {area:.0f}m²  n={n:.0f}"
            )
            self._text(c, text, x, y, 19 * unit, self.renderer.colours[role], mono=True)
        c.restore()

    def _card_territory(self, c, rect, frame, unit):
        m = self.metrics
        x, y, w = self._card(c, rect, unit)
        self._label(c, "Pemain per sepertiga (saat ini)", x, y, unit)
        thirds = m.thirds(frame)
        for i, label in enumerate(thirds["labels"]):
            y += 40 * unit
            h, a = thirds["home"][i], thirds["away"][i]
            self._text(c, label.upper(), x, y, 14 * unit, INK)
            self._text(
                c,
                f"{h} vs {a}  ({h - a:+d})",
                x + w * 0.48,
                y,
                17 * unit,
                ACCENT,
                mono=True,
            )
            self._bar(
                c, x, y + 12 * unit, w, 7 * unit, h / (h + a) if h + a else None, unit
            )
        y += 66 * unit
        self._label(c, "Jarak tempuh tim", x, y, unit)
        y += 36 * unit
        dist = m.distance[frame]
        self._text(
            c,
            f"H: {dist[0]:5.0f} m   A: {dist[1]:5.0f} m",
            x,
            y,
            24 * unit,
            INK,
            mono=True,
        )
        self._bar(
            c,
            x,
            y + 14 * unit,
            w,
            8 * unit,
            dist[0] / dist.sum() if dist.sum() else None,
            unit,
        )
        y += 60 * unit
        self._label(c, "Lari cepat (>20 km/h)", x, y, unit)
        y += 36 * unit
        hsr = m.hsr[frame]
        self._text(
            c,
            f"H: {hsr[0]:4.0f} m   A: {hsr[1]:4.0f} m",
            x,
            y,
            24 * unit,
            ACCENT,
            mono=True,
        )
        c.restore()

    def _card_timelines(self, c, rect, frame, unit):
        x, y, w = self._card(c, rect, unit)
        _, ry, _, rh = rect
        chart_h = (rh - 36 * unit - 3 * 34 * unit) / 2
        n = max(1, self.metrics.n - 1)
        head = x + w * frame / n
        cols = self.renderer.colours
        charts = [
            ("Linimasa kontrol ruang (%)", "space"),
            ("Kekompakan tim / luas (m²)", "area"),
        ]
        for title, kind in charts:
            self._label(c, title, x, y, unit)
            top = y + 12 * unit
            box = skia.Rect.MakeXYWH(x, top, w, chart_h)
            c.drawRect(box, _paint(_colour(PAPER)))
            image = self._timeline(kind, round(w), round(chart_h), cols)
            c.drawImage(image, x, top)
            c.drawLine(
                head, top, head, top + chart_h, _paint(_colour(INK), max(1.5, 2 * unit))
            )
            y = top + chart_h + 34 * unit
        duration = self.clip.meta.n_frames / self.clip.meta.fps
        self._text(c, "0s", x, ry + rh - 14 * unit, 12 * unit, INK_3)
        end = f"{duration:.0f}s"
        font = skia.Font(self.renderer._font, 12 * unit)
        self._text(
            c, end, x + w - font.measureText(end), ry + rh - 14 * unit, 12 * unit, INK_3
        )
        c.restore()

    def _timeline(self, kind: str, w: int, h: int, cols) -> skia.Image:
        """Static chart image, cached per size: only the playhead moves."""
        key = (kind, w, h)
        if key in self._timeline_cache:
            return self._timeline_cache[key]
        surface = skia.Surface(max(1, w), max(1, h))
        c = surface.getCanvas()
        c.clear(skia.ColorTRANSPARENT)
        n = self.metrics.n
        xs = np.linspace(0, w, n) if n > 1 else np.array([0.0])
        window = round(self.clip.meta.fps)  # one second
        if kind == "space":
            total = self.metrics.space.sum(axis=1)
            with np.errstate(invalid="ignore", divide="ignore"):
                share = smooth_series(self.metrics.space[:, 0] / total, window)
            c.drawLine(0, h / 2, w, h / 2, _paint(_colour(RULE), 1))
            self._area(c, xs, share, h, cols["home"])
        else:
            area = np.column_stack(
                [smooth_series(self.metrics.area[:, i], window) for i in range(2)]
            )
            peak = np.nanmax(area) if np.isfinite(area).any() else 1.0
            for i, role in enumerate(("home", "away")):
                self._line(c, xs, area[:, i] / peak, h, cols[role])
        image = surface.makeImageSnapshot()
        self._timeline_cache[key] = image
        return image

    @staticmethod
    def _segments(values):
        """Runs of consecutive finite samples, so gaps stay gaps."""
        finite = np.isfinite(values)
        start = None
        for i, ok in enumerate(np.append(finite, False)):
            if ok and start is None:
                start = i
            elif not ok and start is not None:
                yield start, i
                start = None

    def _area(self, c, xs, values, h, colour):
        for a, b in self._segments(values):
            path = skia.Path()
            path.moveTo(xs[a], h)
            for i in range(a, b):
                path.lineTo(xs[i], h - values[i] * h)
            path.lineTo(xs[b - 1], h)
            path.close()
            c.drawPath(path, _paint(_colour(colour, 0.55)))
            line = skia.Path()
            line.moveTo(xs[a], h - values[a] * h)
            for i in range(a + 1, b):
                line.lineTo(xs[i], h - values[i] * h)
            c.drawPath(line, _paint(_colour(colour), 1.5))

    def _line(self, c, xs, values, h, colour):
        for a, b in self._segments(values):
            path = skia.Path()
            path.moveTo(xs[a], h - values[a] * h * 0.9)
            for i in range(a + 1, b):
                path.lineTo(xs[i], h - values[i] * h * 0.9)
            c.drawPath(path, _paint(_colour(colour), 1.5))
