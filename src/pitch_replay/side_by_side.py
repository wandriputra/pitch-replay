"""Source footage (annotated) beside the pitch replay, for export and the viewer.

Needs the optional extract runtime (OpenCV) and the clip's source video.
"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from dataclasses import replace

from .app import ui
from .renderer import Renderer, RenderOptions
from .tracking import Clip


def source_video(clip: Clip, video: Path | None = None) -> Path | None:
    """The footage for this clip, if it exists on disk."""
    path = video if video is not None else clip.meta.source_video
    if path is None:
        return None
    path = Path(path)
    return path if path.is_file() else None


MAX_FORWARD = 12  # frames decoded in order rather than seeking (~0.5 s at 25 fps)


class SideBySide:
    """Compose one frame: letterboxed, annotated footage left; replay right."""

    def __init__(
        self,
        clip: Clip,
        renderer: Renderer,
        video: Path | None = None,
        frames_needed: int | None = None,
    ):
        path = source_video(clip, video)
        if path is None:
            raise ValueError(
                "side-by-side view requires an existing source video; use --video PATH"
            )
        from .extract import require_extract

        require_extract()
        from .extract.video import VideoReader

        self.clip, self.renderer = clip, renderer
        self.reader = VideoReader(path, clip.meta.video_start_s)
        needed = clip.meta.n_frames if frames_needed is None else frames_needed
        if (
            not np.isclose(self.reader.info.fps, clip.meta.fps, rtol=0.001)
            or self.reader.info.n_frames < needed
        ):
            self.reader.close()
            raise ValueError(
                "source video frame rate or duration does not match tracking clip"
            )
        boxes = pd.DataFrame(columns=["frame", "track_id", "x1", "y1", "x2", "y2"])
        folder = clip._folder
        if folder is not None and (folder / "boxes.parquet").exists():
            boxes = pd.read_parquet(folder / "boxes.parquet")
        self._empty = boxes.iloc[:0]
        self._by_frame = {int(f): g for f, g in boxes.groupby("frame")}
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="decode")
        self._ahead = None
        self._last = None  # (frame, image) of the most recent read
        self._roles = (
            clip.frames.drop_duplicates("track_id").set_index("track_id").role.to_dict()
        )

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def read(self, frame: int) -> np.ndarray:
        """Source frame; the next one is decoded in the background meanwhile.

        Broadcast files have few keyframes (seconds apart), so a seek decodes
        everything since the last keyframe: tens to hundreds of milliseconds,
        against 1-3 ms for the next frame in order. Playback therefore never
        seeks for a repeated frame (kept from last time) or a short jump
        forward (decoded in order); only real jumps seek. The reader is not
        thread-safe: any request waits for the background decode first.
        """
        if self._last is not None and self._last[0] == frame:
            return self._last[1]
        ahead = self._ahead
        if ahead is not None:
            prefetched = ahead[1].result()
            self._ahead = None
            if ahead[0] == frame:
                image = prefetched
            elif ahead[0] < frame <= ahead[0] + MAX_FORWARD:
                for skipped in range(ahead[0] + 1, frame):
                    self.reader.read(skipped)  # in order: no seek
                image = self.reader.read(frame).copy()
            else:
                image = self.reader.read(frame).copy()
        else:
            image = self.reader.read(frame).copy()
        self._last = (frame, image)
        following = frame + 1
        if following < self.reader.info.n_frames:
            self._ahead = (
                following,
                self._pool.submit(lambda: self.reader.read(following).copy()),
            )
        return image

    def close(self) -> None:
        if self._ahead is not None:
            self._ahead[1].result()
            self._ahead = None
        self._pool.shutdown(wait=True)
        self.reader.close()

    def fit(self, width: int, height: int) -> tuple[int, int, int, int, float]:
        """Letterbox the footage in a width x height box: x, y, w, h, scale."""
        sw, sh = self.reader.info.width, self.reader.info.height
        scale = min(width / sw, height / sh)
        w, h = max(1, round(sw * scale)), max(1, round(sh * scale))
        return (width - w) // 2, (height - h) // 2, w, h, w / sw

    def pane(self, opts: RenderOptions) -> tuple[int, int, int, int, float]:
        """Where the footage sits in the side-by-side frame: x, y, w, h, scale."""
        return self.fit(opts.width // 2, opts.height)

    def track_at_in(
        self, frame: int, px: float, py: float, width: int, height: int
    ) -> int | None:
        """The player whose box contains a point of a width x height footage box."""
        x, y, w, h, scale = self.fit(width, height)
        if not (x <= px < x + w and y <= py < y + h):
            return None
        sx, sy = (px - x) / scale, (py - y) / scale
        margin = 6 / scale
        best, best_area = None, float("inf")
        for b in self._by_frame.get(frame, self._empty).itertuples():
            inside = (
                b.x1 - margin <= sx <= b.x2 + margin
                and b.y1 - margin <= sy <= b.y2 + margin
            )
            area = (b.x2 - b.x1) * (b.y2 - b.y1)
            if inside and area < best_area:  # nested boxes: the tighter one wins
                best, best_area = int(b.track_id), area
        return best

    def track_at(
        self, frame: int, px: float, py: float, opts: RenderOptions
    ) -> int | None:
        """The player under a point of the side-by-side frame's footage half."""
        if px >= opts.width // 2:
            return None
        return self.track_at_in(frame, px, py, opts.width // 2, opts.height)

    def footage(self, frame: int, opts: RenderOptions, width: int, height: int):
        """Annotated, letterboxed footage filling a width x height RGB image."""
        import cv2

        from .extract import annotate

        x, y, w, h, _ = self.fit(width, height)
        source = self.read(frame)
        boxes = self._by_frame.get(frame, self._empty).copy()
        boxes[["x1", "x2"]] *= w / source.shape[1]
        boxes[["y1", "y2"]] *= h / source.shape[0]
        resized = cv2.resize(source, (w, h), interpolation=cv2.INTER_AREA)
        # Annotate after resizing so markers keep their on-screen size.
        if opts.label_mode == "speed":
            speeds = {
                int(t): self.renderer._smooth.get((frame, int(t)), float("nan"))
                for t in boxes.track_id
            }
            annotated = annotate.annotate_frame(
                resized,
                boxes,
                self._roles,
                self.renderer.colours,
                opts.labels,
                speeds=speeds,
            )
        else:
            annotated = annotate.annotate_frame(
                resized,
                boxes,
                self._roles,
                self.renderer.colours,
                opts.label_mode == "id",
            )
        image = np.zeros((height, width, 3), np.uint8)
        image[y : y + h, x : x + w] = annotated
        if opts.selected_track is not None:
            self._draw_selection(image, frame, opts, boxes, (x, y, w, h))
        return image

    def compose(self, frame: int, opts: RenderOptions) -> np.ndarray:
        left_width = opts.width // 2
        replay_opts = replace(opts, width=opts.width - left_width, compact_hud=True)
        canvas = np.zeros((opts.height, opts.width, 3), np.uint8)
        canvas[:, :left_width] = self.footage(frame, opts, left_width, opts.height)
        canvas[:, left_width:] = self.renderer.frame_image(frame, replay_opts)
        return canvas

    def _draw_selection(self, canvas, frame, opts, boxes, pane) -> None:
        """Corner brackets on the chosen player and a large speed read-out."""
        import skia

        from .renderer import _colour, _paint

        x, y, w, h = pane
        unit = max(0.5, min(w / 1280, h / 720))
        rgba = np.dstack([canvas, np.full(canvas.shape[:2], 255, np.uint8)])
        surface = skia.Surface(rgba, colorType=skia.ColorType.kRGBA_8888_ColorType)
        c = surface.getCanvas()
        c.clipRect(skia.Rect.MakeXYWH(x, y, w, h))
        accent = _colour(ui.hex_colour(ui.ACCENT))
        row = boxes.loc[boxes.track_id == opts.selected_track]
        if len(row):
            b = row.iloc[0]
            # Distant players are a few pixels tall: never draw a bracket
            # smaller than a readable target around them.
            pad = 6 * unit
            mx, my = x + (b.x1 + b.x2) / 2, y + (b.y1 + b.y2) / 2
            half_w = max((b.x2 - b.x1) / 2 + pad, 18 * unit, 9)
            half_h = max((b.y2 - b.y1) / 2 + pad, 26 * unit, 13)
            x1, y1, x2, y2 = mx - half_w, my - half_h, mx + half_w, my + half_h
            arm = max(8 * unit, 0.35 * min(x2 - x1, y2 - y1))
            stroke = _paint(accent, max(2, 2.5 * unit))
            for cx, cy, dx, dy in (
                (x1, y1, 1, 1),
                (x2, y1, -1, 1),
                (x1, y2, 1, -1),
                (x2, y2, -1, -1),
            ):
                c.drawLine(cx, cy, cx + dx * arm, cy, stroke)
                c.drawLine(cx, cy, cx, cy + dy * arm, stroke)
        speed = self.renderer._smooth.get((frame, opts.selected_track), float("nan"))
        speed_text = "–" if not np.isfinite(speed) else f"{speed * 3.6:.0f}"
        r = self.renderer
        px, py = x + 16 * unit, y + 16 * unit
        pw, ph = 250 * unit, 112 * unit
        c.drawRRect(
            skia.RRect.MakeRectXY(
                skia.Rect.MakeXYWH(px, py, pw, ph), 6 * unit, 6 * unit
            ),
            _paint(_colour(ui.hex_colour(ui.PAPER), 0.85)),
        )
        r._text(
            c,
            "Perkiraan kecepatan",
            px + 14 * unit,
            py + 26 * unit,
            15 * unit,
            ui.hex_colour(ui.INK),
        )
        number = skia.Font(r._font, 46 * unit)
        number.setEmbolden(True)
        c.drawString(speed_text, px + 14 * unit, py + 78 * unit, number, _paint(accent))
        unit_x = px + 14 * unit + number.measureText(speed_text) + 6 * unit
        r._text(c, "km/h", unit_x, py + 78 * unit, 20 * unit, ui.hex_colour(ui.ACCENT))
        note = f"Pemain #{opts.selected_track}" + (
            "" if np.isfinite(speed) else " · tidak terukur"
        )
        r._text(
            c, note, px + 14 * unit, py + 100 * unit, 13 * unit, ui.hex_colour(ui.INK_2)
        )
        canvas[:] = rgba[:, :, :3]
