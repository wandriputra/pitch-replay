"""Pygame click tool; all editing state is usable without a display."""

from copy import deepcopy
import re
from pathlib import Path
import os
import cv2
import numpy as np
from .video import VideoInfo, VideoReader
from .pitch_model import LANDMARKS, landmarks
from .calibration import (
    Calibration,
    Keyframe,
    load_calibration,
    save_calibration,
    camera_motion,
)
from .homography import CalibrationError, fit_homography, unproject, project
from ..app import ui

MARGIN = 24
HEADER_H = 64
STRIP_H = 56
LOUPE = 112
MIN_W, MIN_H = 800, 600
PREPLACED = (110, 176, 238)  # oklch(72% 0.11 250): unconfirmed suggestion
TEMPLATE_BGR = tuple(reversed(ui.ACCENT))  # the accent in OpenCV channel order
PAPER_BGR = tuple(reversed(ui.PAPER))
STATE_TEXT = {
    "empty": ("kosong", ui.INK_3),
    "pre-placed": ("belum dikonfirmasi", PREPLACED),
    "fitted": ("cocok", ui.OK),
    "rejected": ("ditolak", ui.DANGER),
}
KEY_LEGEND = [  # most used first: rows that do not fit are dropped from the end
    ("Klik", "pasang atau konfirmasi titik"),
    ("Enter", "konfirmasi keyframe"),
    ("← →", "keyframe sebelum/berikut"),
    ("Tab", "titik berikutnya"),
    ("Backspace", "undo"),
    ("C", "hapus titik keyframe"),
    ("S / Esc", "simpan / simpan & keluar"),
    ("Delete", "lewati keyframe"),
    ("Shift+←→", "geser titik 1 piksel"),
    ("[ ]", "pratinjau frame"),
    ("A", "tambah keyframe"),
    ("Scroll", "zoom di kursor"),
    ("Klik tengah", "geser tampilan"),
]
_SIDE = {"left": "kiri", "right": "kanan"}
_POS = {"far": "jauh", "near": "dekat", "top": "atas", "bottom": "bawah", **_SIDE}


def landmark_label(name: str) -> str:
    """Readable Indonesian name for a pitch landmark."""
    parts = name.split("_")
    try:
        if name == "centre_spot":
            return "Titik tengah"
        if parts[0] == "halfway":
            return f"Garis tengah · {_POS[parts[1]]}"
        if parts[:2] == ["centre", "circle"]:
            return f"Lingkaran tengah · {_POS[parts[2]]}"
        side, rest = _SIDE[parts[0]], parts[1:]
        if rest[0] == "corner":
            return f"Sudut {side} · {_POS[rest[1]]}"
        if rest == ["penalty", "spot"]:
            return f"Titik penalti {side}"
        if rest[:2] == ["penalty", "area"]:
            return f"Kotak penalti {side} · {_POS[rest[2]]} {_POS[rest[3]]}"
        if rest[:2] == ["goal", "area"]:
            return f"Kotak gawang {side} · {_POS[rest[2]]} {_POS[rest[3]]}"
        if rest[:2] == ["penalty", "arc"]:
            return f"Busur penalti {side} · {_POS[rest[2]]}"
    except (KeyError, IndexError):
        pass
    return name.replace("_", " ")


def status_message(error: str) -> str:
    """Short Indonesian explanation for the common calibration errors."""
    if "at least four confirmed landmarks" in error:
        return "klik minimal 4 titik lalu Enter"
    if "collinear" in error or "degenerate" in error:
        return "titik terlalu segaris: sebar ke beberapa garis lapangan"
    if re.search(r"leave-one-out error (inf|nan) m", error):
        return "titik tidak konsisten: ada titik yang salah nama atau tidak terlihat (C untuk ulang)"
    m = re.search(r"leave-one-out error ([\d.]+) m exceeds ([\d.]+) m", error)
    if m:
        return f"galat {m.group(1)} m > {m.group(2)} m: periksa titik yang meleset"
    if "reflected" in error:
        return "titik tertukar kiri/kanan atau atas/bawah"
    return error


def calibration_layout(sw: int, sh: int) -> dict:
    """Window regions: header, video pane, sidebar panels and keyframe strip."""
    side_w = int(min(360, max(240, sw * 0.28)))
    top = HEADER_H + 16
    strip = (MARGIN, sh - MARGIN - STRIP_H, sw - 2 * MARGIN, STRIP_H)
    body_h = strip[1] - 16 - top
    sidebar = (sw - MARGIN - side_w, top, side_w, body_h)
    image = (MARGIN, top, sidebar[0] - 16 - MARGIN, body_h)
    ds = (side_w - 32) / 117  # pitch plus a little margin, in pixels per metre
    diagram_h = 36 + round(80 * ds) + 34
    diagram = (sidebar[0], top, side_w, diagram_h)
    loupe = (sidebar[0], top + diagram_h + 12, side_w, 44 + LOUPE + 16)
    keys_y = loupe[1] + loupe[3] + 12
    keys_h = top + body_h - keys_y
    keys = (sidebar[0], keys_y, side_w, keys_h if keys_h >= 120 else 0)
    dc = (sidebar[0] + side_w / 2, top + 36 + 40 * ds + 6)
    return {
        "header": (0, 0, sw, HEADER_H),
        "image": image,
        "sidebar": sidebar,
        "diagram": diagram,
        "loupe": loupe,
        "keys": keys,
        "strip": strip,
        "dc": dc,
        "ds": ds,
    }


def place_labels(markers: dict, active, size_of) -> dict:
    """Where to put each marker's label so labels never cover markers or each other.

    Tries right, left, above and below each marker; the active landmark is
    placed first so it always keeps its label. A label with no free spot is
    omitted (None) rather than drawn over another point.
    """
    taken: list[tuple[int, int, int, int]] = []

    def free(box):
        x, y, w, h = box
        if any(
            x < tx + tw and tx < x + w and y < ty + th and ty < y + h
            for tx, ty, tw, th in taken
        ):
            return False
        return not any(
            x - 6 < mx < x + w + 6 and y - 6 < my < y + h + 6
            for mx, my in markers.values()
        )

    order = sorted(markers, key=lambda n: n != active)
    result = {}
    for n in order:
        mx, my = markers[n]
        w, h = size_of(n)
        options = [
            (mx + 12, my - h // 2),
            (mx - 12 - w, my - h // 2),
            (mx - w // 2, my - 12 - h),
            (mx - w // 2, my + 12),
        ]
        spot = next(
            ((x, y) for x, y in options if free((x - 2, y - 2, w + 4, h + 4))), None
        )
        if spot is not None:
            taken.append((spot[0] - 2, spot[1] - 2, w + 4, h + 4))
        result[n] = spot
    return result


def _point_label(surface, font, text, pos, colour) -> None:
    """Label on a translucent dark pill, readable over grass and adverts."""
    import pygame

    w, h = font.size(text)
    pill = pygame.Surface((w + 10, h + 4), pygame.SRCALPHA)
    pill.fill((*ui.PAPER, 200))
    surface.blit(pill, pos)
    ui.draw_text(surface, font, text, (pos[0] + 5, pos[1] + 2), colour)


def canonical_landmarks(table=LANDMARKS):
    unique = {}
    for name, point in table.items():
        unique.setdefault(point, name)
    return list(unique.values())


class ImageViewport:
    """Invertible letterboxed image transform; pan is expressed in screen pixels."""

    def __init__(self, image_size, rect):
        self.image_size = np.array(image_size, dtype=float)
        self.rect = tuple(rect)
        self.centre = self.image_size / 2
        self.zoom = 1.0

    @property
    def scale(self):
        return (
            min(self.rect[2] / self.image_size[0], self.rect[3] / self.image_size[1])
            * self.zoom
        )

    def to_screen(self, point):
        x, y, w, h = self.rect
        return (
            np.array([x + w / 2, y + h / 2])
            + (np.asarray(point) - self.centre) * self.scale
        )

    def to_image(self, point):
        x, y, w, h = self.rect
        if not (x <= point[0] < x + w and y <= point[1] < y + h):
            return None
        p = (np.asarray(point) - [x + w / 2, y + h / 2]) / self.scale + self.centre
        return tuple(p) if ((p >= 0) & (p < self.image_size)).all() else None

    def zoom_at(self, point, factor):
        before = self.to_image(point)
        if before is None:
            return
        self.zoom = float(np.clip(self.zoom * factor, 1, 8))
        after = self.to_image(point)
        if after is not None:
            self.centre += np.array(before) - after

    def pan(self, dx, dy):
        self.centre -= np.array([dx, dy]) / self.scale


class CalibrationSession:
    def __init__(
        self, info: VideoInfo, every_s: float = 4.0, existing: Calibration | None = None
    ):
        if not np.isfinite(every_s) or every_s <= 0:
            raise ValueError("every_s must be positive")
        self.info = info
        self.calibration = (
            deepcopy(existing)
            if existing
            else Calibration(str(info.path.resolve()), info.fps, 105.0, 68.0, [])
        )
        step = max(1, round(every_s * info.fps))
        frames = sorted(
            set(range(0, info.n_frames, step))
            | ({info.n_frames - 1} if info.n_frames else set())
        )
        if not existing:
            self.calibration.keyframes = [Keyframe(f, {}) for f in frames]
        self.keyframe_frames = sorted(k.frame for k in self.calibration.keyframes)
        self.calibration.keyframes.sort(key=lambda k: k.frame)
        self.current = 0
        self.active_landmark = next(iter(LANDMARKS))
        self._history = []
        self._status_cache = {}

    def select_landmark(self, name: str) -> None:
        if name not in LANDMARKS:
            raise ValueError(f"unknown landmark: {name}")
        self.active_landmark = next(
            n for n in canonical_landmarks() if LANDMARKS[n] == LANDMARKS[name]
        )

    def cycle_landmark(self):
        names = canonical_landmarks()
        self.active_landmark = names[
            (names.index(self.active_landmark) + 1) % len(names)
        ]

    def _remember(self):
        self._history.append(
            (
                self.current,
                deepcopy(self.calibration.keyframes[self.current]),
                self.active_landmark,
            )
        )

    def undo(self):
        if (
            self._history
            and self._history[-1][1].frame == self.keyframe_frames[self.current]
        ):
            _, k, active = self._history.pop()
            self.calibration.keyframes[self.current] = k
            self.active_landmark = active

    def accept_keyframe(self):
        k = self.calibration.keyframes[self.current]
        self._remember()
        k.confirmed = list(k.points)

    def nudge(self, dx, dy):
        k = self.calibration.keyframes[self.current]
        if self.active_landmark in k.points:
            active = self.active_landmark
            self.place(*(np.array(k.points[active]) + [dx, dy]))
            self.active_landmark = active

    def place(self, px: float, py: float) -> None:
        if not self.keyframe_frames or self.active_landmark is None:
            return
        if not np.isfinite([px, py]).all():
            raise ValueError("pixel position must be finite")
        self._remember()
        k = self.calibration.keyframes[self.current]
        points = k.points
        points[self.active_landmark] = (float(px), float(py))
        if k.confirmed is not None and self.active_landmark not in k.confirmed:
            k.confirmed.append(self.active_landmark)
        names = canonical_landmarks()
        start = names.index(self.active_landmark) + 1
        self.active_landmark = next(
            (n for n in names[start:] + names[:start] if n not in points),
            self.active_landmark,
        )

    def remove(self, name: str) -> None:
        if self.keyframe_frames:
            self._remember()
            k = self.calibration.keyframes[self.current]
            k.points.pop(name, None)
            if k.confirmed is not None and name in k.confirmed:
                k.confirmed.remove(name)
        self.active_landmark = name

    def clear_keyframe(self) -> None:
        """Remove every point on the displayed keyframe; Backspace restores them."""
        if not self.keyframe_frames:
            return
        self._remember()
        k = self.calibration.keyframes[self.current]
        k.points = {}
        k.confirmed = []
        self.active_landmark = canonical_landmarks()[0]

    def next_keyframe(self) -> None:
        self.current = min(self.current + 1, max(0, len(self.keyframe_frames) - 1))

    def prev_keyframe(self) -> None:
        self.current = max(0, self.current - 1)

    def add_keyframe(self, frame: int) -> None:
        if not 0 <= frame < self.info.n_frames:
            raise ValueError("keyframe outside video")
        if frame not in self.keyframe_frames:
            self.calibration.keyframes.append(Keyframe(frame, {}))
            self.calibration.keyframes.sort(key=lambda k: k.frame)
            self.keyframe_frames = [k.frame for k in self.calibration.keyframes]
        self.current = self.keyframe_frames.index(frame)

    def remove_keyframe(self, frame: int) -> None:
        if frame not in self.keyframe_frames or len(self.keyframe_frames) <= 1:
            return
        self.calibration.keyframes = [
            k for k in self.calibration.keyframes if k.frame != frame
        ]
        self.keyframe_frames = [k.frame for k in self.calibration.keyframes]
        self.current = min(self.current, len(self.keyframe_frames) - 1)

    def place_on_frame(self, frame: int, px: float, py: float) -> None:
        # A preview click explicitly becomes an edit of the displayed frame.
        self.add_keyframe(frame)
        self.place(px, py)

    def remove_on_frame(self, frame: int, name: str) -> None:
        if self.keyframe_frames and frame == self.keyframe_frames[self.current]:
            self.remove(name)

    def status(self) -> dict:
        result = {}
        table = landmarks(self.calibration.pitch_length, self.calibration.pitch_width)
        for k in self.calibration.keyframes:
            stamp = (
                tuple(k.points.items()),
                None if k.confirmed is None else tuple(k.confirmed),
            )
            if stamp not in self._status_cache:
                points = k.confirmed_points()
                state = (
                    "empty"
                    if not k.points
                    else "pre-placed"
                    if not points
                    else "rejected"
                )
                try:
                    if len(points) < 4:
                        raise CalibrationError(
                            "at least four confirmed landmarks required"
                        )
                    fit = fit_homography(
                        list(points.values()), [table[n] for n in points]
                    )
                    if not np.isnan(fit.residual_m) and fit.residual_m > 3:
                        raise CalibrationError(
                            f"leave-one-out error {fit.residual_m:.2f} m exceeds 3 m"
                        )
                    value = {
                        "n_points": len(points),
                        "residual_m": fit.residual_m,
                        "error": None,
                        "state": "fitted",
                        "H": fit.H,
                    }
                except (CalibrationError, KeyError) as exc:
                    value = {
                        "n_points": len(points),
                        "residual_m": None,
                        "error": str(exc),
                        "state": state,
                        "H": None,
                    }
                self._status_cache[stamp] = value
            result[k.frame] = self._status_cache[stamp]
        return result

    def to_calibration(self) -> Calibration:
        return deepcopy(self.calibration)


def template_lines(length=105.0, width=68.0):
    lines = [
        [
            (-length / 2, -width / 2),
            (length / 2, -width / 2),
            (length / 2, width / 2),
            (-length / 2, width / 2),
            (-length / 2, -width / 2),
        ],
        [(0, -width / 2), (0, width / 2)],
    ]
    angles = np.linspace(0, 2 * np.pi, 100)
    lines.append(np.column_stack((9.15 * np.cos(angles), 9.15 * np.sin(angles))))
    for s in (-1, 1):
        for d, w in ((16.5, 20.16), (5.5, 9.16)):
            lines.append(
                [
                    (s * length / 2, -w),
                    (s * (length / 2 - d), -w),
                    (s * (length / 2 - d), w),
                    (s * length / 2, w),
                ]
            )
    return lines


def preplace(session, reader, previous):
    """Propagate clicks only into an empty next keyframe, with failed flow left empty."""
    old, new = (
        session.calibration.keyframes[previous],
        session.calibration.keyframes[session.current],
    )
    if new.points or len(old.points) < 4 or new.frame <= old.frame:
        return
    points = np.array(list(old.points.values()), dtype=float)
    image = reader.read(old.frame)
    for frame in range(old.frame + 1, new.frame + 1):
        current = reader.read(frame)
        A = camera_motion(image, current)
        if A is None:
            return
        points = project(A, points)
        image = current
    new.points = dict(zip(old.points, map(tuple, points)))
    new.confirmed = []


def run_calibrate(
    video: Path, out: Path, every_s: float = 4.0, max_frames: int | None = None
) -> None:
    with VideoReader(video) as reader:
        _run_calibrate(reader, out, every_s, max_frames)


def _run_calibrate(reader, out, every_s=4.0, max_frames=None, display=0):
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    import pygame

    existing = load_calibration(out) if Path(out).exists() else None
    # CLI windows use absolute source-frame coordinates in calibration files.
    info = reader.info
    if existing:
        existing.keyframes = [
            Keyframe(k.frame - reader.first, k.points, k.confirmed)
            for k in existing.keyframes
            if reader.first <= k.frame < reader.first + info.n_frames
        ]
        if not existing.keyframes:
            existing = None
    session = CalibrationSession(info, every_s, existing)
    if not session.keyframe_frames:
        raise ValueError("nothing to calibrate")
    pygame.display.init()
    pygame.font.init()
    try:
        screen = pygame.display.set_mode((1440, 900), pygame.RESIZABLE, display=display)
        pygame.display.set_caption("pitch-replay · kalibrasi")
        fonts = ui.Fonts()
        clock = pygame.time.Clock()
        table = landmarks(
            session.calibration.pitch_length, session.calibration.pitch_width
        )
        names = canonical_landmarks(table)
        drawn, running = 0, True
        chosen = session.keyframe_frames[0]
        decoded_frame = None
        decoded = None
        view = ImageViewport((info.width, info.height), (12, 70, 978, 550))
        while running and (max_frames is None or drawn < max_frames):
            sw, sh = screen.get_size()
            lay = calibration_layout(sw, sh)
            view.rect = lay["image"]
            dc, ds = lay["dc"], lay["ds"]
            diagram = {
                n: (round(dc[0] + table[n][0] * ds), round(dc[1] + table[n][1] * ds))
                for n in names
            }
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.VIDEORESIZE:
                    screen = pygame.display.set_mode(
                        (max(MIN_W, event.w), max(MIN_H, event.h)), pygame.RESIZABLE
                    )
                elif event.type == pygame.KEYDOWN:
                    key = event.key
                    if key in (pygame.K_s, pygame.K_ESCAPE):
                        _save_session(session, reader, out)
                        if key == pygame.K_ESCAPE:
                            running = False
                    elif key == pygame.K_TAB:
                        session.cycle_landmark()
                    elif key == pygame.K_BACKSPACE:
                        if chosen == session.keyframe_frames[session.current]:
                            session.undo()
                    elif key == pygame.K_c:
                        if chosen == session.keyframe_frames[session.current]:
                            session.clear_keyframe()
                    elif key == pygame.K_RETURN:
                        if chosen == session.keyframe_frames[session.current]:
                            session.accept_keyframe()
                    elif (
                        key
                        in (pygame.K_LEFT, pygame.K_RIGHT, pygame.K_UP, pygame.K_DOWN)
                        and getattr(event, "mod", 0) & pygame.KMOD_SHIFT
                    ):
                        if chosen == session.keyframe_frames[session.current]:
                            session.nudge(
                                -1
                                if key == pygame.K_LEFT
                                else 1
                                if key == pygame.K_RIGHT
                                else 0,
                                -1
                                if key == pygame.K_UP
                                else 1
                                if key == pygame.K_DOWN
                                else 0,
                            )
                    elif key == pygame.K_DELETE:
                        session.remove_keyframe(chosen)
                        chosen = session.keyframe_frames[session.current]
                    elif key == pygame.K_LEFT:
                        session.prev_keyframe()
                        chosen = session.keyframe_frames[session.current]
                    elif key == pygame.K_RIGHT:
                        before = session.current
                        session.next_keyframe()
                        preplace(session, reader, before)
                        chosen = session.keyframe_frames[session.current]
                    elif key == pygame.K_LEFTBRACKET:
                        chosen = max(0, chosen - 1)
                    elif key == pygame.K_RIGHTBRACKET:
                        chosen = min(info.n_frames - 1, chosen + 1)
                    elif key == pygame.K_a:
                        session.add_keyframe(chosen)
                elif event.type == pygame.MOUSEWHEEL:
                    view.zoom_at(pygame.mouse.get_pos(), 1.25**event.y)
                elif (
                    event.type == pygame.MOUSEMOTION
                    and getattr(event, "buttons", (0, 0, 0))[1]
                ):
                    view.pan(*event.rel)
                elif event.type == pygame.MOUSEBUTTONDOWN:
                    if event.button in (4, 5):
                        view.zoom_at(event.pos, 1.25 if event.button == 4 else 0.8)
                    elif event.button == 1:
                        point = view.to_image(event.pos)
                        if point is not None:
                            session.place_on_frame(chosen, *point)
                        elif pygame.Rect(lay["diagram"]).collidepoint(event.pos):
                            name = min(
                                diagram,
                                key=lambda n: np.linalg.norm(
                                    np.array(diagram[n]) - event.pos
                                ),
                            )
                            if np.linalg.norm(np.array(diagram[name]) - event.pos) < 20:
                                session.select_landmark(name)
            k = session.calibration.keyframes[session.current]
            if decoded_frame != chosen:
                decoded = reader.read(chosen).copy()
                decoded_frame = chosen
            statuses = session.status()
            status = statuses[k.frame]
            screen.fill(ui.PAPER)
            f = fonts
            # Header: what is being calibrated, and whether this keyframe fits.
            ui.panel(screen, lay["header"], ui.PANEL)
            ui.rule(screen, 0, lay["header"][3] - 1, sw)
            hy = (lay["header"][3] - f.display_m.get_height()) // 2 + 2
            x = MARGIN + ui.draw_text(screen, f.display_m, "KALIBRASI", (MARGIN, hy))
            ui.draw_text(
                screen,
                f.display_m,
                f"  /  {info.path.name}",
                (x, hy),
                ui.INK_2,
                width=max(0, sw // 2 - x),
            )
            state_label, state_colour = STATE_TEXT[status["state"]]
            if status["state"] == "fitted":
                detail = (
                    "galat tak diketahui (4 titik)"
                    if np.isnan(status["residual_m"])
                    else f"galat {status['residual_m']:.2f} m"
                )
            else:
                detail = status_message(status["error"] or "")
            seconds = (reader.first + chosen) / info.fps
            where = (
                f"keyframe {session.current + 1}/{len(session.keyframe_frames)}"
                f" · frame {reader.first + chosen} · {int(seconds // 60):02d}:{seconds % 60:04.1f}"
            )
            right = sw - MARGIN
            ui.draw_text(
                screen, f.mono, where, (right, hy + 8), ui.INK_2, align="right"
            )
            right -= f.mono.size(where)[0] + ui.SPACE_LG
            status_text = f"{state_label}" + (f" · {detail}" if detail else "")
            room = right - (sw // 2)
            ui.badge(
                screen,
                f.small,
                ui.fit(f.small, status_text, max(40, room - 20)),
                state_colour,
                (right - min(room, f.small.size(status_text)[0] + 14), hy + 9),
            )

            # Video pane with the fitted template and the clicked points.
            image = decoded.copy()
            if chosen == k.frame and status["H"] is not None:
                for line in template_lines(
                    session.calibration.pitch_length, session.calibration.pitch_width
                ):
                    pts = unproject(status["H"], line)
                    if np.isfinite(pts).all():
                        cv2.polylines(
                            image,
                            [np.clip(pts, -100000, 100000).astype("int32")],
                            False,
                            TEMPLATE_BGR,
                            2,
                            cv2.LINE_AA,
                        )
            # Warp only the pane, so high zoom does not allocate a huge surface.
            x, y, w, h = view.rect
            origin = view.to_screen((0, 0)) - [x, y]
            affine = np.array([[view.scale, 0, origin[0]], [0, view.scale, origin[1]]])
            pane = cv2.warpAffine(
                image, affine, (int(w), int(h)), borderValue=PAPER_BGR
            )
            rgb = cv2.cvtColor(pane, cv2.COLOR_BGR2RGB)
            screen.blit(pygame.image.frombuffer(rgb, (int(w), int(h)), "RGB"), (x, y))
            pygame.draw.rect(screen, ui.RULE, view.rect, 1)
            screen.set_clip(pygame.Rect(*view.rect))
            if chosen == k.frame:
                markers = {
                    n: tuple(map(round, view.to_screen(p))) for n, p in k.points.items()
                }
                spots = place_labels(
                    markers,
                    session.active_landmark,
                    lambda n: (
                        f.small.size(landmark_label(n))[0] + 10,
                        f.small.get_height() + 4,
                    ),
                )
                for n, pos in markers.items():
                    confirmed = k.confirmed is None or n in k.confirmed
                    colour = ui.ACCENT if confirmed else PREPLACED
                    if spots[n] is not None:
                        _point_label(
                            screen, f.small, landmark_label(n), spots[n], colour
                        )
                for n, pos in markers.items():
                    confirmed = k.confirmed is None or n in k.confirmed
                    colour = ui.ACCENT if confirmed else PREPLACED
                    pygame.draw.circle(screen, ui.PAPER, pos, 8)
                    pygame.draw.circle(screen, colour, pos, 6, 0 if confirmed else 2)
                    if n == session.active_landmark:
                        pygame.draw.circle(screen, ui.INK, pos, 11, 1)
            else:
                ui.panel(screen, (x + 12, y + 12, w - 24, 34), ui.PANEL)
                ui.draw_text(
                    screen, f.small,
                    f"Pratinjau frame {reader.first + chosen}: klik untuk menambah keyframe di sini, atau ← / → untuk kembali.",
                    (x + 24, y + 20), ui.ACCENT, width=w - 48,
                )  # fmt: skip
            screen.set_clip(None)

            # Sidebar 1: pitch diagram, which landmarks are placed, which is next.
            dx, dy, dw, dh = lay["diagram"]
            ui.panel(screen, lay["diagram"])
            ui.draw_text(screen, f.display_s, "LAPANGAN", (dx + ui.SPACE_MD, dy + 10))
            confirmed_n = len(k.confirmed_points()) if chosen == k.frame else 0
            ui.draw_text(
                screen,
                f.mono,
                f"{confirmed_n} titik ✓ · min 4",
                (dx + dw - ui.SPACE_MD, dy + 14),
                ui.OK if confirmed_n >= 4 else ui.INK_3,
                align="right",
            )
            for line in template_lines():
                pygame.draw.lines(
                    screen,
                    ui.INK_3,
                    False,
                    [(dc[0] + xx * ds, dc[1] + yy * ds) for xx, yy in line],
                    1,
                )
            placed = k.points if chosen == k.frame else {}
            for n, xy in diagram.items():
                if n in placed:
                    confirmed = k.confirmed is None or n in k.confirmed
                    pygame.draw.circle(
                        screen,
                        ui.ACCENT if confirmed else PREPLACED,
                        xy,
                        5,
                        0 if confirmed else 2,
                    )
                else:
                    pygame.draw.circle(screen, ui.INK_2, xy, 3)
                if n == session.active_landmark:
                    pygame.draw.circle(screen, ui.INK, xy, 9, 2)
            ay = dy + dh - 28
            ui.draw_text(screen, f.small, "Aktif:", (dx + ui.SPACE_MD, ay), ui.INK_2)
            ui.draw_text(
                screen,
                f.body_strong,
                landmark_label(session.active_landmark),
                (dx + ui.SPACE_MD + 46, ay - 1),
                ui.INK,
                width=dw - 2 * ui.SPACE_MD - 46,
            )
            ui.draw_text(
                screen,
                f.small,
                "atas = sisi jauh",
                (dx + dw - ui.SPACE_MD, dy + 36),
                ui.INK_3,
                align="right",
            )

            # Sidebar 2: loupe for pixel-accurate clicks.
            lx, ly, lw, lh = lay["loupe"]
            ui.panel(screen, lay["loupe"])
            ui.draw_text(screen, f.display_s, "LUP", (lx + ui.SPACE_MD, ly + 10))
            box = (lx + ui.SPACE_MD, ly + 44, LOUPE, LOUPE)
            pygame.draw.rect(screen, ui.PAPER, box)
            cursor = view.to_image(pygame.mouse.get_pos())
            tx = box[0] + LOUPE + ui.SPACE_MD
            if cursor is not None:
                xx, yy = map(round, cursor)
                crop = cv2.getRectSubPix(decoded, (40, 40), (float(xx), float(yy)))
                loupe = cv2.cvtColor(
                    cv2.resize(crop, (LOUPE, LOUPE), interpolation=cv2.INTER_NEAREST),
                    cv2.COLOR_BGR2RGB,
                )
                screen.blit(
                    pygame.image.frombuffer(loupe, (LOUPE, LOUPE), "RGB"), box[:2]
                )
                c = LOUPE // 2
                pygame.draw.line(
                    screen,
                    ui.ACCENT,
                    (box[0] + c, box[1]),
                    (box[0] + c, box[1] + LOUPE),
                )
                pygame.draw.line(
                    screen,
                    ui.ACCENT,
                    (box[0], box[1] + c),
                    (box[0] + LOUPE, box[1] + c),
                )
                ui.draw_text(screen, f.mono, f"x {xx}", (tx, box[1] + 4), ui.INK)
                ui.draw_text(screen, f.mono, f"y {yy}", (tx, box[1] + 24), ui.INK)
                ui.draw_text(
                    screen,
                    f.small,
                    "Klik untuk memasang",
                    (tx, box[1] + 56),
                    ui.INK_2,
                    width=lx + lw - tx - ui.SPACE_MD,
                )
                ui.draw_text(
                    screen, f.small, "titik aktif.", (tx, box[1] + 74), ui.INK_2
                )
            else:
                ui.draw_text(
                    screen, f.small, "Arahkan kursor", (tx, box[1] + 4), ui.INK_3
                )
                ui.draw_text(screen, f.small, "ke video.", (tx, box[1] + 22), ui.INK_3)
            pygame.draw.rect(screen, ui.RULE, box, 1)

            # Sidebar 3: keyboard legend, as many rows as fit.
            kx, ky, kw, kh = lay["keys"]
            if kh:
                ui.panel(screen, lay["keys"])
                ui.draw_text(screen, f.display_s, "TOMBOL", (kx + ui.SPACE_MD, ky + 10))
                row_y = ky + 44
                key_col = max(f.mono.size(t)[0] for t, _ in KEY_LEGEND) + 12
                for key_text, action in KEY_LEGEND:
                    if row_y + 20 > ky + kh - 8:
                        break
                    kw_text = f.mono.size(key_text)[0] + 12
                    ui.panel(screen, (kx + ui.SPACE_MD, row_y, kw_text, 20), ui.RAISED)
                    ui.draw_text(
                        screen,
                        f.mono,
                        key_text,
                        (kx + ui.SPACE_MD + 6, row_y + 2),
                        ui.INK,
                    )
                    ui.draw_text(
                        screen,
                        f.small,
                        action,
                        (kx + ui.SPACE_MD + key_col + 12, row_y + 2),
                        ui.INK_2,
                        width=kw - key_col - 12 - 2 * ui.SPACE_MD,
                    )
                    row_y += 22

            # Keyframe strip: time and validation state of every anchor.
            sx, sy, sw_, sh_ = lay["strip"]
            n_kf = len(session.keyframe_frames)
            cell = sw_ / n_kf
            for i, anchor in enumerate(session.calibration.keyframes):
                st = statuses[anchor.frame]
                label, colour = STATE_TEXT[st["state"]]
                rect = pygame.Rect(
                    round(sx + i * cell), sy, max(2, round(cell) - 4), sh_
                )
                ui.panel(screen, rect, ui.PANEL)
                pygame.draw.rect(
                    screen,
                    colour,
                    (rect.x, rect.y, rect.w, 4),
                    border_top_left_radius=ui.RADIUS,
                    border_top_right_radius=ui.RADIUS,
                )
                if i == session.current:
                    pygame.draw.rect(
                        screen, ui.ACCENT, rect, 2, border_radius=ui.RADIUS
                    )
                if rect.w > 56:
                    t = (reader.first + anchor.frame) / info.fps
                    ui.draw_text(
                        screen,
                        f.mono,
                        f"{int(t // 60):02d}:{t % 60:04.1f}",
                        (rect.x + 8, rect.y + 12),
                        ui.INK if i == session.current else ui.INK_2,
                    )
                    ui.draw_text(
                        screen,
                        f.small,
                        label,
                        (rect.x + 8, rect.y + 31),
                        colour,
                        width=rect.w - 16,
                    )
            # Preview marker: where the displayed frame sits on the timeline.
            if chosen != k.frame and info.n_frames > 1:
                mx = sx + (chosen / (info.n_frames - 1)) * (sw_ - 4)
                pygame.draw.polygon(
                    screen,
                    ui.ACCENT,
                    [(mx - 5, sy - 8), (mx + 5, sy - 8), (mx, sy - 2)],
                )
            pygame.display.flip()
            drawn += 1
            clock.tick(30)
        _save_session(session, reader, out)
    finally:
        pygame.display.quit()
        pygame.font.quit()


def _save_session(session, reader, out):
    c = session.to_calibration()
    for k in c.keyframes:
        k.frame += reader.first
    if Path(out).exists():
        old = load_calibration(out)
        c.keyframes.extend(
            k
            for k in old.keyframes
            if not reader.first <= k.frame < reader.first + reader.info.n_frames
        )
        c.keyframes.sort(key=lambda k: k.frame)
    save_calibration(c, Path(out))
