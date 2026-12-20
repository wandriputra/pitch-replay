"""Pygame home menu: open videos and clips, and run a semi-live session.

One window and one loop. The existing viewer and calibration windows are
blocking loops of their own, so the menu closes its window, runs them as a
"pending action", then reopens. Recording (FFmpeg) and extraction (worker
subprocesses on the job queue's thread) keep running meanwhile.
"""

import json
import os
import threading
import time
from pathlib import Path

from . import ui
from .ai_screens import AIScreens
from .aggregate import combine
from .calib import calibration_ready, open_calibration, seed_from_previous
from .jobs import Job, JobQueue, worker_argv
from .media import MediaCache, library_rows
from .library import (
    check_video,
    extract_available,
    video_workspace,
)
from .recorder import (
    Recorder,
    RecorderError,
    grab_screen,
    list_screens,
    recording_supported,
)
from .session import ChunkState, LiveSession, list_sessions

INSTALL_HINT = 'Butuh dependensi extract: uv pip install -e ".[dev,extract]"'
STATE_LABEL = {
    ChunkState.NEEDS_CALIBRATION: ("perlu kalibrasi", ui.ACCENT),
    ChunkState.QUEUED: ("menunggu extract", ui.INK_2),
    ChunkState.EXTRACTING: ("extract", ui.INK),
    ChunkState.READY: ("siap", ui.OK),
    ChunkState.FAILED: ("gagal", ui.DANGER),
    ChunkState.SKIPPED: ("dilewati", ui.INK_3),
}
MAX_ROWS = 6
RAIL_W = 88  # navigation rail on the left of every screen
HEAT_SIZE = (630, 420)  # rendered once per clip, scaled to fit the stats screen
VIDEO_EVERY_S = 4.0  # same keyframe interval as the CLI for opened videos


def _fmt_time(seconds: float) -> str:
    seconds = int(seconds)
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def _pct(v):
    return "–" if v is None else f"{100 * v:.0f}%"


def _metres(v, unit="m"):
    return "–" if v is None else f"{v:.1f} {unit}"


LIVE_ROWS = 12
_NEEDS_ACTION = {ChunkState.NEEDS_CALIBRATION, ChunkState.FAILED, ChunkState.EXTRACTING}


def _visible_chunks(chunks: list, rows: int = LIVE_ROWS) -> list:
    """Chunks that need the operator first, then the newest, in index order."""
    urgent = [c for c in chunks if c.state in _NEEDS_ACTION][:rows]
    others = [c for c in chunks if c.state not in _NEEDS_ACTION]
    room = rows - len(urgent)
    shown = urgent + (others[-room:] if room > 0 else [])
    return sorted(shown, key=lambda c: c.index)


def ui_display_colours(colours: dict) -> dict | None:
    """Readable versions of measured kit colours, or None when unknown."""
    if not colours or not colours.get("home") or not colours.get("away"):
        return None
    from ..colours import display_colours

    return display_colours({"home": colours["home"], "away": colours["away"]})


def stats_rows(data: dict) -> list[tuple[str, str, str]]:
    """(label, home, away) rows for a chunk_stats() or combine() result."""
    share = data.get("possession_share")
    if share is None and "possession_frames" in data:
        frames = data["possession_frames"]
        total = sum(frames.values())
        share = {r: frames[r] / total for r in frames} if total else None
    teams = data["teams"]
    rows = [
        (
            "Penguasaan bola",
            _pct(share and share["home"]),
            _pct(share and share["away"]),
        ),
        ("Umpan (perkiraan)", str(data["passes"]["home"]), str(data["passes"]["away"])),
        ("Sprint", str(data["sprints"]["home"]), str(data["sprints"]["away"])),
    ]
    for label, key, fmt in (
        ("Lebar tim", "mean_width_m", _metres),
        ("Panjang tim", "mean_length_m", _metres),
        ("Luas tim", "mean_area_m2", lambda v: _metres(v, "m²")),
        ("Tinggi garis bertahan", "mean_line_height_m", _metres),
        ("Kontrol ruang", "mean_space_share", _pct),
    ):
        rows.append((label, fmt(teams["home"][key]), fmt(teams["away"][key])))
    return rows


class App(AIScreens):
    def __init__(
        self, root: Path, queue=None, display: int = 0, ai_client_factory=None
    ):
        self.root = Path(root)
        self.queue = queue if queue is not None else JobQueue()
        self.display = display
        self.extract = extract_available()
        self.lock = threading.RLock()
        self.surface = None
        self.fonts = None
        self.buttons: list[ui.Button] = []
        self.screen_name = "home"
        self.pending_action = None
        self.quit_requested = False
        self.message: tuple[str, list[tuple[str, object]]] | None = None
        self.previous_screen = "home"
        self.video: Path | None = None
        self.video_job: dict = {}
        self.session: LiveSession | None = None
        self.recorder = None
        self.submitted: set[str] = set()
        self.combined: dict | None = None
        self.stats_title = ""
        self.stats_data: dict | str | None = None
        self.stats_heat: dict | str | None = None  # role -> RGB array, or a status
        self._stats_request = 0
        self._heat_surfaces: dict = {}
        self.stats_back = "home"
        self.region: dict | None = None
        self._last_refresh = 0.0
        self._ready_cache: dict = {}
        self._mouse = (-1, -1)
        self.stats_folder: Path | None = None
        self.content_surface = None
        self.media = MediaCache()
        self._surfaces: dict = {}  # thumbnail RGB arrays -> pygame surfaces
        self._pressed = None  # rect of the button under a held mouse press
        self._focus: int | None = None  # keyboard focus among focusable buttons
        self._focus_screen = None
        self._init_ai(ai_client_factory)

    # Window ----------------------------------------------------------------
    def open_window(self) -> None:
        import pygame

        pygame.display.init()
        pygame.font.init()
        self.surface = pygame.display.set_mode(
            (1100, 720), pygame.RESIZABLE, display=self.display
        )
        pygame.display.set_caption("pitch-replay")
        self.fonts = ui.Fonts()

    def close_window(self) -> None:
        import pygame

        pygame.display.quit()

    def run_pending(self) -> None:
        action, self.pending_action = self.pending_action, None
        self.close_window()
        try:
            action()
        except Exception as exc:  # show, never crash the menu
            self.show_message(f"Gagal: {' '.join(str(exc).split())}")
        finally:
            self.open_window()
            self.update(force=True)

    def shutdown(self) -> None:
        if self.recorder is not None and self.recorder.running:
            self.recorder.stop()
        with self.lock:
            if self.session is not None:
                self.session.save()
        self.queue.close()

    # Messages --------------------------------------------------------------
    def show_message(self, text: str, choices=None) -> None:
        if self.screen_name != "message":
            self.previous_screen = self.screen_name
        self.message = (text, choices or [("OK", self.close_message)])
        self.screen_name = "message"

    def close_message(self) -> None:
        self.message = None
        self.screen_name = self.previous_screen

    # Navigation ------------------------------------------------------------
    def go_home(self) -> None:
        if self.recorder is not None and self.recorder.running:
            self.show_message("Hentikan rekaman dulu sebelum kembali ke menu utama.")
            return
        with self.lock:
            if self.session is not None:
                self.session.save()
            self.session, self.combined = None, None
        self.screen_name = "home"

    def open_video(self, path: Path) -> None:
        problem = check_video(path)
        if problem:
            self.show_message(problem)
            return
        self.video = Path(path)
        self.screen_name = "video"
        self.update(force=True)

    def open_clip(self, folder: Path) -> None:
        from ..renderer import RenderOptions
        from ..tracking import load_clip
        from ..viewer import run_viewer

        display = self.display
        # Analysis layout: footage, pitch and metric cards, with the layers
        # analysts read first already on (each still toggles with its key).
        opts = RenderOptions(labels="speed", control=True, shape=True)
        self.pending_action = lambda: run_viewer(
            load_clip(folder), opts, display=display, view="dashboard"
        )

    def show_stats(
        self, title: str, folder: Path | None = None, data: dict | None = None
    ):
        if self.screen_name not in ("analysis", "ai_settings"):
            self.stats_back = self.screen_name
        self.stats_title = title
        self.stats_folder = folder if data is None else None
        self.screen_name = "stats"
        self._stats_request += 1
        request = self._stats_request
        self._heat_surfaces = {}
        if data is not None:
            # Combined stats: no single clip to draw positions from.
            self.stats_data, self.stats_heat = data, None
            return
        cached = folder.parent / "stats.json" if folder.name == "tracking" else None
        has_cache = cached is not None and cached.is_file()
        self.stats_data = (
            json.loads(cached.read_text()) if has_cache else "Menghitung statistik…"
        )
        self.stats_heat = "Menyiapkan heatmap…"

        def work():
            from ..renderer import Renderer
            from ..tracking import load_clip
            from .aggregate import chunk_stats

            try:
                clip = load_clip(folder)
                result = self.stats_data if has_cache else chunk_stats(clip)
                renderer = Renderer(clip)
                heat = {
                    r: renderer.heatmap_image(r, *HEAT_SIZE) for r in ("home", "away")
                }
            except Exception as exc:
                result = heat = f"Gagal menghitung statistik: {exc}"
            if (
                request == self._stats_request
            ):  # ignore results for a screen left behind
                self.stats_data, self.stats_heat = result, heat

        threading.Thread(target=work, daemon=True).start()

    def open_session(self, folder: Path) -> None:
        with self.lock:
            self.session = LiveSession.load(folder)
        self.screen_name = "live"
        self.update(force=True)

    # Calibration readiness -------------------------------------------------
    def _ready(self, calibration: Path, video: Path):
        """calibration_ready, recomputed only when the calibration file changes.

        A full validation fits every keyframe and opens the video: far too slow
        to repeat every frame or every second for each queued chunk.
        """
        if not self.extract:
            return False, INSTALL_HINT
        try:
            st = Path(calibration).stat()
            stamp = (st.st_mtime_ns, st.st_size)
        except OSError:
            stamp = None
        key = (str(calibration), str(video))
        cached = self._ready_cache.get(key)
        if cached is not None and cached[0] == stamp:
            return cached[1]
        result = calibration_ready(calibration, video)
        self._ready_cache[key] = (stamp, result)
        return result

    def ask_reset_calibration(self, calibration: Path) -> None:
        """Delete a calibration file after the user confirms."""

        def reset():
            Path(calibration).unlink(missing_ok=True)
            self.close_message()
            self.update(force=True)

        self.show_message(
            "Hapus semua titik kalibrasi untuk video ini? Kamu perlu mengkalibrasi"
            " ulang dari awal. Hasil extract yang sudah ada tidak ikut terhapus.",
            [("Reset", reset), ("Batal", self.close_message)],
        )

    # Single video ----------------------------------------------------------
    def _video_paths(self):
        ws = video_workspace(self.root, self.video)
        return ws, ws / "calibration.json", ws / "tracking", ws / "stats.json"

    def calibrate_video(self) -> None:
        video, (_, calibration, _, _) = self.video, self._video_paths()
        display = self.display
        self.pending_action = lambda: open_calibration(
            video, calibration, VIDEO_EVERY_S, display=display
        )

    def extract_video(self) -> None:
        video, (_, calibration, tracking, stats) = self.video, self._video_paths()
        key = f"video:{video}"
        self.video_job[key] = {"stage": "menunggu", "error": None}

        def progress(stage, i, n):
            self.video_job[key] = {"stage": stage, "error": None}

        def done(code, error):
            self.video_job[key] = (
                {"stage": "selesai", "error": None}
                if code == 0
                else {"stage": "gagal", "error": error or f"exit {code}"}
            )

        self.queue.submit(
            Job(key, worker_argv(video, calibration, tracking, stats), progress, done)
        )

    # Live session ----------------------------------------------------------
    def start_live(self) -> None:
        if not recording_supported():
            self.show_message("Perekaman layar hanya tersedia di macOS.")
            return
        if not self.extract:
            self.show_message(INSTALL_HINT)
            return
        try:
            screens = list_screens()
        except Exception as exc:
            self.show_message(f"FFmpeg tidak bisa membaca daftar layar: {exc}")
            return
        if not screens:
            self.show_message("Tidak ada layar yang bisa direkam.")
            return
        self.region = {"screens": screens, "choice": None, "image": None}
        if len(screens) == 1:
            self.choose_screen(screens[0])
        else:
            self.screen_name = "region"

    def choose_screen(self, screen: tuple[int, int]) -> None:
        import pygame

        device, number = screen
        shot = self.root / "build" / "live" / ".screenshot.png"
        try:
            grab_screen(device, shot)
            image = pygame.image.load(str(shot))
        except (RecorderError, pygame.error, OSError) as exc:
            self.region = None
            self.show_message(str(exc))
            self.previous_screen = "home"
            return
        self.region.update(choice=screen, image=image, drag=None, rect=None)
        displays = pygame.display.get_num_displays()
        self.region["single"] = displays < 2
        if displays >= 2:
            # Keep the menu off the screen being recorded.
            self.display = next(i for i in range(displays) if i != number)
        self.screen_name = "region"

    def _region_view(self):
        """Scale and offset that fit the screenshot under the header."""
        image, (w, h) = self.region["image"], self.surface.get_size()
        top = 70
        iw, ih = image.get_size()
        scale = min((w - 40) / iw, (h - top - 20) / ih)
        return scale, (20, top)

    def confirm_region(self) -> None:
        rect = self.region and self.region.get("rect")
        if not rect:
            return
        scale, (ox, oy) = self._region_view()
        x0, y0, x1, y1 = rect
        x, y = (min(x0, x1) - ox) / scale, (min(y0, y1) - oy) / scale
        w, h = abs(x1 - x0) / scale, abs(y1 - y0) / scale
        iw, ih = self.region["image"].get_size()
        x, y = max(0, int(x)), max(0, int(y))
        w = min(int(w), iw - x) // 2 * 2
        h = min(int(h), ih - y) // 2 * 2
        if w < 160 or h < 90:
            self.show_message("Area terlalu kecil. Seret persegi di atas video siaran.")
            return
        device = self.region["choice"][0]
        session = LiveSession.create(self.root, (x, y, w, h), device)
        session.save()
        recorder = Recorder(session)
        try:
            recorder.start()
        except RecorderError as exc:
            self.show_message(str(exc))
            return
        with self.lock:
            self.session, self.recorder = session, recorder
        self.region = None
        self.screen_name = "live"
        # Reopen so the menu moves to the display that is not being recorded.
        self.close_window()
        self.open_window()

    def stop_recording(self) -> None:
        if self.recorder is not None:
            self.recorder.stop()
        self.update(force=True)

    def calibrate_chunk(self, i: int) -> None:
        s = self.session
        calibration = s.calibration(i)
        if not calibration.exists():
            previous = [j for j in range(i - 1, -1, -1) if s.calibration(j).is_file()]
            if previous:
                seed_from_previous(
                    s.video(i), calibration, s.calibration(previous[0]), s.every_s
                )
        display, every_s, video = self.display, s.every_s, s.video(i)
        self.pending_action = lambda: open_calibration(
            video, calibration, every_s, display=display
        )

    def _chunk_action(self, verb: str, i: int):
        def act():
            with self.lock:
                s = self.session
                if verb == "skip":
                    s.skip(i)
                elif verb == "unskip":
                    s.unskip(i)
                elif verb == "retry":
                    s.retry(i)
                    self.submitted.discard(self._key(s, i))
                s.save()
            self.update(force=True)

        return act

    @staticmethod
    def _key(session: LiveSession, i: int) -> str:
        return f"chunk:{session.folder}:{i}"

    def _session_for(self, folder: Path) -> LiveSession | None:
        """The open session object for this folder, if it is still the open one."""
        s = self.session
        return s if s is not None and s.folder == folder else None

    def _submit_chunk(self, i: int) -> None:
        live = self.session
        folder, key = live.folder, self._key(live, i)

        def progress(stage, done, total):
            with self.lock:
                s = self._session_for(folder)
                if s is not None:
                    c = s.chunk(i)
                    c.state, c.progress = ChunkState.EXTRACTING, stage

        def finished(code, error):
            with self.lock:
                self.submitted.discard(key)
                # The menu may have closed or reopened the session meanwhile;
                # never save a stale copy over newer user actions.
                s = self._session_for(folder)
                current = s is not None
                if not current:
                    try:
                        s = LiveSession.load(folder)
                        s.refresh(self._ready)
                    except (OSError, ValueError, KeyError):
                        return
                c = s.chunk(i)
                if code == 0:
                    c.state, c.progress, c.message = (
                        ChunkState.NEEDS_CALIBRATION,
                        None,
                        None,
                    )
                else:
                    c.state, c.message = ChunkState.FAILED, error or f"exit {code}"
                    c.progress = None
                s.refresh(self._ready)
                s.save()
                if current:
                    self._combine()

        self.submitted.add(key)
        self.queue.submit(
            Job(
                key,
                worker_argv(
                    live.video(i), live.calibration(i), live.tracking(i), live.stats(i)
                ),
                progress,
                finished,
            )
        )

    def _combine(self) -> None:
        s = self.session
        pairs = []
        for c in s.chunks:
            if c.state == ChunkState.READY and s.stats(c.index).is_file():
                try:
                    pairs.append((c.index, json.loads(s.stats(c.index).read_text())))
                except (OSError, ValueError):
                    pass
        self.combined = combine(pairs) if pairs else None

    # Update ----------------------------------------------------------------
    def update(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self._last_refresh < 1.0:
            return
        self._last_refresh = now
        if self.recorder is not None and not self.recorder.running:
            failure = self.recorder.failure()
            self.recorder = None
            if failure:
                self.show_message(
                    "Rekaman berhenti sendiri: "
                    + failure
                    + " Potongan yang sudah selesai tetap tersimpan; mulai sesi baru untuk"
                    " merekam lagi."
                )
        with self.lock:
            s = self.session
            if s is None:
                return
            s.refresh(self._ready)
            for c in s.chunks:
                if (
                    c.state == ChunkState.QUEUED
                    and self._key(s, c.index) not in self.submitted
                ):
                    self._submit_chunk(c.index)
            self._combine()
            s.save()

    # Events ----------------------------------------------------------------
    def handle(self, event) -> None:
        import pygame

        if event.type in (
            pygame.TEXTINPUT,
            pygame.KEYDOWN,
            pygame.MOUSEWHEEL,
        ) and self.handle_ai_event(event):
            return
        if event.type == pygame.QUIT:
            if self.recorder is not None and self.recorder.running:
                self.show_message(
                    "Rekaman masih berjalan. Hentikan rekaman dan keluar?",
                    [
                        ("Stop & keluar", self._stop_and_quit),
                        ("Batal", self.close_message),
                    ],
                )
            else:
                self.quit_requested = True
        elif event.type == pygame.VIDEORESIZE:
            self.surface = pygame.display.set_mode(
                (max(640, event.w), max(480, event.h)), pygame.RESIZABLE
            )
        elif event.type == pygame.DROPFILE:
            self.open_video(Path(event.file))
        elif event.type == pygame.MOUSEMOTION:
            self._mouse = event.pos
            if self.screen_name == "region" and self.region and self.region.get("drag"):
                x0, y0 = self.region["drag"]
                self.region["rect"] = (x0, y0, *event.pos)
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            for button in self.buttons:
                if button.hit(event.pos):
                    self._pressed, self._focus = button.rect, None
                    button.action()
                    return
            if (
                self.screen_name == "region"
                and self.region
                and self.region.get("image")
            ):
                self.region["drag"], self.region["rect"] = event.pos, None
        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1 and self._pressed:
            self._pressed = None
        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            if self.screen_name == "region" and self.region:
                self.region["drag"] = None
        elif event.type == pygame.KEYDOWN and event.key == pygame.K_TAB:
            backwards = getattr(event, "mod", 0) & pygame.KMOD_SHIFT
            step = -1 if backwards else 1
            self._focus = 0 if self._focus is None else self._focus + step
        elif (
            event.type == pygame.KEYDOWN
            and event.key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_SPACE)
            and self.focused_button() is not None
            and self.screen_name != "region"
        ):
            self.focused_button().action()
        elif event.type == pygame.KEYDOWN:
            if self.screen_name == "region":
                if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                    self.confirm_region()
                elif event.key == pygame.K_ESCAPE:
                    self.region = None
                    self.screen_name = "home"
            elif event.key == pygame.K_ESCAPE and self.screen_name in (
                "video",
                "stats",
            ):
                self.screen_name = (
                    "home" if self.screen_name == "video" else self.stats_back
                )

    def _stop_and_quit(self) -> None:
        self.recorder.stop()
        self.quit_requested = True

    # Drawing ---------------------------------------------------------------
    def draw(self, surface) -> None:
        import pygame

        surface.fill(ui.PAPER)
        self.buttons = []
        if self._focus_screen != self.screen_name:
            self._focus, self._focus_screen = None, self.screen_name
        with self.lock:
            if self.screen_name == "region":  # the screenshot uses the whole window
                self.content_surface = surface
                self._draw_region(surface)
            else:
                w, h = surface.get_size()
                content = surface.subsurface(
                    pygame.Rect(RAIL_W, 0, w - RAIL_W, h - ui.STATUS_H)
                )
                self.content_surface = content
                getattr(self, f"_draw_{self.screen_name}")(content)
                for b in self.buttons:  # content coordinates -> window coordinates
                    bx, by, bw, bh = b.rect
                    b.rect = (bx + RAIL_W, by, bw, bh)
                self._draw_rail(surface)
                self._draw_status(surface)
        focused = self.focused_button()
        for b in self.buttons:
            b.draw(
                surface,
                self.fonts.button,
                self._mouse,
                pressed=b.rect == self._pressed,
                focused=b is focused,
            )

    # Shell -------------------------------------------------------------------
    def _rail_items(self):
        return [
            ("Pustaka", "library", lambda: setattr(self, "screen_name", "home"), True,
             self.screen_name in ("home", "video")),
            ("Live", "live", self._nav_live, True, self.screen_name == "live"),
            ("Statistik", "stats", lambda: setattr(self, "screen_name", "stats"),
             self.stats_data is not None, self.screen_name in ("stats", "analysis")),
            ("AI", "ai", self.open_ai_settings, True, self.screen_name == "ai_settings"),
        ]  # fmt: skip

    def _nav_live(self) -> None:
        if self.session is not None:
            self.screen_name = "live"
        else:
            self.start_live()

    def _draw_rail(self, surface) -> None:
        import pygame

        f = self.fonts
        h = surface.get_height() - ui.STATUS_H
        pygame.draw.rect(surface, ui.PANEL, (0, 0, RAIL_W, h))
        pygame.draw.line(surface, ui.RULE, (RAIL_W - 1, 0), (RAIL_W - 1, h))
        ui.icon(surface, "pitch", (RAIL_W // 2, ui.HEADER_H // 2), ui.ACCENT, 20)
        y = ui.HEADER_H + 8
        recording = self.recorder is not None and self.recorder.running
        for label, name, action, enabled, active in self._rail_items():
            rect = (6, y, RAIL_W - 12, 60)
            hover = (
                enabled
                and rect[0] <= self._mouse[0] < rect[0] + rect[2]
                and (rect[1] <= self._mouse[1] < rect[1] + rect[3])
            )
            if active or hover:
                pygame.draw.rect(
                    surface,
                    ui.RAISED if active else ui.PAPER,
                    rect,
                    border_radius=ui.RADIUS,
                )
            if active:
                pygame.draw.rect(
                    surface, ui.ACCENT, (0, y + 10, 3, 40), border_radius=2
                )
            colour = ui.INK if active else ui.INK_2 if enabled else ui.INK_3
            icon_colour = ui.DANGER if name == "live" and recording else colour
            ui.icon(surface, name, (RAIL_W // 2, y + 22), icon_colour)
            text = f.small.render(label, True, colour)
            surface.blit(text, ((RAIL_W - text.get_width()) // 2, y + 38))
            self.buttons.append(ui.Button(rect, f"nav:{label}", action, enabled, "hit"))
            y += 68

    def status_text(self) -> tuple[str, tuple]:
        """What runs in the background, for the status bar."""
        if self.recorder is not None and self.recorder.running:
            seconds = int(self.recorder.elapsed_s)
            return (
                f"REC {seconds // 60:02d}:{seconds % 60:02d} · sesi {self.session.folder.name}",
                ui.DANGER,
            )
        key = self.queue.busy_key
        if key:
            kind, _, rest = key.partition(":")
            name = (
                Path(rest).name
                if kind == "video"
                else f"potongan {rest.rsplit(':', 1)[-1]}"
            )
            waiting = len(self.queue.pending_keys())
            text = f"Extract · {name} · {self.queue.stage or 'mulai'}"
            return text + (f" · {waiting} antre" if waiting else ""), ui.ACCENT
        return "Siap", ui.INK_3

    def _draw_status(self, surface) -> None:
        import pygame

        f = self.fonts
        w, h = surface.get_size()
        top = h - ui.STATUS_H
        pygame.draw.rect(surface, ui.PANEL, (0, top, w, ui.STATUS_H))
        pygame.draw.line(surface, ui.RULE, (0, top), (w, top))
        text, colour = self.status_text()
        ty = top + (ui.STATUS_H - f.small.get_height()) // 2
        ui.dot(surface, colour, (16, top + ui.STATUS_H // 2), 4)
        ui.draw_text(
            surface,
            f.small,
            text,
            (28, ty),
            ui.INK if colour != ui.INK_3 else ui.INK_2,
            width=w // 2,
        )
        right = f"AI: {self.ai_settings.describe()}"
        ui.draw_text(
            surface,
            f.small,
            right,
            (w - 16, ty),
            ui.INK_3,
            align="right",
            width=w // 2 - 40,
        )

    def focused_button(self):
        if self._focus is None:
            return None
        focusable = [
            b for b in self.buttons if b.enabled and b.variant not in ("hit", "row")
        ]
        return focusable[self._focus % len(focusable)] if focusable else None

    def _button(
        self, x, y, label, action, enabled=True, w=None, variant="secondary"
    ) -> int:
        w = w or ui.button_width(self.fonts.button, label)
        self.buttons.append(
            ui.Button((x, y, w, ui.BUTTON_H), label, action, enabled, variant)
        )
        return x + w + ui.SPACE_SM

    def _buttons_right(self, right, y, specs) -> int:
        """Lay out (label, action, enabled, variant) right-aligned; returns left edge."""
        widths = [ui.button_width(self.fonts.button, s[0]) for s in specs]
        x = right - sum(widths) - ui.SPACE_SM * (len(specs) - 1)
        left = x
        for (label, action, enabled, variant), w in zip(specs, widths):
            x = self._button(x, y, label, action, enabled, w, variant)
        return left

    def _frame(self, surface):
        """Content column: (left, width) centred, at most 1040 px wide."""
        w = min(surface.get_width() - 2 * ui.SPACE_XL, 1040)
        return (surface.get_width() - w) // 2, w

    def _header(self, surface, context=None, back=None, action=None, actions=()) -> int:
        """Page title and actions; the brand lives in the navigation rail."""
        f = self.fonts
        ui.panel(surface, (0, 0, surface.get_width(), ui.HEADER_H), ui.PAPER)
        ui.rule(surface, 0, ui.HEADER_H - 1, surface.get_width())
        left, width = self._frame(surface)
        y = (ui.HEADER_H - f.display_m.get_height()) // 2 + 2
        specs = list(actions) + ([action] if action else [])
        if back:
            specs.append(("Kembali", back, True, "quiet"))
        by = (ui.HEADER_H - ui.BUTTON_H) // 2
        actions_left = (
            self._buttons_right(left + width, by, specs) if specs else left + width
        )
        ui.draw_text(
            surface, f.display_m, (context or "Pustaka").upper(), (left, y),
            width=actions_left - left - ui.SPACE_LG,
        )  # fmt: skip
        return ui.HEADER_H + ui.SPACE_LG

    def _section(self, surface, title, x, y, w, count=None) -> int:
        f = self.fonts
        ui.draw_text(surface, f.display_s, title.upper(), (x, y))
        if count is not None:
            ui.draw_text(
                surface, f.mono, str(count), (x + w, y + 4), ui.INK_3, align="right"
            )
        y += f.display_s.get_height() + ui.SPACE_SM
        ui.rule(surface, x, y, w)
        return y + 1

    def _row(self, surface, x, y, w, name, meta, actions, empty=False) -> int:
        f = self.fonts
        ty = y + (ui.ROW_H - f.body.get_height()) // 2
        actions_left = (
            self._buttons_right(x + w, y + (ui.ROW_H - ui.BUTTON_H) // 2, actions)
            if actions
            else x + w
        )
        room = actions_left - x - ui.SPACE_MD
        colour = ui.INK_2 if empty else ui.INK
        used = ui.draw_text(surface, f.body, name, (x, ty), colour, width=room)
        if meta:
            ui.draw_text(
                surface,
                f.mono,
                meta,
                (x + used + ui.SPACE_MD, ty + 2),
                ui.INK_3,
                width=room - used - ui.SPACE_MD,
            )
        ui.rule(surface, x, y + ui.ROW_H, w)
        return y + ui.ROW_H + 1

    def _thumb(self, surface, video, rect) -> None:
        """Video still in rect; a pitch mark while loading or for data-only clips."""
        import pygame

        x, y, w, h = rect
        image = None
        if video is not None:
            _, image = self.media.get(video, (w, h))
        if image is not None:
            key = (id(image), w, h)
            if key not in self._surfaces:
                self._surfaces[key] = pygame.image.frombuffer(
                    image.tobytes(), (w, h), "RGB"
                )
            surface.blit(self._surfaces[key], (x, y))
        else:
            pygame.draw.rect(surface, ui.RAISED, rect)
            ui.icon(surface, "pitch", (x + w // 2, y + h // 2), ui.INK_3, 18)
        pygame.draw.rect(surface, ui.RULE, rect, 1)

    def _open_videos_folder(self) -> None:
        import subprocess
        import sys

        folder = self.root / "videos"
        folder.mkdir(exist_ok=True)
        opener = "open" if sys.platform == "darwin" else "xdg-open"
        try:
            subprocess.Popen([opener, str(folder)])
        except OSError as exc:
            self.show_message(f"Tidak bisa membuka folder: {exc}")

    def _draw_home(self, surface) -> None:
        from datetime import datetime

        f = self.fonts
        start = (
            "Mulai live session",
            self.start_live,
            recording_supported() and self.extract,
            "primary",
        )
        y = self._header(
            surface,
            "Pustaka",
            action=start,
            actions=[("Buka folder videos", self._open_videos_folder, True, "quiet")],
        )
        left, width = self._frame(surface)
        if not self.extract:
            ui.draw_text(surface, f.small, INSTALL_HINT, (left, y), ui.ACCENT)
            y += 28

        rows = library_rows(self.root)
        thumb_w, thumb_h, row_h = 112, 63, 79
        name_x = left + thumb_w + ui.SPACE_MD
        cols = {
            "Nama": name_x,
            "Durasi": left + int(width * 0.40),
            "Format": left + int(width * 0.48),
            "Status": left + int(width * 0.62),
        }
        for label, cx in cols.items():
            ui.draw_text(surface, f.small, label, (cx, y), ui.INK_3)
        ui.draw_text(
            surface,
            f.mono,
            f"{len(rows)} item",
            (left + width, y),
            ui.INK_3,
            align="right",
        )
        y += f.small.get_height() + ui.SPACE_SM
        ui.rule(surface, left, y, width)
        list_bottom = surface.get_height() - 140
        if not rows:
            ui.draw_text(
                surface, f.body, "Belum ada video. Seret file video ke jendela ini, atau taruh di folder videos/.",
                (left, y + 24), ui.INK_2, width=width,
            )  # fmt: skip
            y += 72
        for row in rows:
            if y + row_h > list_bottom:
                ui.draw_text(
                    surface,
                    f.small,
                    "Perbesar jendela untuk melihat item lain.",
                    (left, y + 8),
                    ui.INK_3,
                )
                y += 28
                break
            video, tracking = row["video"], row["tracking"]
            has_clip = (tracking / "match.json").is_file()
            info = self.media.get(video)[0] if video is not None else None
            self._thumb(surface, video, (left, y + 8, thumb_w, thumb_h))
            ty = y + 12
            ui.draw_text(
                surface,
                f.body_strong,
                row["name"],
                (name_x, ty),
                ui.INK,
                width=cols["Durasi"] - name_x - 12,
            )
            stamp = datetime.fromtimestamp(row["modified"]).strftime("%d %b %Y · %H:%M")
            ui.draw_text(surface, f.small, stamp, (name_x, ty + 24), ui.INK_3)
            if info:
                ui.draw_text(
                    surface,
                    f.mono,
                    ui.duration(info["duration_s"]),
                    (cols["Durasi"], ty + 2),
                    ui.INK,
                )
                fmt_w = cols["Status"] - cols["Format"] - 8
                resolution = f"{info['width']}×{info['height']}"
                ui.draw_text(
                    surface,
                    f.mono,
                    resolution,
                    (cols["Format"], ty + 2),
                    ui.INK_2,
                    width=fmt_w,
                )
                detail = f"{info['fps']:g} fps · {ui.file_size(info['bytes'])}"
                ui.draw_text(
                    surface,
                    f.small,
                    detail,
                    (cols["Format"], ty + 24),
                    ui.INK_3,
                    width=fmt_w,
                )
            elif video is None:
                ui.draw_text(
                    surface,
                    f.small,
                    "data tracking",
                    (cols["Format"], ty + 2),
                    ui.INK_3,
                )
            cx = cols["Status"]
            if video is not None:
                job = self.video_job.get(f"video:{video}")
                calibrated = (
                    self._ready(row["calibration"], video)[0] if self.extract else False
                )
                cal_text, cal_colour = (
                    ("Terkalibrasi", ui.OK) if calibrated
                    else ("Kalibrasi perlu", ui.ACCENT) if row["calibration"].is_file()
                    else ("Belum dikalibrasi", ui.INK_3)
                )  # fmt: skip
                cx += ui.chip(surface, f.small, cal_text, cal_colour, (cx, ty)) + 6
                if job and job["stage"] not in ("selesai", "gagal"):
                    ui.chip(surface, f.small, "Extract berjalan", ui.ACCENT, (cx, ty))
                elif has_clip:
                    ui.chip(surface, f.small, "Hasil siap", ui.OK, (cx, ty))
            else:
                ui.chip(surface, f.small, "Hasil siap", ui.OK, (cx, ty))
            actions = []
            if video is not None:
                actions.append(
                    ("Buka", lambda v=video: self.open_video(v), True, "secondary")
                )
            if has_clip:
                title = row["name"]
                actions += [
                    ("Lihat", lambda c=tracking: self.open_clip(c), True, "secondary"),
                    (
                        "Statistik",
                        lambda c=tracking, n=title: self.show_stats(n, c),
                        True,
                        "quiet",
                    ),
                ]
            self._buttons_right(left + width, ty + 28, actions)
            y += row_h
            ui.rule(surface, left, y, width)

        sessions = list_sessions(self.root)
        sy = max(y + ui.SPACE_LG, list_bottom)
        ui.draw_text(surface, f.display_s, "SESI LIVE", (left, sy))
        ui.draw_text(
            surface,
            f.mono,
            str(len(sessions)),
            (left + width, sy + 4),
            ui.INK_3,
            align="right",
        )
        sy += f.display_s.get_height() + 6
        ui.rule(surface, left, sy, width)
        if not sessions:
            ui.draw_text(
                surface,
                f.small,
                "Belum ada sesi. Mulai dari tombol Mulai live session.",
                (left, sy + 10),
                ui.INK_3,
            )
            return
        x = left
        for folder in sessions[:4]:
            w = ui.button_width(f.button, folder.name)
            if x + w > left + width:
                break
            x = self._button(
                x, sy + 10, folder.name, lambda p=folder: self.open_session(p)
            )

    def _step(self, surface, rect, number, title, status, colour, buttons):
        f = self.fonts
        x, y, w, h = rect
        ui.panel(surface, rect)
        ui.draw_text(
            surface, f.mono, number, (x + ui.SPACE_MD, y + ui.SPACE_MD + 4), ui.INK_3
        )
        ui.draw_text(
            surface, f.display_s, title.upper(), (x + ui.SPACE_MD + 28, y + ui.SPACE_MD)
        )
        ty = y + ui.SPACE_MD + f.display_s.get_height() + ui.SPACE_SM
        for line in ui.wrap(f.small, status, w - 2 * ui.SPACE_MD)[:3]:
            ui.draw_text(surface, f.small, line, (x + ui.SPACE_MD, ty), colour)
            ty += f.small.get_height() + 2
        bx = x + ui.SPACE_MD
        for label, action, enabled, variant in buttons:
            bx = self._button(
                bx,
                y + h - ui.SPACE_MD - ui.BUTTON_H,
                label,
                action,
                enabled,
                variant=variant,
            )

    def _draw_video(self, surface) -> None:
        import pygame

        f = self.fonts
        y = self._header(
            surface, self.video.name, back=lambda: setattr(self, "screen_name", "home")
        )
        left, width = self._frame(surface)
        ws, calibration, tracking, _ = self._video_paths()
        # Preview and technical details side by side.
        pw = min(520, int(width * 0.5))
        ph = pw * 9 // 16
        self._thumb(surface, self.video, (left, y, pw, ph))
        info = self.media.get(self.video)[0]
        ix = left + pw + ui.SPACE_XL
        iw = left + width - ix
        details = [
            ("Durasi", ui.duration(info["duration_s"]) if info else "–"),
            ("Frame rate", f"{info['fps']:g} fps" if info else "–"),
            ("Resolusi", f"{info['width']} × {info['height']}" if info else "–"),
            ("Jumlah frame", f"{info['frames']:,}".replace(",", ".") if info else "–"),
            ("Ukuran file", ui.file_size(info["bytes"]) if info else "–"),
            ("Hasil disimpan di", str(ws)),
        ]
        dy = y
        for label, value in details:
            ui.draw_text(surface, f.small, label, (ix, dy + 2), ui.INK_3)
            ui.draw_text(surface, f.mono, value, (ix + 140, dy), ui.INK, width=iw - 140)
            dy += 30
            pygame.draw.line(surface, ui.RULE, (ix, dy - 6), (ix + iw, dy - 6))
        y += ph + ui.SPACE_LG

        ready, reason = self._ready(calibration, self.video)
        job = self.video_job.get(f"video:{self.video}")
        has_clip = (tracking / "match.json").is_file()
        busy = bool(job) and job["stage"] not in ("selesai", "gagal")
        gap = ui.SPACE_MD
        cw, ch = (width - 2 * gap) // 3, 150

        self._step(
            surface, (left, y, cw, ch), "1", "Kalibrasi",
            "Siap untuk extract." if ready else (reason or ""),
            ui.OK if ready else ui.ACCENT,
            [
                ("Kalibrasi", self.calibrate_video, self.extract, "secondary" if ready else "primary"),
                ("Reset kalibrasi", lambda: self.ask_reset_calibration(calibration), calibration.is_file() and not busy, "danger"),
            ],
        )  # fmt: skip
        if job:
            status = f"{job['stage']}" + (f" — {job['error']}" if job["error"] else "")
            colour = (
                ui.DANGER
                if job["error"]
                else ui.OK
                if job["stage"] == "selesai"
                else ui.ACCENT
            )
        else:
            status, colour = (
                "Deteksi pemain dan bola, lalu tracking. Sekitar 3× durasi video.",
                ui.INK_2,
            )
        self._step(
            surface, (left + cw + gap, y, cw, ch), "2", "Extract", status, colour,
            [("Extract", self.extract_video, ready and not busy, "primary" if ready and not has_clip else "secondary")],
        )  # fmt: skip
        self._step(
            surface, (left + 2 * (cw + gap), y, cw, ch), "3", "Hasil",
            "Replay dan statistik tim siap dibuka." if has_clip else "Belum ada hasil.",
            ui.OK if has_clip else ui.INK_2,
            [
                ("Lihat", lambda: self.open_clip(tracking), has_clip and not busy, "primary" if has_clip else "secondary"),
                ("Statistik", lambda: self.show_stats(self.video.name, tracking), has_clip and not busy, "secondary"),
            ],
        )  # fmt: skip

    def _draw_live(self, surface) -> None:
        f = self.fonts
        s = self.session
        y = self._header(surface, f"Live {s.folder.name}", back=self.go_home)
        left, width = self._frame(surface)
        recording = self.recorder is not None and self.recorder.running

        ui.panel(surface, (left, y, width, 64))
        if recording:
            ui.dot(surface, ui.DANGER, (left + ui.SPACE_LG, y + 32), 7)
            ui.draw_text(
                surface,
                f.mono_l,
                _fmt_time(self.recorder.elapsed_s),
                (left + 44, y + 16),
                ui.INK,
            )
            self._buttons_right(
                left + width - ui.SPACE_MD,
                y + 17,
                [("Stop", self.stop_recording, True, "danger")],
            )
        else:
            ui.draw_text(
                surface,
                f.body_strong,
                "Tidak merekam",
                (left + ui.SPACE_LG, y + 22),
                ui.INK_2,
            )
        meta = f"potongan {s.chunk_s / 60:g} menit · keyframe tiap {s.every_s:g} dtk · area {s.crop[2]}×{s.crop[3]}"
        ui.draw_text(
            surface,
            f.mono,
            meta,
            (left + 190, y + 25),
            ui.INK_3,
            width=width - 190 - 120,
        )
        y += 64 + ui.SPACE_LG

        cols = {
            "#": left,
            "Waktu": left + 48,
            "Status": left + 190,
            "Catatan": left + 370,
        }
        for name, cx in cols.items():
            ui.draw_text(surface, f.small, name, (cx, y), ui.INK_3)
        y += f.small.get_height() + ui.SPACE_SM
        ui.rule(surface, left, y, width)
        y += 1
        rows = _visible_chunks(s.chunks)
        for c in rows:
            ty = y + (ui.ROW_H - f.body.get_height()) // 2
            start = c.index * s.chunk_s
            ui.draw_text(
                surface, f.mono, f"{c.index + 1:02d}", (cols["#"], ty + 2), ui.INK_2
            )
            ui.draw_text(
                surface,
                f.mono,
                f"{_fmt_time(start)}–{_fmt_time(start + s.chunk_s)}",
                (cols["Waktu"], ty + 2),
                ui.INK,
            )
            text, colour = STATE_LABEL[c.state]
            if c.state == ChunkState.EXTRACTING and c.progress:
                text = f"extract · {c.progress}"
            ui.badge(surface, f.small, text, colour, (cols["Status"], ty + 1))
            actions = self._chunk_buttons(c)
            by = y + (ui.ROW_H - ui.BUTTON_H) // 2
            actions_left = (
                self._buttons_right(left + width, by, actions)
                if actions
                else left + width
            )
            if c.message and c.state in (
                ChunkState.NEEDS_CALIBRATION,
                ChunkState.FAILED,
            ):
                ui.draw_text(surface, f.small, c.message, (cols["Catatan"], ty + 1), ui.INK_2,
                             width=actions_left - cols["Catatan"] - ui.SPACE_MD)  # fmt: skip
            ui.rule(surface, left, y + ui.ROW_H, width)
            y += ui.ROW_H + 1
        if recording:
            ty = y + (ui.ROW_H - f.body.get_height()) // 2
            i = len(s.completed_indices())
            ui.draw_text(surface, f.mono, f"{i + 1:02d}", (cols["#"], ty + 2), ui.INK_2)
            ui.draw_text(
                surface,
                f.mono,
                f"{_fmt_time(i * s.chunk_s)}–",
                (cols["Waktu"], ty + 2),
                ui.INK,
            )
            ui.badge(surface, f.small, "merekam", ui.DANGER, (cols["Status"], ty + 1))
            ui.rule(surface, left, y + ui.ROW_H, width)
            y += ui.ROW_H + 1
        if not rows and not recording:
            ui.draw_text(
                surface,
                f.small,
                "Belum ada potongan yang selesai direkam.",
                (left, y + 14),
                ui.INK_2,
            )
            y += ui.ROW_H
        hidden = len(s.chunks) - len(rows)
        if hidden:
            ui.draw_text(
                surface,
                f.small,
                f"{hidden} potongan lain disembunyikan (sudah siap atau dilewati).",
                (left, y + ui.SPACE_SM),
                ui.INK_3,
            )
            y += 28

        y += ui.SPACE_LG
        c = self.combined
        if c and c["possession_share"] and c["colours"]:
            ui.panel(surface, (left, y, width, 92))
            ui.draw_text(
                surface, f.display_s, "GABUNGAN", (left + ui.SPACE_MD, y + ui.SPACE_MD)
            )
            note = f"{len(c['included'])} potongan"
            if c["excluded"]:
                note += f" · {len(c['excluded'])} tidak dapat dicocokkan"
            ui.draw_text(
                surface, f.mono, note, (left + 130, y + ui.SPACE_MD + 4), ui.INK_3
            )
            share = c["possession_share"]
            bar_w = width - 2 * ui.SPACE_MD - 230
            bx, by = left + ui.SPACE_MD, y + 54
            ui.draw_text(surface, f.mono, _pct(share["home"]), (bx, by - 2), ui.INK)
            ui.share_bar(
                surface,
                (bx + 52, by, bar_w - 104, 14),
                share["home"],
                c["colours"]["home"],
                c["colours"]["away"],
            )
            ui.draw_text(
                surface,
                f.mono,
                _pct(share["away"]),
                (bx + bar_w, by - 2),
                ui.INK,
                align="right",
            )
            self._buttons_right(
                left + width - ui.SPACE_MD,
                y + 46,
                [
                    (
                        "Statistik gabungan",
                        lambda: self.show_stats("Gabungan", data=self.combined),
                        True,
                        "secondary",
                    )
                ],
            )
        elif s.chunks or recording:
            ui.draw_text(
                surface,
                f.small,
                "Statistik gabungan muncul setelah potongan pertama siap.",
                (left, y),
                ui.INK_3,
            )

    def _chunk_buttons(self, c) -> list:
        s = self.session
        i = c.index
        has_calibration = s.calibration(i).is_file()
        reset = (
            "Reset kalibrasi",
            lambda: self.ask_reset_calibration(s.calibration(i)),
            has_calibration,
            "danger",
        )
        if c.state == ChunkState.NEEDS_CALIBRATION:
            return [
                ("Kalibrasi", lambda: self.calibrate_chunk(i), self.extract, "primary"),
                ("Lewati", self._chunk_action("skip", i), True, "quiet"),
                *([reset] if has_calibration else []),
            ]
        if c.state == ChunkState.SKIPPED:
            return [("Batal lewati", self._chunk_action("unskip", i), True, "quiet")]
        if c.state == ChunkState.READY:
            return [
                ("Lihat", lambda: self.open_clip(s.tracking(i)), True, "secondary"),
                (
                    "Statistik",
                    lambda: self.show_stats(f"Potongan {i + 1:02d}", s.tracking(i)),
                    True,
                    "quiet",
                ),
            ]
        if c.state == ChunkState.FAILED:
            return [
                ("Coba lagi", self._chunk_action("retry", i), True, "secondary"),
                *([reset] if has_calibration else []),
            ]
        return []

    def _draw_region(self, surface) -> None:
        f = self.fonts
        r = self.region
        if r is None:
            self.screen_name = "home"
            return self._draw_home(surface)
        if r.get("image") is None:
            y = self._header(surface, "Pilih layar", back=self.go_home)
            left, _ = self._frame(surface)
            ui.draw_text(
                surface, f.body, "Layar mana yang menampilkan siaran?", (left, y)
            )
            x = left
            for screen in r["screens"]:
                x = self._button(
                    x,
                    y + 36,
                    f"Layar {screen[1] + 1}",
                    lambda sc=screen: self.choose_screen(sc),
                    variant="secondary",
                )
            return
        import pygame

        scale, (ox, oy) = self._region_view()
        image = r["image"]
        shown = pygame.transform.smoothscale(
            image, (int(image.get_width() * scale), int(image.get_height() * scale))
        )
        surface.blit(shown, (ox, oy))
        ui.panel(surface, (0, 0, surface.get_width(), 60))
        ui.draw_text(
            surface,
            f.body_strong,
            "Seret persegi di atas video siaran, lalu tekan Enter",
            (20, 10),
        )
        hint = "Esc untuk batal"
        if r.get("single"):
            hint += " · Hanya satu layar: jendela aplikasi yang menutupi area ini ikut terekam."
        ui.draw_text(
            surface, f.small, hint, (20, 34), ui.ACCENT if r.get("single") else ui.INK_2
        )
        if r.get("rect"):
            x0, y0, x1, y1 = r["rect"]
            rect = (min(x0, x1), min(y0, y1), abs(x1 - x0), abs(y1 - y0))
            pygame.draw.rect(surface, ui.ACCENT, rect, 2)
            size = f"{round(rect[2] / scale)}×{round(rect[3] / scale)}"
            label = f.mono.render(size, True, ui.ACCENT_INK)
            pygame.draw.rect(
                surface, ui.ACCENT, (rect[0], rect[1] - 20, label.get_width() + 8, 20)
            )
            surface.blit(label, (rect[0] + 4, rect[1] - 19))

    def _draw_stats(self, surface) -> None:
        f = self.fonts
        ready = self.stats_folder is not None  # analysis loads its own data
        y = self._header(
            surface,
            f"Statistik · {self.stats_title}",
            back=lambda: setattr(self, "screen_name", self.stats_back),
            actions=[
                ("Pengaturan AI", self.open_ai_settings, True, "quiet"),
                ("Analisis AI", self.open_analysis, ready, "primary"),
            ],
        )
        left, width = self._frame(surface)
        data = self.stats_data
        if isinstance(data, str) or data is None:
            ui.draw_text(surface, f.body, data or "", (left, y), ui.INK_2)
            return
        colours = data.get("colours") or {}
        y = self._kpi_strip(surface, data, colours, left, y, width)
        heat = self.stats_heat
        top = y
        table_w = (
            min(width, 720) if heat is None else min(520, (width - ui.SPACE_XL) // 2)
        )
        c_home, c_away = left + table_w - 170, left + table_w
        for cx, role, name in ((c_home, "home", "Kandang"), (c_away, "away", "Tamu")):
            w = ui.draw_text(surface, f.small, name, (cx, y), ui.INK_2, align="right")
            if colours.get(role):
                ui.swatch(surface, colours[role], (cx - w - 20, y + 3, 12, 12))
        y += f.small.get_height() + ui.SPACE_SM
        ui.rule(surface, left, y, table_w)
        for label, home_v, away_v in stats_rows(data):
            ui.draw_text(surface, f.body, label, (left, y + 10))
            ui.draw_text(
                surface, f.mono, home_v, (c_home, y + 12), ui.INK, align="right"
            )
            ui.draw_text(
                surface, f.mono, away_v, (c_away, y + 12), ui.INK, align="right"
            )
            y += 40
            ui.rule(surface, left, y, table_w)
        y += ui.SPACE_LG
        notes = [
            "Hanya pemain yang terlihat di layar. Umpan dan penguasaan bola adalah perkiraan kasar.",
            "Kandang/tamu ditentukan dari posisi di awal klip, bukan nama klub.",
        ]
        if data.get("excluded"):
            notes.append(
                "Tidak dihitung (warna tim tidak cocok): potongan "
                + ", ".join(f"{i + 1:02d}" for i in data["excluded"])
            )
        for note in notes:
            for line in ui.wrap(f.small, note, table_w)[:2]:
                ui.draw_text(surface, f.small, line, (left, y), ui.INK_3)
                y += 20
            y += 2
        if heat is not None:
            hx = left + table_w + ui.SPACE_XL
            self._draw_heatmaps(
                surface,
                (hx, top, left + width - hx, surface.get_height() - top - ui.SPACE_LG),
                heat,
                colours,
            )

    def _kpi_strip(self, surface, data, colours, left, y, width) -> int:
        """Key figures first: possession (with a bar), passes, sprints, space."""

        f = self.fonts
        rows = {label: (h, a) for label, h, a in stats_rows(data)}
        tiles = [
            ("PENGUASAAN BOLA", rows["Penguasaan bola"]),
            ("UMPAN (PERKIRAAN)", rows["Umpan (perkiraan)"]),
            ("SPRINT", rows["Sprint"]),
            ("KONTROL RUANG", rows["Kontrol ruang"]),
        ]
        gap = ui.SPACE_MD
        tw, th = (width - 3 * gap) // 4, 84
        display_cols = ui_display_colours(colours)
        for i, (label, (home_v, away_v)) in enumerate(tiles):
            x = left + i * (tw + gap)
            ui.panel(surface, (x, y, tw, th))
            ui.draw_text(surface, f.small, label, (x + 14, y + 10), ui.INK_3)
            vy = y + 34
            hx = x + 14
            if display_cols:
                ui.swatch(surface, display_cols["home"], (hx, vy + 7, 10, 10))
                hx += 16
            ui.draw_text(surface, f.mono_l, home_v, (hx, vy - 4), ui.INK)
            ui.draw_text(
                surface,
                f.mono_l,
                away_v,
                (x + tw - 14, vy - 4),
                ui.INK_2,
                align="right",
            )
            if display_cols:
                ui.swatch(
                    surface,
                    display_cols["away"],
                    (x + tw - 14 - f.mono_l.size(away_v)[0] - 16, vy + 7, 10, 10),
                )
            if label == "PENGUASAAN BOLA" and display_cols and home_v.endswith("%"):
                share = float(home_v[:-1]) / 100
                bar = (x + 14, y + th - 14, tw - 28, 5)
                ui.share_bar(
                    surface, bar, share, display_cols["home"], display_cols["away"]
                )
        return y + th + ui.SPACE_LG

    def _draw_heatmaps(self, surface, rect, heat, colours) -> None:
        """One panel per team: where its visible players were over the clip."""
        import pygame

        f = self.fonts
        x, y, w, h = rect
        if isinstance(heat, str):
            ui.draw_text(surface, f.body, heat, (x, y), ui.INK_2, width=w)
            return
        title_h = f.small.get_height() + ui.SPACE_SM
        each_h = (h - ui.SPACE_MD) // 2
        img_h = min(each_h - title_h, round(w * HEAT_SIZE[1] / HEAT_SIZE[0]))
        img_w = round(img_h * HEAT_SIZE[0] / HEAT_SIZE[1])
        for i, (role, name) in enumerate((("home", "Kandang"), ("away", "Tamu"))):
            py = y + i * (each_h + ui.SPACE_MD)
            tx = x
            if colours.get(role):
                ui.swatch(surface, colours[role], (x, py + 3, 12, 12))
                tx += 20
            tx += ui.draw_text(surface, f.body_strong, name, (tx, py))
            ui.draw_text(
                surface,
                f.small,
                "  ·  sebaran posisi sepanjang klip",
                (tx, py + 1),
                ui.INK_3,
            )
            key = (role, img_w, img_h)
            if key not in self._heat_surfaces:
                image = heat[role]
                raw = pygame.image.frombuffer(
                    image.tobytes(), (image.shape[1], image.shape[0]), "RGB"
                )
                self._heat_surfaces[key] = pygame.transform.smoothscale(
                    raw, (img_w, img_h)
                )
            surface.blit(self._heat_surfaces[key], (x, py + title_h))
            pygame.draw.rect(surface, ui.RULE, (x, py + title_h, img_w, img_h), 1)

    def _draw_message(self, surface) -> None:
        f = self.fonts
        text, choices = self.message
        w = min(surface.get_width() - 2 * ui.SPACE_XL, 620)
        lines = ui.wrap(f.body, text, w - 2 * ui.SPACE_LG)
        h = (
            2 * ui.SPACE_LG
            + len(lines) * (f.body.get_height() + 4)
            + ui.SPACE_LG
            + ui.BUTTON_H
        )
        x, y = (
            (surface.get_width() - w) // 2,
            max(ui.SPACE_XL, (surface.get_height() - h) // 3),
        )
        ui.panel(surface, (x, y, w, h))
        ty = y + ui.SPACE_LG
        for line in lines:
            ui.draw_text(surface, f.body, line, (x + ui.SPACE_LG, ty))
            ty += f.body.get_height() + 4
        destructive = {"Reset", "Stop & keluar"}
        specs = [
            (
                label,
                action,
                True,
                "danger"
                if label in destructive
                else "primary"
                if n == 0
                else "secondary",
            )
            for n, (label, action) in enumerate(choices)
        ]
        self._buttons_right(
            x + w - ui.SPACE_LG, y + h - ui.SPACE_LG - ui.BUTTON_H, specs
        )


def run_home(root: Path, max_frames: int | None = None) -> None:
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    import pygame

    app = App(root)
    app.open_window()
    clock = pygame.time.Clock()
    frames = 0
    try:
        while not app.quit_requested and (max_frames is None or frames < max_frames):
            for event in pygame.event.get():
                app.handle(event)
            if app.pending_action is not None:
                app.run_pending()
                continue
            try:
                app.update()
                app.draw(app.surface)
            except Exception as exc:
                # Keep recording and the queue alive; show the error instead.
                if app.screen_name == "message":
                    raise
                app.show_message(f"Terjadi kesalahan: {exc!r}")
                app.previous_screen = "home"
                continue
            pygame.display.flip()
            frames += 1
            clock.tick(30)
    finally:
        app.shutdown()
        pygame.display.quit()
        pygame.font.quit()
