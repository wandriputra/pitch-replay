"""Resizable pygame display for the shared renderer."""

import os
from dataclasses import astuple, replace
from pathlib import Path

from .playback import Playback
from .renderer import Renderer, RenderOptions
from .tracking import Clip

VIEWS = ("dashboard", "side", "pitch")


def run_viewer(
    clip: Clip,
    opts: RenderOptions | None = None,
    max_frames: int | None = None,
    display: int = 0,
    video: Path | None = None,
    view: str = "pitch",
) -> None:
    """Interactive replay.

    view: "pitch" (the replay alone), "side" (footage beside the pitch) or
    "dashboard" (footage, pitch and metric cards). V cycles through the views
    this clip supports; footage views need the clip's source video.
    """
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    import pygame

    if view not in VIEWS:
        raise ValueError(f"view must be one of {', '.join(VIEWS)}")
    opts = opts if opts is not None else RenderOptions()
    playback = Playback(clip.meta.n_frames, clip.meta.fps)
    renderer = Renderer(clip)
    composer = None
    from .side_by_side import SideBySide, source_video

    if source_video(clip, video) is not None:
        try:
            composer = SideBySide(clip, renderer, video)
        except (ValueError, RuntimeError):
            composer = None  # footage unusable: views fall back to the pitch
    views = [v for v in VIEWS if v != "side" or composer is not None]
    current = view if view in views else "pitch"
    dashboard = None
    pygame.display.init()
    try:
        screen = pygame.display.set_mode(
            (opts.width, opts.height), pygame.RESIZABLE, display=display
        )
        pygame.display.set_caption("pitch-replay")
        pygame.font.init()
        from .app.ui import Fonts
        from .playback import SPEEDS
        from .transport import BAR_H, Transport

        fonts, transport = Fonts(), Transport()
        hover, dragging = None, False
        clock = pygame.time.Clock()
        drawn = 0
        running = True
        shown, exposed = None, True

        def seek_bar(px):
            sw, sh = screen.get_size()
            x, _, w, _ = transport.layout(sw, sh)["track"]
            fraction = min(1.0, max(0.0, (px - x) / w))
            playback.seek_to(fraction * max(0, playback.n_frames - 1))

        while running and (max_frames is None or drawn < max_frames):
            dt = clock.tick(60) / 1000
            for event in pygame.event.get():
                if event.type in (pygame.WINDOWEXPOSED, pygame.VIDEOEXPOSE):
                    exposed = True
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.VIDEORESIZE:
                    screen = pygame.display.set_mode(
                        (max(1, event.w), max(1, event.h)), pygame.RESIZABLE
                    )
                elif event.type == pygame.MOUSEMOTION:
                    if dragging:
                        seek_bar(event.pos[0])
                    target = transport.hit(event.pos, *screen.get_size())
                    hover = target[0] if target else None
                elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                    dragging = False
                elif (
                    event.type == pygame.MOUSEBUTTONDOWN
                    and event.button == 1
                    and (target := transport.hit(event.pos, *screen.get_size()))
                ):
                    action = target[0]
                    if action == "back":
                        running = False
                    elif action == "play":
                        playback.toggle_pause()
                    elif action in ("rewind", "forward"):
                        playback.seek(-5 if action == "rewind" else 5)
                    elif action == "speed":
                        playback.set_speed(
                            SPEEDS[(SPEEDS.index(playback.speed) + 1) % len(SPEEDS)]
                        )
                    elif action == "seek":
                        dragging = True
                        seek_bar(event.pos[0])
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    px, py = event.pos
                    if py >= opts.height:
                        pass  # the transport bar's empty space
                    elif current == "dashboard":
                        opts.selected_track = dashboard.track_at(
                            playback.frame, px, py, opts
                        )
                    elif current == "side" and px < opts.width // 2:
                        # Footage pane: pick by detection box; empty space clears.
                        opts.selected_track = composer.track_at(
                            playback.frame, px, py, opts
                        )
                    else:
                        left = opts.width // 2 if current == "side" else 0
                        pitch_opts = replace(opts, width=opts.width - left)
                        opts.selected_track = renderer.track_at_px(
                            playback.frame, px - left, py, pitch_opts
                        )
                elif event.type == pygame.KEYDOWN:
                    key = event.key
                    if key == pygame.K_ESCAPE:
                        running = False
                    elif key == pygame.K_SPACE:
                        playback.toggle_pause()
                    elif key in (pygame.K_LEFT, pygame.K_RIGHT):
                        playback.seek(-5 if key == pygame.K_LEFT else 5)
                    elif key == pygame.K_UP:
                        playback.faster()
                    elif key == pygame.K_DOWN:
                        playback.slower()
                    elif key in (pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4):
                        playback.set_speed(
                            {
                                pygame.K_1: 0.5,
                                pygame.K_2: 1,
                                pygame.K_3: 2,
                                pygame.K_4: 4,
                            }[key]
                        )
                    elif key == pygame.K_r:
                        playback.restart()
                    elif key == pygame.K_l:
                        states = ("id", "speed", "off")
                        opts.labels = states[(states.index(opts.label_mode) + 1) % 3]
                    elif key == pygame.K_c:
                        opts.control = not opts.control
                    elif key == pygame.K_d:
                        opts.lines = not opts.lines
                    elif key == pygame.K_t:
                        opts.trails = not opts.trails
                    elif key == pygame.K_h:
                        states = (None, "home", "away")
                        opts.heatmap = states[
                            (states.index(opts.heatmap) + 1) % len(states)
                        ]
                    elif key == pygame.K_s:
                        opts.shape = not opts.shape
                    elif key == pygame.K_i:
                        opts.hud = not opts.hud
                    elif key == pygame.K_v:
                        current = views[(views.index(current) + 1) % len(views)]
            if not running:
                break
            sw, sh = screen.get_size()
            opts.width, opts.height = sw, max(1, sh - BAR_H)  # content above the bar
            opts.playback_speed = playback.speed
            # Redraw only when something visible changed: a paused replay, or
            # a 25 fps clip on a 60 Hz loop, would otherwise re-render the
            # same picture dozens of times a second.
            state = (
                playback.frame,
                playback.paused,
                playback.speed,
                current,
                hover,
                dragging,
                astuple(opts),
            )
            if state == shown and not exposed:
                drawn += 1
                playback.tick(dt)
                continue
            shown, exposed = state, False
            if current == "dashboard" and dashboard is None:
                from .dashboard import Dashboard

                dashboard = Dashboard(clip, renderer, composer)
            if current == "dashboard":
                rgba = dashboard.compose_rgba(playback.frame, opts)
                screen.blit(
                    pygame.image.frombuffer(rgba, (opts.width, opts.height), "RGBX"),
                    (0, 0),
                )
                rgb = None
            elif current == "side":
                rgb = composer.compose(playback.frame, opts)
            else:
                rgb = renderer.frame_image(playback.frame, opts)
            if rgb is not None:
                screen.blit(
                    pygame.image.frombuffer(rgb, (opts.width, opts.height), "RGB"),
                    (0, 0),
                )
            transport.draw(screen, fonts, playback, hover, dragging)
            pygame.display.flip()
            drawn += 1
            playback.tick(dt)
    finally:
        if composer is not None:
            composer.close()
        pygame.display.quit()
