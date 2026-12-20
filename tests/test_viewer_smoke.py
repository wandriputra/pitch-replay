from pitch_replay.renderer import RenderOptions
from pitch_replay.synthetic import synthetic_clip
from pitch_replay.viewer import run_viewer


def test_viewer_smoke(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    run_viewer(synthetic_clip(1.0), max_frames=5)


def test_keyboard_mouse_and_resize(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    import pygame

    opts = RenderOptions(width=640, height=360)
    events = [
        pygame.event.Event(pygame.KEYDOWN, key=k)
        for k in (
            pygame.K_SPACE,
            pygame.K_RIGHT,
            pygame.K_LEFT,
            pygame.K_UP,
            pygame.K_DOWN,
            pygame.K_1,
            pygame.K_2,
            pygame.K_3,
            pygame.K_4,
            pygame.K_r,
            pygame.K_l,
            pygame.K_c,
            pygame.K_d,
            pygame.K_t,
            pygame.K_h,
            pygame.K_s,
            pygame.K_i,
        )
    ]
    events += [
        pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(0, 0)),
        pygame.event.Event(pygame.VIDEORESIZE, w=800, h=450),
    ]
    monkeypatch.setattr(pygame.event, "get", lambda: events)
    run_viewer(synthetic_clip(1), opts, max_frames=1)
    from pitch_replay.transport import BAR_H

    # The replay fills the window above the playback controls.
    assert (opts.width, opts.height) == (800, 450 - BAR_H)
    assert (
        opts.labels == "speed"
        and opts.control
        and opts.lines
        and opts.trails
        and opts.shape
        and not opts.hud
    )
    assert opts.heatmap == "home" and opts.selected_track is None
    assert not pygame.display.get_init()


def test_viewer_redraws_only_when_something_changes(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    import pygame

    from pitch_replay import renderer as renderer_module

    calls = []
    original = renderer_module.Renderer.frame_image

    def counted(self, frame, opts):
        calls.append(frame)
        return original(self, frame, opts)

    monkeypatch.setattr(renderer_module.Renderer, "frame_image", counted)
    space = pygame.event.Event(pygame.KEYDOWN, key=pygame.K_SPACE)
    batches = iter([[space]])  # pause on the first frame, then nothing happens
    monkeypatch.setattr(pygame.event, "get", lambda: next(batches, []))
    run_viewer(synthetic_clip(1.0), RenderOptions(width=320, height=180), max_frames=6)
    assert len(calls) == 1
