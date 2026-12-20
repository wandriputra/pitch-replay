import pytest

pygame = pytest.importorskip("pygame")

from pitch_replay.app import ui  # noqa: E402
from pitch_replay.app.home import RAIL_W, App  # noqa: E402
from pitch_replay.synthetic import synthetic_clip  # noqa: E402
from pitch_replay.tracking import save_clip  # noqa: E402


@pytest.fixture(autouse=True)
def env(monkeypatch, tmp_path):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    monkeypatch.setenv("PITCH_REPLAY_CONFIG_DIR", str(tmp_path / "config"))
    yield
    pygame.quit()


class FakeQueue:
    busy_key = stage = None

    def submit(self, job):
        pass

    def pending_keys(self):
        return []

    def close(self):
        pass


def make_app(tmp_path):
    app = App(tmp_path, queue=FakeQueue(), ai_client_factory=lambda s: object())
    app.open_window()
    return app


def click(app, label):
    app.draw(app.surface)
    button = next(b for b in app.buttons if b.label == label and b.enabled)
    x, y, w, h = button.rect
    app.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(x + 2, y + 2)))
    app.handle(pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=(x + 2, y + 2)))


def enabled(app, label):
    app.draw(app.surface)
    return any(b.label == label and b.enabled for b in app.buttons)


def test_rail_navigates_between_sections(tmp_path):
    save_clip(synthetic_clip(1.0), tmp_path / "build" / "demo")
    app = make_app(tmp_path)
    assert not enabled(app, "nav:Statistik")  # nothing opened yet
    click(app, "Statistik")
    assert app.screen_name == "stats" and enabled(app, "nav:Statistik")
    click(app, "nav:Pustaka")
    assert app.screen_name == "home"
    click(app, "nav:Statistik")
    assert app.screen_name == "stats"
    click(app, "nav:AI")
    assert app.screen_name == "ai_settings"


def test_screen_content_sits_right_of_the_rail_and_above_the_status_bar(tmp_path):
    save_clip(synthetic_clip(1.0), tmp_path / "build" / "demo")
    app = make_app(tmp_path)
    app.draw(app.surface)
    h = app.surface.get_height()
    content = [b for b in app.buttons if not b.label.startswith("nav:")]
    assert content and all(b.rect[0] >= RAIL_W for b in content)
    assert all(b.rect[1] + b.rect[3] <= h - ui.STATUS_H for b in content)


def test_status_bar_reports_background_work(tmp_path):
    app = make_app(tmp_path)
    assert app.status_text()[0] == "Siap"
    app.queue.busy_key, app.queue.stage = "video:/x/game.mp4", "detections"
    text, _ = app.status_text()
    assert "Extract" in text and "detections" in text


def test_keyboard_tab_focuses_buttons_and_enter_runs_them(tmp_path):
    save_clip(synthetic_clip(1.0), tmp_path / "build" / "demo")
    app = make_app(tmp_path)
    app.draw(app.surface)
    app.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_TAB, mod=0))
    app.draw(app.surface)
    focused = app.focused_button()
    assert focused is not None and focused.enabled
    ran = []
    focused.action = lambda: ran.append(True)
    app.handle(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RETURN, mod=0))
    assert ran == [True]
