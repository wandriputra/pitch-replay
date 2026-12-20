import pytest

pygame = pytest.importorskip("pygame")

from pitch_replay.app import home  # noqa: E402
from pitch_replay.app.home import App, run_home, stats_rows  # noqa: E402
from pitch_replay.app.session import ChunkState, LiveSession  # noqa: E402
from pitch_replay.synthetic import synthetic_clip  # noqa: E402
from pitch_replay.tracking import save_clip  # noqa: E402


@pytest.fixture(autouse=True)
def dummy_display(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    yield
    pygame.quit()


class FakeQueue:
    def __init__(self):
        self.jobs, self.busy_key, self.stage = [], None, None

    def submit(self, job):
        self.jobs.append(job)

    def pending_keys(self):
        return [j.key for j in self.jobs]

    def close(self):
        pass


def make_app(tmp_path, **kw):
    app = App(tmp_path, queue=FakeQueue(), **kw)
    app.open_window()
    return app


def click(app, label):
    app.draw(app.surface)
    button = next(b for b in app.buttons if b.label == label and b.enabled)
    x, y, w, h = button.rect
    app.handle(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(x + 1, y + 1)))


def labels(app):
    app.draw(app.surface)
    return [b.label for b in app.buttons]


def test_run_home_smoke(tmp_path):
    run_home(tmp_path, max_frames=3)
    assert not pygame.display.get_init()


def test_drop_unreadable_file_shows_message(tmp_path):
    app = make_app(tmp_path)
    bad = tmp_path / "bad.mp4"
    bad.write_text("nope")
    app.handle(pygame.event.Event(pygame.DROPFILE, file=str(bad)))
    assert app.screen_name == "message"
    click(app, "OK")
    assert app.screen_name == "home"


def test_drop_video_opens_video_screen(tmp_path):
    pytest.importorskip("cv2")
    from synthetic_broadcast import make_broadcast

    video = tmp_path / "game.mp4"
    make_broadcast(synthetic_clip(0.4, 10), video)
    app = make_app(tmp_path)
    app.handle(pygame.event.Event(pygame.DROPFILE, file=str(video)))
    assert app.screen_name == "video" and app.video == video
    assert "Kalibrasi" in labels(app)
    click(app, "Kalibrasi")
    assert app.pending_action is not None


def test_saved_clip_view_sets_pending_action(tmp_path):
    save_clip(synthetic_clip(1.0), tmp_path / "build" / "demo")
    app = make_app(tmp_path)
    click(app, "Lihat")
    assert app.pending_action is not None
    click(app, "Statistik")
    assert app.screen_name == "stats"


def _live(tmp_path, ready=(), skipped=()):
    s = LiveSession.create(tmp_path, (0, 0, 640, 360), 2)
    s.save()
    s.segment_list.write_text("".join(f"chunk_{i:03d}.mp4,0,1\n" for i in range(3)))
    return s


def test_live_rows_and_skip(tmp_path, monkeypatch):
    monkeypatch.setattr(
        home, "calibration_ready", lambda c, v: (False, "not calibrated")
    )
    s = _live(tmp_path)
    app = make_app(tmp_path)
    app.open_session(s.folder)
    app.update(force=True)
    assert app.screen_name == "live"
    assert [c.state for c in app.session.chunks] == [ChunkState.NEEDS_CALIBRATION] * 3
    click(app, "Lewati")
    assert app.session.chunks[0].state == ChunkState.SKIPPED
    assert "Batal lewati" in labels(app)


def test_queued_chunk_is_submitted_once(tmp_path, monkeypatch):
    monkeypatch.setattr(home, "calibration_ready", lambda c, v: (True, None))
    s = _live(tmp_path)
    app = make_app(tmp_path)
    app.open_session(s.folder)
    app.update(force=True)
    app.update(force=True)
    assert [j.key for j in app.queue.jobs] == [
        f"chunk:{s.folder}:{i}" for i in range(3)
    ]
    job = app.queue.jobs[0]
    job.on_progress("detect", 0, 10)
    assert app.session.chunks[0].state == ChunkState.EXTRACTING
    job.on_done(1, "CalibrationError: keyframe 5")
    assert app.session.chunks[0].state == ChunkState.FAILED
    assert "keyframe 5" in app.session.chunks[0].message


def test_quit_while_recording_asks_first(tmp_path):
    class FakeRecorder:
        running, elapsed_s = True, 3.0

        def stop(self):
            self.running = False

    app = make_app(tmp_path)
    s = _live(tmp_path)
    app.open_session(s.folder)
    app.recorder = FakeRecorder()
    app.handle(pygame.event.Event(pygame.QUIT))
    assert app.screen_name == "message" and not app.quit_requested
    click(app, "Stop & keluar")
    assert app.quit_requested and not app.recorder.running


def test_stats_rows_for_chunk_and_combined():
    chunk = {
        "colours": {"home": "#D01010", "away": "#1030D0"},
        "possession_frames": {"home": 30, "away": 10},
        "passes": {"home": 4, "away": 2},
        "sprints": {"home": 1, "away": 0},
        "teams": {
            r: {
                "mean_width_m": 40.0,
                "mean_length_m": None,
                "mean_area_m2": None,
                "mean_line_height_m": None,
                "mean_space_share": 0.5,
            }
            for r in ("home", "away")
        },
        "frames": 100,
    }
    rows = dict((r[0], r[1:]) for r in stats_rows(chunk))
    assert rows["Penguasaan bola"] == ("75%", "25%")
    assert rows["Lebar tim"] == ("40.0 m", "40.0 m")
    assert rows["Panjang tim"] == ("–", "–")
    assert rows["Kontrol ruang"] == ("50%", "50%")


# --- Final review fixes -------------------------------------------------------


def test_grab_failure_with_two_screens_returns_home(tmp_path, monkeypatch):
    from pitch_replay.app.recorder import RecorderError

    def fail(*a, **k):
        raise RecorderError("izin Screen Recording")

    monkeypatch.setattr(home, "grab_screen", fail)
    app = make_app(tmp_path)
    app.region = {"screens": [(2, 0), (3, 1)], "choice": None, "image": None}
    app.screen_name = "region"
    click(app, "Layar 1")
    assert app.screen_name == "message"
    click(app, "OK")
    assert app.screen_name == "home"
    app.draw(app.surface)


def test_draw_error_shows_message_instead_of_exiting(tmp_path, monkeypatch):
    calls = []

    def broken(self, surface):
        calls.append(1)
        if len(calls) == 1:
            raise KeyError("boom")

    monkeypatch.setattr(App, "_draw_home", broken)
    run_home(tmp_path, max_frames=3)
    assert len(calls) >= 1


def test_reopening_session_does_not_duplicate_jobs(tmp_path, monkeypatch):
    monkeypatch.setattr(home, "calibration_ready", lambda c, v: (True, None))
    s = _live(tmp_path)
    app = make_app(tmp_path)
    app.open_session(s.folder)
    app.go_home()
    app.open_session(s.folder)
    app.update(force=True)
    assert sorted(j.key.rsplit(":", 1)[1] for j in app.queue.jobs) == ["0", "1", "2"]


def test_stale_job_result_applies_to_reopened_session(tmp_path, monkeypatch):
    monkeypatch.setattr(home, "calibration_ready", lambda c, v: (True, None))
    s = _live(tmp_path)
    app = make_app(tmp_path)
    app.open_session(s.folder)
    job = app.queue.jobs[0]
    app.go_home()
    app.open_session(s.folder)
    app.session.skip(1)
    job.on_done(1, "boom")
    assert app.session.chunks[0].state == ChunkState.FAILED
    reloaded = LiveSession.load(s.folder)
    assert reloaded.chunks[1].state == ChunkState.SKIPPED


def test_finished_job_without_stats_can_be_resubmitted(tmp_path, monkeypatch):
    monkeypatch.setattr(home, "calibration_ready", lambda c, v: (True, None))
    s = _live(tmp_path)
    app = make_app(tmp_path)
    app.open_session(s.folder)
    first = app.queue.jobs[0]
    first.on_done(0, None)  # exit 0 but no stats.json written
    app.update(force=True)
    assert [j.key for j in app.queue.jobs].count(first.key) == 2


def test_calibration_readiness_is_cached_until_file_changes(tmp_path, monkeypatch):
    pytest.importorskip("cv2")
    from synthetic_broadcast import make_broadcast

    calls = []

    def ready(c, v):
        calls.append(c)
        return False, "belum dikalibrasi"

    monkeypatch.setattr(home, "calibration_ready", ready)
    video = tmp_path / "game.mp4"
    make_broadcast(synthetic_clip(0.4, 10), video)
    app = make_app(tmp_path)
    app.open_video(video)
    for _ in range(5):
        app.draw(app.surface)
    assert len(calls) == 1
    cal = app._video_paths()[1]
    cal.parent.mkdir(parents=True, exist_ok=True)
    cal.write_text("{}")
    app.draw(app.surface)
    assert len(calls) == 2


def test_old_chunks_needing_action_stay_visible(tmp_path, monkeypatch):
    monkeypatch.setattr(home, "calibration_ready", lambda c, v: (False, "x"))
    s = LiveSession.create(tmp_path, (0, 0, 640, 360), 2)
    s.save()
    s.segment_list.write_text("".join(f"chunk_{i:03d}.mp4,0,1\n" for i in range(20)))
    app = make_app(tmp_path)
    app.open_session(s.folder)
    for c in app.session.chunks[1:]:
        c.state = ChunkState.SKIPPED
    app.session.chunks[0].state = ChunkState.FAILED
    assert "Coba lagi" in labels(app)


def test_recorder_dying_mid_match_is_reported(tmp_path):
    class DeadRecorder:
        running, elapsed_s = False, 10.0
        stopped = False

        def failure(self):
            return "disk full"

        def stop(self):
            pass

    s = _live(tmp_path)
    app = make_app(tmp_path)
    app.open_session(s.folder)
    app.recorder = DeadRecorder()
    app.update(force=True)
    assert app.screen_name == "message" and "disk full" in app.message[0]
    assert app.recorder is None


def test_reset_video_calibration_asks_then_deletes(tmp_path):
    pytest.importorskip("cv2")
    from synthetic_broadcast import make_broadcast

    video = tmp_path / "game.mp4"
    make_broadcast(synthetic_clip(0.4, 10), video)
    app = make_app(tmp_path)
    app.open_video(video)
    assert "Reset kalibrasi" not in [
        b.label for b in (app.draw(app.surface) or app.buttons) if b.enabled
    ]
    cal = app._video_paths()[1]
    cal.parent.mkdir(parents=True, exist_ok=True)
    cal.write_text("{}")
    click(app, "Reset kalibrasi")
    assert app.screen_name == "message" and cal.exists()
    click(app, "Batal")
    assert app.screen_name == "video" and cal.exists()
    click(app, "Reset kalibrasi")
    click(app, "Reset")
    assert app.screen_name == "video" and not cal.exists()


def test_reset_chunk_calibration(tmp_path, monkeypatch):
    monkeypatch.setattr(home, "calibration_ready", lambda c, v: (False, "x"))
    s = _live(tmp_path)
    app = make_app(tmp_path)
    app.open_session(s.folder)
    s.calibration(0).parent.mkdir(parents=True)
    s.calibration(0).write_text("{}")
    click(app, "Reset kalibrasi")
    click(app, "Reset")
    assert app.screen_name == "live" and not s.calibration(0).exists()


def test_clip_stats_include_heatmaps_for_both_teams(tmp_path):
    import time

    save_clip(synthetic_clip(1.0), tmp_path / "build" / "demo")
    app = make_app(tmp_path)
    app.show_stats("demo", tmp_path / "build" / "demo")
    deadline = time.time() + 20
    while isinstance(app.stats_heat, str) and time.time() < deadline:
        time.sleep(0.05)
    assert set(app.stats_heat) == {"home", "away"}
    app.draw(app.surface)


def test_combined_stats_have_no_heatmap(tmp_path):
    app = make_app(tmp_path)
    app.show_stats("Gabungan", data={"x": 1})
    assert app.stats_heat is None


def test_view_opens_the_dashboard_with_analysis_layers(tmp_path, monkeypatch):
    import pitch_replay.viewer as viewer

    seen = {}
    monkeypatch.setattr(
        viewer, "run_viewer", lambda clip, opts, **kw: seen.update(kw, opts=opts)
    )
    save_clip(synthetic_clip(1.0), tmp_path / "build" / "demo")
    app = make_app(tmp_path)
    click(app, "Lihat")
    app.pending_action()
    assert seen["view"] == "dashboard"
    o = seen["opts"]
    assert o.labels == "speed" and o.control and o.shape
