import pytest

from pitch_replay.app import recorder as rec
from pitch_replay.app.recorder import (
    Recorder,
    RecorderError,
    parse_screens,
    record_command,
)
from pitch_replay.app.session import LiveSession

LISTING = """[AVFoundation indev @ 0x1] AVFoundation video devices:
[AVFoundation indev @ 0x1] [0] MacBook Air Camera
[AVFoundation indev @ 0x1] [1] iPhone WEP Camera
[AVFoundation indev @ 0x1] [2] Capture screen 0
[AVFoundation indev @ 0x1] [3] Capture screen 1
[AVFoundation indev @ 0x1] AVFoundation audio devices:
[AVFoundation indev @ 0x1] [0] MacBook Air Microphone
"""


def test_parse_screens():
    assert parse_screens(LISTING) == [(2, 0), (3, 1)]


def test_record_command_videotoolbox(tmp_path):
    cmd = record_command(
        "ff", 2, (10, 20, 1280, 720), 25.0, 300.0, tmp_path, "h264_videotoolbox"
    )
    assert cmd == [
        "ff",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "avfoundation",
        "-capture_cursor",
        "0",
        "-framerate",
        "30",
        "-i",
        "2:none",
        "-vf",
        "crop=1280:720:10:20,scale=trunc(iw/2)*2:trunc(ih/2)*2,fps=25",
        "-c:v",
        "h264_videotoolbox",
        "-b:v",
        "8M",
        "-pix_fmt",
        "yuv420p",
        "-force_key_frames",
        "expr:gte(t,n_forced*300)",
        "-f",
        "segment",
        "-segment_time",
        "300",
        "-reset_timestamps",
        "1",
        "-segment_list",
        str(tmp_path / "segments.csv"),
        "-segment_list_type",
        "csv",
        "-segment_list_flags",
        "+live",
        str(tmp_path / "chunk_%03d.mp4"),
    ]


def test_record_command_libx264_options(tmp_path):
    cmd = record_command("ff", 2, (0, 0, 640, 360), 25.0, 60.0, tmp_path, "libx264")
    i = cmd.index("libx264")
    assert cmd[i + 1 : i + 5] == ["-preset", "veryfast", "-crf", "20"]


class FakeProc:
    def __init__(self, code=None):
        self.code, self.written, self.waited = code, [], False

        class In:
            def write(_, b):
                self.written.append(b)

            def flush(_):
                pass

            def close(_):
                pass

        self.stdin = In()

    def poll(self):
        return self.code

    def wait(self, timeout=None):
        self.waited = True
        self.code = 0
        return 0

    def kill(self):
        self.code = -9


def _session(tmp_path):
    s = LiveSession(tmp_path / "s", (0, 0, 640, 360), 2)
    s.save()
    return s


def test_recorder_start_reports_early_exit(tmp_path, monkeypatch):
    s = _session(tmp_path)
    monkeypatch.setattr(rec, "STARTUP_WAIT_S", 0.0)

    def popen(cmd, **kw):
        kw["stderr"].write(b"Screen capture not authorized\n")
        return FakeProc(code=1)

    r = Recorder(s, exe="ff", encoder="libx264", popen=popen)
    with pytest.raises(RecorderError, match="Screen Recording"):
        r.start()
    assert not r.running


def test_recorder_start_fails_when_no_frames_arrive(tmp_path, monkeypatch):
    s = _session(tmp_path)
    monkeypatch.setattr(rec, "STARTUP_WAIT_S", 0.05)
    proc = FakeProc()
    r = Recorder(s, exe="ff", encoder="libx264", popen=lambda cmd, **kw: proc)
    with pytest.raises(RecorderError, match="Screen Recording"):
        r.start()
    assert proc.written == [b"q"] and not r.running


def test_recorder_stop_sends_q(tmp_path, monkeypatch):
    s = _session(tmp_path)
    monkeypatch.setattr(rec, "STARTUP_WAIT_S", 0.05)
    proc = FakeProc()

    def popen(cmd, **kw):
        s.video(0).write_bytes(b"frames")
        return proc

    r = Recorder(s, exe="ff", encoder="libx264", popen=popen)
    r.start()
    assert r.running
    r.stop()
    assert proc.written == [b"q"] and proc.waited and not r.running


def test_failure_reports_unexpected_exit_but_not_user_stop(tmp_path, monkeypatch):
    s = _session(tmp_path)
    monkeypatch.setattr(rec, "STARTUP_WAIT_S", 0.05)
    proc = FakeProc()

    def popen(cmd, **kw):
        s.video(0).write_bytes(b"frames")
        return proc

    r = Recorder(s, exe="ff", encoder="libx264", popen=popen)
    r.start()
    assert r.failure() is None
    (s.folder / "ffmpeg.log").write_text("No space left on device\n")
    proc.code = 1
    assert not r.running and "No space left on device" in r.failure()
    r2 = Recorder(s, exe="ff", encoder="libx264", popen=lambda c, **k: FakeProc())
    r2.start()
    r2.stop()
    assert r2.failure() is None
