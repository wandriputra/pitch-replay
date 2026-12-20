"""Record a screen region in fixed-length chunks with the bundled FFmpeg (macOS)."""

import re
import subprocess
import sys
import time
from pathlib import Path

PERMISSION_HINT = (
    "Perekaman layar gagal. Izinkan aplikasi yang menjalankan pitch-replay "
    "(Terminal, iTerm atau Visual Studio Code) di System Settings › Privacy & "
    "Security › Screen Recording, lalu tutup dan buka lagi aplikasi itu."
)
STARTUP_WAIT_S = 8.0  # time allowed for the first frames to reach disk


class RecorderError(RuntimeError):
    pass


def ffmpeg_exe() -> str:
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def recording_supported() -> bool:
    return sys.platform == "darwin"


def parse_screens(listing: str) -> list[tuple[int, int]]:
    """(avfoundation device index, screen number) for each capturable screen."""
    return [
        (int(m.group(1)), int(m.group(2)))
        for m in re.finditer(r"\[(\d+)\] Capture screen (\d+)", listing)
    ]


def list_screens(exe: str | None = None) -> list[tuple[int, int]]:
    result = subprocess.run(
        [
            exe or ffmpeg_exe(),
            "-hide_banner",
            "-f",
            "avfoundation",
            "-list_devices",
            "true",
            "-i",
            "",
        ],
        capture_output=True,
        text=True,
        timeout=15,
    )  # FFmpeg exits non-zero after listing; the listing is on stderr.
    return parse_screens(result.stderr)


def has_encoder(name: str, exe: str | None = None) -> bool:
    result = subprocess.run(
        [exe or ffmpeg_exe(), "-hide_banner", "-encoders"],
        capture_output=True,
        text=True,
        timeout=15,
    )
    return re.search(rf"\s{re.escape(name)}\s", result.stdout) is not None


def pick_encoder(exe: str | None = None) -> str:
    return "h264_videotoolbox" if has_encoder("h264_videotoolbox", exe) else "libx264"


def record_command(
    exe: str,
    device: int,
    crop: tuple[int, int, int, int],
    fps: float,
    chunk_s: float,
    folder: Path,
    encoder: str,
) -> list[str]:
    x, y, w, h = crop
    options = (
        ["-b:v", "8M"]
        if encoder == "h264_videotoolbox"
        else ["-preset", "veryfast", "-crf", "20"]
    )
    folder = Path(folder)
    return [
        exe, "-hide_banner", "-loglevel", "error",
        "-f", "avfoundation", "-capture_cursor", "0", "-framerate", "30",
        "-i", f"{device}:none",
        "-vf", f"crop={w}:{h}:{x}:{y},scale=trunc(iw/2)*2:trunc(ih/2)*2,fps={fps:g}",
        "-c:v", encoder, *options,
        "-pix_fmt", "yuv420p",
        "-force_key_frames", f"expr:gte(t,n_forced*{chunk_s:g})",
        "-f", "segment", "-segment_time", f"{chunk_s:g}", "-reset_timestamps", "1",
        "-segment_list", str(folder / "segments.csv"),
        "-segment_list_type", "csv", "-segment_list_flags", "+live",
        str(folder / "chunk_%03d.mp4"),
    ]  # fmt: skip


def grab_screen(
    device: int, out: Path, exe: str | None = None, timeout: float = 15.0
) -> Path:
    """Save one frame of the screen as PNG, to choose the capture region."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.unlink(missing_ok=True)
    cmd = [
        exe or ffmpeg_exe(), "-hide_banner", "-loglevel", "error",
        "-f", "avfoundation", "-capture_cursor", "0", "-framerate", "30",
        "-i", f"{device}:none", "-frames:v", "1", "-y", str(out),
    ]  # fmt: skip
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise RecorderError(PERMISSION_HINT) from exc
    if result.returncode != 0 or not out.is_file() or out.stat().st_size == 0:
        detail = result.stderr.strip().splitlines()[-1:] or [""]
        raise RecorderError(f"{PERMISSION_HINT} ({detail[0]})".replace(" ()", ""))
    return out


class Recorder:
    def __init__(
        self,
        session,
        exe: str | None = None,
        encoder: str | None = None,
        popen=subprocess.Popen,
    ):
        self.session = session
        self.exe = exe or ffmpeg_exe()
        self.encoder = encoder or pick_encoder(self.exe)
        self.popen = popen
        self.process = None
        self.started_at: float | None = None

    @property
    def log_path(self) -> Path:
        return self.session.folder / "ffmpeg.log"

    @property
    def running(self) -> bool:
        return self.process is not None and self.process.poll() is None

    @property
    def elapsed_s(self) -> float:
        return 0.0 if self.started_at is None else time.monotonic() - self.started_at

    def start(self) -> None:
        s = self.session
        s.folder.mkdir(parents=True, exist_ok=True)
        cmd = record_command(
            self.exe, s.screen, s.crop, s.fps, s.chunk_s, s.folder, self.encoder
        )
        with self.log_path.open("ab") as log:
            self.process = self.popen(
                cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log
            )
        self.started_at = time.monotonic()
        # Without permission macOS either fails the device or silently delivers
        # no frames; both mean no first chunk on disk within the wait.
        deadline = self.started_at + STARTUP_WAIT_S
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                self.process = None
                raise RecorderError(PERMISSION_HINT + self._log_tail())
            if self._has_output():
                return
            time.sleep(0.05)
        self.stop(timeout=2.0)
        raise RecorderError(PERMISSION_HINT + " (no frames received)")

    def failure(self) -> str | None:
        """Why FFmpeg exited on its own; None while running or after stop()."""
        if self.process is None or self.process.poll() is None:
            return None
        detail = self._log_tail().strip(" ()")
        return detail or f"FFmpeg berhenti (exit {self.process.poll()})."

    def _has_output(self) -> bool:
        return any(
            p.stat().st_size > 0 for p in self.session.folder.glob("chunk_*.mp4")
        )

    def _log_tail(self) -> str:
        lines = [
            line
            for line in self.log_path.read_text(errors="replace").splitlines()
            if line.strip() and "NSKVONotifying" not in line
        ]
        return f" ({lines[-1]})" if lines else ""

    def stop(self, timeout: float = 10.0) -> None:
        if self.process is None:
            return
        try:
            if self.process.poll() is None:
                try:
                    self.process.stdin.write(b"q")
                    self.process.stdin.flush()
                    self.process.stdin.close()
                except (BrokenPipeError, OSError):
                    pass
                try:
                    self.process.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
        finally:
            self.process = None
