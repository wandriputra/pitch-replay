"""Run extraction jobs one at a time in subprocesses, off the UI thread.

The menu hands its window to blocking loops (viewer, calibration), so the
queue advances on its own daemon thread. Callbacks run on that thread.
"""

import re
import subprocess
import sys
import threading
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

_PROGRESS = re.compile(r"^(.+?)(?: \([\d.]+s\))?: (\d+)/(\d+)\s*$")


def parse_progress(line: str) -> tuple[str, int, int] | None:
    m = _PROGRESS.match(line.strip())
    return (m.group(1), int(m.group(2)), int(m.group(3))) if m else None


def worker_argv(video, calibration, out_dir, stats_json) -> list[str]:
    return [
        sys.executable,
        "-m",
        "pitch_replay.app.worker",
        str(video),
        str(calibration),
        str(out_dir),
        str(stats_json),
    ]


@dataclass
class Job:
    key: str
    argv: list[str]
    on_progress: Callable[[str, int, int], None]
    on_done: Callable[[int, str | None], None]  # exit code, last stderr line


class JobQueue:
    def __init__(self, popen=subprocess.Popen):
        self._popen = popen
        self._pending: deque[Job] = deque()
        self._cond = threading.Condition()
        self._process = None
        self._closed = False
        self.busy_key: str | None = None
        self.stage: str | None = None
        self._thread = threading.Thread(
            target=self._run, daemon=True, name="extract-queue"
        )
        self._thread.start()

    def submit(self, job: Job) -> None:
        with self._cond:
            self._pending.append(job)
            self._cond.notify_all()

    def pending_keys(self) -> list[str]:
        with self._cond:
            return [j.key for j in self._pending]

    def wait_idle(self, timeout: float | None = None) -> bool:
        with self._cond:
            return self._cond.wait_for(
                lambda: not self._pending and self.busy_key is None, timeout
            )

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._pending.clear()
            process = self._process
            self._cond.notify_all()
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()

    def _run(self) -> None:
        while True:
            with self._cond:
                self._cond.wait_for(lambda: self._pending or self._closed)
                if self._closed:
                    return
                job = self._pending.popleft()
                self.busy_key, self.stage = job.key, None
            code, error = self._execute(job)
            if not self._closed:
                try:
                    job.on_done(code, error)
                except Exception:  # a UI callback must not kill the queue
                    pass
            with self._cond:
                self.busy_key = self.stage = None
                self._process = None
                self._cond.notify_all()

    def _execute(self, job: Job) -> tuple[int, str | None]:
        try:
            process = self._popen(
                job.argv,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
        except OSError as exc:
            return 127, str(exc)
        with self._cond:
            self._process = process
        errors: list[str] = []
        reader = threading.Thread(
            target=lambda: errors.extend(process.stderr.read().splitlines()),
            daemon=True,
        )
        reader.start()
        for line in process.stdout:
            parsed = parse_progress(line)
            if parsed:
                self.stage = parsed[0]
                try:
                    job.on_progress(*parsed)
                except Exception:
                    pass
        code = process.wait()
        reader.join(timeout=5)
        last = next((e.strip() for e in reversed(errors) if e.strip()), None)
        return code, last if code else None
