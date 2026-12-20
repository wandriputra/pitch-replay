"""A semi-live session: recorded chunks on disk and their processing state."""

import csv
import json
import os
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path

DEFAULT_CHUNK_S = 300.0


class ChunkState(str, Enum):
    RECORDING = "recording"
    NEEDS_CALIBRATION = "needs_calibration"
    QUEUED = "queued"
    EXTRACTING = "extracting"
    READY = "ready"
    FAILED = "failed"
    SKIPPED = "skipped"


# States that only a user action or the worker may change; refresh keeps them.
_STICKY = {ChunkState.SKIPPED, ChunkState.FAILED, ChunkState.EXTRACTING}

ReadyCheck = Callable[[Path, Path], tuple[bool, str | None]]


@dataclass
class Chunk:
    index: int
    state: ChunkState = ChunkState.NEEDS_CALIBRATION
    progress: str | None = None
    message: str | None = None


@dataclass
class LiveSession:
    folder: Path
    crop: tuple[int, int, int, int]
    screen: int
    chunk_s: float = DEFAULT_CHUNK_S
    fps: float = 25.0
    every_s: float = 6.0
    chunks: list[Chunk] = field(default_factory=list)

    # Paths -----------------------------------------------------------------
    def video(self, i: int) -> Path:
        return self.folder / f"chunk_{i:03d}.mp4"

    def chunk_dir(self, i: int) -> Path:
        return self.folder / f"chunk_{i:03d}"

    def calibration(self, i: int) -> Path:
        return self.chunk_dir(i) / "calibration.json"

    def tracking(self, i: int) -> Path:
        return self.chunk_dir(i) / "tracking"

    def stats(self, i: int) -> Path:
        return self.chunk_dir(i) / "stats.json"

    @property
    def segment_list(self) -> Path:
        return self.folder / "segments.csv"

    # Persistence -----------------------------------------------------------
    @classmethod
    def create(
        cls,
        root: Path,
        crop: tuple[int, int, int, int],
        screen: int,
        chunk_s: float | None = None,
        now: datetime | None = None,
    ) -> "LiveSession":
        if chunk_s is None:
            chunk_s = float(os.environ.get("PITCH_REPLAY_CHUNK_S", DEFAULT_CHUNK_S))
        base = Path(root) / "build" / "live"
        name = (now or datetime.now()).strftime("%Y-%m-%d_%H%M")
        folder, n = base / name, 1
        while folder.exists():
            n += 1
            folder = base / f"{name}_{n}"
        return cls(folder, tuple(int(v) for v in crop), int(screen), float(chunk_s))

    def save(self) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        data = asdict(self)
        data["folder"] = str(self.folder)
        data["chunks"] = [{**asdict(c), "state": c.state.value} for c in self.chunks]
        target = self.folder / "session.json"
        temp = target.with_suffix(".json.tmp")
        temp.write_text(json.dumps(data, indent=2))
        try:
            os.replace(temp, target)
        except OSError:
            temp.unlink(missing_ok=True)
            raise

    @classmethod
    def load(cls, folder: Path) -> "LiveSession":
        folder = Path(folder)
        data = json.loads((folder / "session.json").read_text())
        chunks = []
        for c in data.pop("chunks", []):
            chunk = Chunk(c["index"], ChunkState(c["state"]), None, c.get("message"))
            # No worker survives a restart: let refresh derive the state again.
            if chunk.state in (ChunkState.EXTRACTING, ChunkState.RECORDING):
                chunk.state = ChunkState.NEEDS_CALIBRATION
            chunks.append(chunk)
        data.pop("folder", None)
        data["crop"] = tuple(data["crop"])
        return cls(folder, chunks=chunks, **data)

    # Disk reconciliation ---------------------------------------------------
    def completed_indices(self) -> list[int]:
        """Chunks FFmpeg has finished: listed in its segment list."""
        if not self.segment_list.is_file():
            return []
        found = set()
        with self.segment_list.open(newline="") as f:
            for row in csv.reader(f):
                m = row and re.fullmatch(r"chunk_(\d+)\.mp4", Path(row[0]).name)
                if m:
                    found.add(int(m.group(1)))
        return sorted(found)

    def chunk(self, i: int) -> Chunk:
        return next(c for c in self.chunks if c.index == i)

    def refresh(self, calibration_ready: ReadyCheck) -> None:
        known = {c.index for c in self.chunks}
        for i in self.completed_indices():
            if i not in known:
                self.chunks.append(Chunk(i))
        self.chunks.sort(key=lambda c: c.index)
        for c in self.chunks:
            if c.state in _STICKY:
                continue
            if (self.tracking(c.index) / "match.json").is_file() and self.stats(
                c.index
            ).is_file():
                c.state, c.message = ChunkState.READY, None
                continue
            ok, reason = calibration_ready(
                self.calibration(c.index), self.video(c.index)
            )
            if ok:
                c.state, c.message = ChunkState.QUEUED, None
            else:
                c.state, c.message = ChunkState.NEEDS_CALIBRATION, reason

    # User actions ----------------------------------------------------------
    def skip(self, i: int) -> None:
        self.chunk(i).state = ChunkState.SKIPPED

    def unskip(self, i: int) -> None:
        self.chunk(i).state = ChunkState.NEEDS_CALIBRATION

    def retry(self, i: int) -> None:
        c = self.chunk(i)
        c.state, c.message = ChunkState.NEEDS_CALIBRATION, None


def list_sessions(root: Path) -> list[Path]:
    base = Path(root) / "build" / "live"
    if not base.is_dir():
        return []
    found = [p for p in base.iterdir() if (p / "session.json").is_file()]
    return sorted(
        found, key=lambda p: (p / "session.json").stat().st_mtime, reverse=True
    )
