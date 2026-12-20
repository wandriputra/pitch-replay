"""Window-independent playback clock, expressed in fractional frames."""

import math

SPEEDS = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)


class Playback:
    def __init__(self, n_frames: int, fps: float):
        if n_frames < 0 or fps <= 0 or not math.isfinite(fps):
            raise ValueError("n_frames must be nonnegative and fps positive")
        self.n_frames = n_frames
        self.fps = fps
        self.position = 0.0
        self.speed = 1.0
        self.paused = n_frames == 0

    @property
    def frame(self) -> int:
        return int(max(0, min(self.position, max(0, self.n_frames - 1))))

    def _clamp(self):
        end = max(0, self.n_frames - 1)
        self.position = max(0.0, min(float(end), self.position))
        if self.position >= end:
            self.paused = True

    def tick(self, dt_s: float) -> None:
        if not math.isfinite(dt_s):
            raise ValueError("tick duration must be finite")
        if not self.paused:
            self.position += dt_s * self.fps * self.speed
        self._clamp()

    def seek(self, delta_s: float) -> None:
        if not math.isfinite(delta_s):
            raise ValueError("seek duration must be finite")
        self.position += delta_s * self.fps
        self._clamp()

    def seek_to(self, position: float) -> None:
        """Jump to an absolute (fractional) frame, e.g. from a seek bar."""
        if not math.isfinite(position):
            raise ValueError("seek position must be finite")
        self.position = float(position)
        self._clamp()

    def set_speed(self, speed: float) -> None:
        if speed not in SPEEDS:
            raise ValueError(f"speed must be one of {SPEEDS}")
        self.speed = float(speed)

    def faster(self) -> None:
        self.speed = SPEEDS[min(len(SPEEDS) - 1, SPEEDS.index(self.speed) + 1)]

    def slower(self) -> None:
        self.speed = SPEEDS[max(0, SPEEDS.index(self.speed) - 1)]

    def toggle_pause(self) -> None:
        self.paused = not self.paused if self.n_frames else True

    def restart(self) -> None:
        self.position = 0.0
        self.paused = self.n_frames == 0
