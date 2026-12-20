"""Calibration checks and seeding for the home menu (needs the extract extra)."""

import math
from pathlib import Path


def calibration_ready(calibration: Path, video: Path) -> tuple[bool, str | None]:
    """Whether extract would accept this calibration for this video, and why not."""
    calibration = Path(calibration)
    if not calibration.is_file():
        return False, "belum dikalibrasi"
    from ..extract.calibration import KeyframeFlowMapper, load_calibration
    from ..extract.homography import CalibrationError
    from ..extract.video import VideoReader

    try:
        mapper = KeyframeFlowMapper(load_calibration(calibration))
        with VideoReader(video) as reader:
            fps = reader.info.fps
        if not math.isclose(mapper.calibration.fps, fps, rel_tol=0.001):
            return False, (
                f"calibration fps {mapper.calibration.fps:g} does not match video fps {fps:g}"
            )
    except (CalibrationError, ValueError, OSError) as exc:
        return False, " ".join(str(exc).split())
    return True, None


def seed_from_previous(
    video: Path, out: Path, previous: Path, every_s: float = 6.0
) -> bool:
    """Start a chunk's calibration from the previous chunk's last keyframe.

    The recording is continuous, so the camera at the start of this chunk is
    where it was at the end of the last one. Points stay unconfirmed: the
    operator still checks them.
    """
    out, previous = Path(out), Path(previous)
    if out.exists() or not previous.is_file():
        return False
    from ..extract.calibrate_ui import CalibrationSession
    from ..extract.calibration import load_calibration, save_calibration
    from ..extract.homography import CalibrationError
    from ..extract.video import VideoReader

    try:
        last = max(load_calibration(previous).keyframes, key=lambda k: k.frame)
    except (CalibrationError, ValueError):
        return False
    points = last.confirmed_points()
    with VideoReader(video) as reader:
        session = CalibrationSession(reader.info, every_s)
    calibration = session.to_calibration()
    if len(points) >= 4:
        calibration.keyframes[0].points = dict(points)
        calibration.keyframes[0].confirmed = []
    out.parent.mkdir(parents=True, exist_ok=True)
    save_calibration(calibration, out)
    return True


def open_calibration(
    video: Path, out: Path, every_s: float = 6.0, display: int = 0
) -> None:
    from ..extract.calibrate_ui import _run_calibrate
    from ..extract.video import VideoReader

    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with VideoReader(video) as reader:
        _run_calibrate(reader, out, every_s, display=display)
