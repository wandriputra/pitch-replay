"""Video metadata, thumbnails and the library listing for the home screen."""

import threading
from pathlib import Path

from .library import find_clips, find_videos, video_workspace


def video_info(path: Path) -> dict | None:
    """Duration, frame rate, size in pixels and bytes; None if unreadable."""
    try:
        import cv2
    except ImportError:
        return None
    path = Path(path)
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            return None
        fps = cap.get(cv2.CAP_PROP_FPS)
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not fps or fps <= 0 or frames <= 0:
            return None
        return {
            "fps": float(fps),
            "frames": frames,
            "duration_s": frames / fps,
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "bytes": path.stat().st_size,
        }
    finally:
        cap.release()


def thumbnail(path: Path, size: tuple[int, int], at: float = 0.1):
    """RGB still from `at` of the way in (skips black openings); None if unreadable."""
    try:
        import cv2
    except ImportError:
        return None
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            return None
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if frames > 1:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(frames * at))
        ok, frame = cap.read()
        if not ok or frame is None:
            return None
        w, h = size
        fh, fw = frame.shape[:2]
        scale = max(w / fw, h / fh)  # cover, then centre-crop
        resized = cv2.resize(
            frame, (round(fw * scale), round(fh * scale)), interpolation=cv2.INTER_AREA
        )
        y0 = (resized.shape[0] - h) // 2
        x0 = (resized.shape[1] - w) // 2
        return cv2.cvtColor(resized[y0 : y0 + h, x0 : x0 + w], cv2.COLOR_BGR2RGB).copy()
    finally:
        cap.release()


def library_rows(root: Path) -> list[dict]:
    """Videos (with their calibration and results) then data-only clips.

    Clips produced from a library video or a live session are shown with that
    video or session, not again as separate rows.
    """
    root = Path(root)
    rows = []
    for video in find_videos(root / "videos"):
        ws = video_workspace(root, video)
        rows.append(
            {
                "kind": "video",
                "name": video.name,
                "video": video,
                "calibration": ws / "calibration.json",
                "tracking": ws / "tracking",
                "modified": video.stat().st_mtime,
            }
        )
    build = root / "build"
    owned = {build / "videos", build / "live"}
    for clip in find_clips(build):
        if any(parent in owned for parent in clip.parents):
            continue
        rows.append(
            {
                "kind": "clip",
                "name": str(clip.relative_to(build)),
                "video": None,
                "calibration": None,
                "tracking": clip,
                "modified": (clip / "match.json").stat().st_mtime,
            }
        )
    return rows


class MediaCache:
    """Loads video info and thumbnails on a background thread, once per file."""

    def __init__(self, thumb_size=(112, 63)):
        self.thumb_size = thumb_size
        self._info: dict = {}
        self._thumbs: dict = {}
        self._lock = threading.Lock()
        self._pending: set = set()

    def _key(self, path: Path):
        try:
            return (str(path), Path(path).stat().st_mtime_ns)
        except OSError:
            return None

    def get(self, path: Path, size=None):
        """(info, thumbnail RGB) — (None, None) until loaded or if unreadable."""
        size = size or self.thumb_size
        key = self._key(path)
        if key is None:
            return None, None
        tkey = (key, size)
        with self._lock:
            if key in self._info and tkey in self._thumbs:
                return self._info[key], self._thumbs[tkey]
            if tkey in self._pending:
                return self._info.get(key), None
            self._pending.add(tkey)

        def load():
            info = self._info.get(key) or video_info(path)
            image = thumbnail(path, size)
            with self._lock:
                self._info[key] = info
                self._thumbs[tkey] = image
                self._pending.discard(tkey)

        threading.Thread(target=load, daemon=True).start()
        return self._info.get(key), None
