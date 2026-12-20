"""Find videos and tracking clips on disk for the home menu."""

from pathlib import Path

VIDEO_SUFFIXES = (".mp4", ".mov", ".mkv", ".m4v", ".avi")


def find_videos(folder: Path) -> list[Path]:
    folder = Path(folder)
    if not folder.is_dir():
        return []
    return sorted(
        (
            p
            for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() in VIDEO_SUFFIXES
        ),
        key=lambda p: p.name.lower(),
    )


def find_clips(build: Path) -> list[Path]:
    build = Path(build)
    if not build.is_dir():
        return []
    found = [
        p.parent
        for p in build.rglob("match.json")
        # Hidden folders hold caches, staging and backups, never user clips.
        if not any(part.startswith(".") for part in p.relative_to(build).parts[:-1])
    ]
    return sorted(found, key=lambda p: (p / "match.json").stat().st_mtime, reverse=True)


def video_workspace(root: Path, video: Path) -> Path:
    return Path(root) / "build" / "videos" / Path(video).stem


def extract_available() -> bool:
    from ..extract import require_extract

    try:
        require_extract()
    except Exception:
        return False
    return True


def check_video(path: Path) -> str | None:
    """None when the video can be opened, otherwise a message for the user."""
    path = Path(path)
    if path.suffix.lower() not in VIDEO_SUFFIXES:
        return f"Bukan jenis video yang didukung: {path.name}"
    if not path.is_file():
        return f"File tidak ditemukan: {path}"
    if not extract_available():
        return None
    from ..extract.video import VideoReader

    try:
        with VideoReader(path) as reader:
            if reader.info.n_frames <= 0:
                return f"Video tidak punya frame: {path.name}"
    except (ValueError, OSError) as exc:
        return f"Video tidak bisa dibaca ({path.name}): {exc}"
    return None
