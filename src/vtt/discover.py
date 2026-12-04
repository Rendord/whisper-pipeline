"""Find the videos, audio files and playlists to process in an input folder."""

from pathlib import Path

VIDEO_EXTS = frozenset({".mp4", ".mkv", ".mov", ".m4v", ".avi", ".webm"})
AUDIO_EXTS = frozenset({".mp3", ".m4a", ".wav", ".flac", ".aac", ".ogg", ".opus"})
PLAYLIST_EXTS = frozenset({".m3u8", ".m3u"})
INPUT_EXTS = VIDEO_EXTS | AUDIO_EXTS | PLAYLIST_EXTS


def is_playlist(path: Path) -> bool:
    return path.suffix.lower() in PLAYLIST_EXTS


def find_inputs(directory: Path) -> list[Path]:
    """Top-level, non-hidden video, audio and playlist files, sorted by name."""
    return sorted(
        (
            p
            for p in directory.iterdir()
            if p.is_file()
            and not p.name.startswith(".")
            and p.suffix.lower() in INPUT_EXTS
        ),
        key=lambda p: p.name,
    )
