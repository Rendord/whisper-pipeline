"""Inspect and extract audio with ffprobe/ffmpeg."""

import json
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path

class AudioError(Exception):
    pass


@dataclass(frozen=True)
class AudioInfo:
    streams: int
    duration: float


def _error_summary(stderr: str) -> str:
    """First non-empty stderr line; `-v error` puts the cause first."""
    return next((ln for ln in stderr.splitlines() if ln.strip()), "unknown error")


def probe(media: Path) -> AudioInfo:
    """Count audio streams and read the duration; raise if there is no audio."""
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a",
         "-show_entries", "stream=index:format=duration", "-of", "json", str(media)],
        capture_output=True, text=True,
    )
    if proc.returncode != 0:
        raise AudioError(f"ffprobe failed: {_error_summary(proc.stderr)}")
    data = json.loads(proc.stdout or "{}")
    streams = len(data.get("streams", []))
    if streams == 0:
        raise AudioError("no audio track")
    duration = float(data.get("format", {}).get("duration") or 0.0)
    return AudioInfo(streams=streams, duration=duration)


def extract(media: Path, wav: Path) -> None:
    """Write the first audio stream as mono 16 kHz 16-bit PCM WAV."""
    proc = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(media),
         "-map", "0:a:0", "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(wav)],
        capture_output=True, text=True,
    )
    if proc.returncode != 0:
        raise AudioError(f"ffmpeg failed: {_error_summary(proc.stderr)}")
    if not wav.is_file():
        raise AudioError("extracted audio is empty")
    with wave.open(str(wav)) as w:
        if w.getnframes() == 0:
            raise AudioError("extracted audio is empty")
