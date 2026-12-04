"""Parse HLS master playlists and download their audio and subtitle tracks."""

import re
import subprocess
import time
import urllib.parse
import urllib.request
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import m3u8

from vtt import audio

HTTP_TIMEOUT = 60
# needed for a local playlist that references https segments
FFMPEG_PROTOCOLS = "file,http,https,tcp,tls,crypto"
# seconds the downloaded audio may fall short of the playlist total
MAX_SHORTFALL = 2.0


class HlsError(Exception):
    pass


@dataclass(frozen=True)
class Variant:
    bandwidth: int
    uri: str


@dataclass(frozen=True)
class SubtitleTrack:
    language: str
    name: str
    uri: str


@dataclass(frozen=True)
class HlsSource:
    audio_uri: str | None
    variants: tuple[Variant, ...]
    subtitles: tuple[SubtitleTrack, ...]
    expires: int | None


def parse_master(path: Path) -> HlsSource:
    text = path.read_text(encoding="utf-8", errors="replace").lstrip("\ufeff \t\r\n")
    if not text.startswith("#EXTM3U") or "#EXT-X-" not in text:
        raise HlsError("not an HLS playlist")
    playlist = m3u8.load(str(path))
    if not playlist.is_variant:
        raise HlsError("not an HLS master playlist")

    audios = [m for m in playlist.media if m.type == "AUDIO" and m.uri]
    rendition = next((m for m in audios if m.default == "YES"), audios[0] if audios else None)
    audio_uri = _clean_uri(rendition.absolute_uri) if rendition else None
    variants = tuple(
        Variant(p.stream_info.bandwidth or 0, _clean_uri(p.absolute_uri))
        for p in playlist.playlists
    )
    subtitles = tuple(
        SubtitleTrack(m.language or "und", m.name or "", _clean_uri(m.absolute_uri))
        for m in playlist.media
        if m.type == "SUBTITLES" and m.uri
    )
    uris = [audio_uri, *(v.uri for v in variants), *(t.uri for t in subtitles)]
    return HlsSource(audio_uri, variants, subtitles, earliest_expiry(u for u in uris if u))


def _clean_uri(uri: str) -> str:
    """Undo HTML escaping (`&amp;`) left by copying a playlist out of a web page."""
    return uri.replace("&amp;", "&")


def earliest_expiry(uris: Iterable[str]) -> int | None:
    """Smallest `expires=` Unix timestamp across signed URIs, if any."""
    stamps = [
        int(value)
        for uri in uris
        for value in urllib.parse.parse_qs(urllib.parse.urlsplit(uri).query).get("expires", [])
        if value.isdigit()
    ]
    return min(stamps, default=None)


def check_expiry(source: HlsSource, now: float | None = None) -> None:
    if source.expires is None:
        return
    if source.expires <= (time.time() if now is None else now):
        when = datetime.fromtimestamp(source.expires, tz=timezone.utc)
        raise HlsError(f"link expired at {when:%Y-%m-%d %H:%M} UTC; re-export the playlist")


def audio_input(source: HlsSource) -> str:
    """The audio-only rendition, else the lowest-bandwidth variant."""
    if source.audio_uri:
        return source.audio_uri
    if source.variants:
        return min(source.variants, key=lambda v: v.bandwidth).uri
    raise HlsError("playlist has no audio or video streams")


def join_webvtt(segments: list[str]) -> str:
    """Merge WebVTT segments into one file with a single header."""
    cues: list[str] = []
    previous: set[str] = set()
    for segment in segments:
        text = segment.replace("\r\n", "\n").lstrip("\ufeff")
        header, _, body = text.partition("\n\n")
        if not header.startswith("WEBVTT"):
            raise HlsError("subtitle segment is not WebVTT")
        blocks = [b for b in body.strip("\n").split("\n\n") if b]
        # HLS repeats cues that span a segment boundary
        cues.extend(b for b in blocks if b not in previous)
        previous = set(blocks)
    return "WEBVTT\n\n" + "\n\n".join(cues) + "\n"


def fetch_captions(
    source: HlsSource, out_dir: Path, stem: str
) -> tuple[list[Path], list[str]]:
    """Save each subtitle track as `<stem>.captions-<lang>.vtt`.

    Returns the files written and one warning per track that failed.
    """
    written: list[Path] = []
    warnings: list[str] = []
    used: set[str] = set()
    for track in source.subtitles:
        dest = out_dir / _caption_name(stem, track.language, used)
        try:
            text = _download_track(track.uri)
        except Exception as exc:
            warnings.append(_redact(f"captions {track.language}: {exc}"))
            continue
        part = dest.with_name(dest.name + ".part")
        try:
            part.write_text(text, encoding="utf-8")
            part.replace(dest)
        except BaseException:
            part.unlink(missing_ok=True)
            raise
        written.append(dest)
    return written, warnings


def _caption_name(stem: str, language: str, used: set[str]) -> str:
    base = f"{stem}.captions-{re.sub(r'[^A-Za-z0-9-]', '_', language)}"
    name, n = base, 1
    while name in used:
        n += 1
        name = f"{base}-{n}"
    used.add(name)
    return f"{name}.vtt"


def _to_url(uri: str) -> str:
    """Local paths become file:// URLs so urllib can read them."""
    return uri if urllib.parse.urlsplit(uri).scheme else Path(uri).as_uri()


def _fetch_text(url: str) -> str:
    with urllib.request.urlopen(url, timeout=HTTP_TIMEOUT) as response:
        return response.read().decode("utf-8-sig")


def _download_track(uri: str) -> str:
    url = _to_url(uri)
    playlist = m3u8.loads(_fetch_text(url), uri=url)
    if not playlist.segments:
        raise HlsError("subtitle playlist has no segments")
    return join_webvtt([_fetch_text(segment.absolute_uri) for segment in playlist.segments])


def fetch_audio(source: HlsSource, dest: Path) -> None:
    """Stream-copy the audio (no video) to `dest` as MP4/AAC.

    Writes to `<dest>.part` and renames on success. The part file is removed
    on any failure or interrupt, including segments that ffmpeg skipped and a
    result shorter than the playlist's total duration.
    """
    part = dest.with_name(dest.name + ".part")
    uri = audio_input(source)
    expected = _expected_or_fail(uri)
    cmd = [
        "ffmpeg", "-nostdin", "-v", "warning", "-y",
        "-protocol_whitelist", FFMPEG_PROTOCOLS,
        "-seg_max_retry", "2", "-rw_timeout", "30000000",
        "-i", uri,
        "-vn", "-c:a", "copy", "-f", "mp4", str(part),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
        if proc.returncode != 0:
            raise HlsError(_describe_ffmpeg_error(proc.stderr))
        # ffmpeg skips unreadable segments and still exits 0
        if _segments_skipped(proc.stderr):
            raise HlsError(
                _denied_message(proc.stderr)
                or "audio incomplete: segments failed to download"
            )
        _check_complete(expected, part)
        part.replace(dest)
    except BaseException:
        part.unlink(missing_ok=True)
        raise


def expected_duration(uri: str) -> float:
    """Total segment duration of the media playlist at `uri`."""
    url = _to_url(uri)
    playlist = m3u8.loads(_fetch_text(url), uri=url)
    return float(sum(segment.duration or 0 for segment in playlist.segments))


def _expected_or_fail(uri: str) -> float:
    try:
        return expected_duration(uri)
    except Exception as exc:
        raise HlsError(
            _redact(f"audio download failed: cannot confirm audio is complete: {exc}")
        ) from exc


def _segments_skipped(stderr: str) -> bool:
    """True when ffmpeg gave up on a segment; recovered retries only log failures."""
    return "failed too many times, skipping" in stderr


def _check_complete(expected: float, part: Path) -> None:
    got = audio.probe(part).duration
    if got < expected - MAX_SHORTFALL:
        raise HlsError(f"audio incomplete: got {got:.0f}s of {expected:.0f}s")


def _denied_message(stderr: str) -> str | None:
    if re.search(r"Server returned (40[13]|4XX)|HTTP error 40[13]", stderr):
        return "access denied (link expired or revoked)"
    return None


def _redact(text: str) -> str:
    """Hide query strings of URLs; signed links carry credentials."""
    return re.sub(r"(https?://[^\s?]*)\?\S*", r"\1?…", text)


def _describe_ffmpeg_error(stderr: str) -> str:
    # `-v warning` output ends with the final error, so take the last line
    denied = _denied_message(stderr)
    if denied:
        return denied
    lines = stderr.strip().splitlines()
    return _redact(f"audio download failed: {lines[-1] if lines else 'unknown error'}")
