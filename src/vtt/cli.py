"""Command-line entry point: transcribe every video and HLS playlist in a folder."""

import argparse
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

from mlx_whisper.tokenizer import LANGUAGES, TO_LANGUAGE_CODE

from vtt import audio, discover, export, hls, transcribe

DEFAULT_MODEL = "mlx-community/whisper-large-v3-mlx"
CACHE_DIRNAME = ".vtt-cache"
EPILOG = """\
outputs (in OUTPUT_DIR):
  <name>.txt/.srt/.vtt/.json, plus <name>.captions-<lang>.vtt for playlists

exit codes:
  0 ok, 1 some items failed, 2 usage error, 130 interrupted
"""


class UsageError(Exception):
    pass


@dataclass
class Summary:
    done: int = 0
    skipped: int = 0
    failed: list[tuple[str, str]] = field(default_factory=list)
    warnings: list[tuple[str, str]] = field(default_factory=list)


def log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def describe(exc: BaseException) -> str:
    if isinstance(exc, (hls.HlsError, audio.AudioError)):
        return str(exc) or type(exc).__name__
    return f"{type(exc).__name__}: {exc}"


def fmt_duration(seconds: float) -> str:
    total = int(round(seconds))
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}h{minutes:02d}m{secs:02d}s"
    if minutes:
        return f"{minutes}m{secs:02d}s"
    return f"{secs}s"


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="vtt",
        description="Transcribe every video, audio file and HLS playlist in a folder.",
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "input_dir", type=Path, help="folder of videos, audio files and HLS playlists (.m3u8/.m3u)"
    )
    parser.add_argument("output_dir", type=Path, help="folder for transcripts (created if missing)")
    parser.add_argument("--language", help="force a language code, e.g. en (default: auto-detect)")
    parser.add_argument(
        "--model", default=DEFAULT_MODEL, help=f"mlx-whisper model repo (default: {DEFAULT_MODEL})"
    )
    parser.add_argument(
        "--force", action="store_true", help="redo items whose transcripts already exist"
    )
    args = parser.parse_args(argv)
    if args.language:
        args.language = args.language.lower()
        if args.language not in LANGUAGES and args.language not in TO_LANGUAGE_CODE:
            parser.error(f"unknown language {args.language!r}; use a code (en) or name (english)")
    return args


def preflight(args: argparse.Namespace) -> list[Path]:
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            raise UsageError(f"{tool} not found on PATH (install with: brew install ffmpeg)")
    if not args.input_dir.is_dir():
        raise UsageError(f"input folder not found: {args.input_dir}")
    inputs = discover.find_inputs(args.input_dir)
    if not inputs:
        raise UsageError(f"no videos or playlists found in {args.input_dir}")
    try:
        args.output_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise UsageError(f"cannot create output folder {args.output_dir}: {exc}") from exc
    return inputs


def select_pending(
    inputs: list[Path], out_dir: Path, force: bool, summary: Summary
) -> list[Path]:
    """Drop items that clash by name or already have transcripts."""
    pending: list[Path] = []
    first_by_stem: dict[str, str] = {}
    for path in inputs:
        if path.stem in first_by_stem:
            reason = f"same name as {first_by_stem[path.stem]}"
            log(f"{path.name} … FAILED: {reason}")
            summary.failed.append((path.name, reason))
            continue
        first_by_stem[path.stem] = path.name
        if not force and export.outputs_exist(path.stem, out_dir):
            log(f"{path.name} … skipped (transcripts exist)")
            (out_dir / CACHE_DIRNAME / f"{path.stem}.m4a").unlink(missing_ok=True)
            summary.skipped += 1
            continue
        pending.append(path)
    return pending


def ingest(
    playlist: Path, out_dir: Path, cache: Path
) -> tuple[Path, str, list[str]]:
    """Cache a playlist's audio and save its captions.

    Returns (cached audio path, progress note, warnings). Cached audio from an
    earlier run is reused even after the link has expired.
    """
    source = hls.parse_master(playlist)
    cached = cache / f"{playlist.stem}.m4a"
    try:
        hls.check_expiry(source)
        expired = None
    except hls.HlsError as exc:
        if not cached.is_file():
            raise
        expired = describe(exc)

    # captions first: they are small and share the link's expiry
    notes: list[str] = []
    warnings: list[str] = []
    if expired:
        warnings.append(f"captions not fetched: {expired}")
    elif source.subtitles:
        written, warnings = hls.fetch_captions(source, out_dir, playlist.stem)
        prefix = f"{playlist.stem}.captions-"
        languages = [p.name.removeprefix(prefix).removesuffix(".vtt") for p in written]
        if languages:
            notes.append("captions " + ",".join(languages))

    if cached.is_file():
        notes.insert(0, "audio cached")
    else:
        cache.mkdir(parents=True, exist_ok=True)
        hls.fetch_audio(source, cached)
        notes.insert(0, f"audio {cached.stat().st_size / 1_000_000:.1f} MB")
    return cached, ", ".join(notes), warnings


def ingest_all(
    playlists: list[Path], out_dir: Path, cache: Path, summary: Summary
) -> dict[Path, Path]:
    """Phase 1: ingest every playlist; return playlist -> cached audio for the successes."""
    cached_audio: dict[Path, Path] = {}
    for i, playlist in enumerate(playlists, 1):
        label = f"[ingest {i}/{len(playlists)}] {playlist.name} …"
        try:
            cached, note, warnings = ingest(playlist, out_dir, cache)
        except Exception as exc:
            log(f"{label} FAILED: {describe(exc)}")
            summary.failed.append((playlist.name, describe(exc)))
            continue
        log(f"{label} {note}")
        for warning in warnings:
            log(f"  warning: {warning}")
            summary.warnings.append((playlist.name, warning))
        cached_audio[playlist] = cached
    return cached_audio


def transcribe_one(media: Path, stem: str, args: argparse.Namespace) -> str:
    """Probe, extract, transcribe and export one item; return a progress note."""
    info = audio.probe(media)
    with tempfile.TemporaryDirectory(prefix="vtt-") as tmp:
        wav = Path(tmp) / "audio.wav"
        audio.extract(media, wav)
        started = time.monotonic()
        result = transcribe.transcribe(wav, args.model, args.language)
        elapsed = time.monotonic() - started
    export.write_all(result, stem, args.output_dir)
    note = (
        f"done ({fmt_duration(info.duration)} audio in {fmt_duration(elapsed)}, "
        f"language {result.get('language') or '?'})"
    )
    if info.streams > 1:
        note += f"; used first of {info.streams} audio tracks"
    return note


def transcribe_all(
    work: list[Path], cached_audio: dict[Path, Path], args: argparse.Namespace, summary: Summary
) -> None:
    """Transcribe each item; playlists use their cached audio, which is then deleted."""
    for i, path in enumerate(work, 1):
        label = f"[{i}/{len(work)}] {path.name} …"
        log(f"{label} transcribing")
        try:
            note = transcribe_one(cached_audio.get(path, path), path.stem, args)
        except Exception as exc:
            log(f"{label} FAILED: {describe(exc)}")
            summary.failed.append((path.name, describe(exc)))
            continue
        log(f"{label} {note}")
        summary.done += 1
        if path in cached_audio:
            cached_audio[path].unlink(missing_ok=True)


def run(inputs: list[Path], args: argparse.Namespace, summary: Summary) -> None:
    """Ingest all playlists first (signed links expire), then transcribe everything."""
    out_dir = args.output_dir
    cache = out_dir / CACHE_DIRNAME
    pending = select_pending(inputs, out_dir, args.force, summary)
    playlists = [p for p in pending if discover.is_playlist(p)]
    cached_audio = ingest_all(playlists, out_dir, cache, summary)
    work = [p for p in pending if not discover.is_playlist(p) or p in cached_audio]
    if work:
        try:
            transcribe.load(args.model)
        except Exception as exc:
            log(f"vtt: model load failed: {describe(exc)}")
            summary.failed.extend((p.name, "model load failed") for p in work)
            work = []
    transcribe_all(work, cached_audio, args, summary)
    if cache.is_dir() and not any(cache.iterdir()):
        cache.rmdir()


def print_summary(summary: Summary) -> None:
    log(f"\n{summary.done} done, {summary.skipped} skipped, {len(summary.failed)} failed")
    for name, reason in summary.failed:
        log(f"  FAILED  {name}: {reason}")
    for name, message in summary.warnings:
        log(f"  warning {name}: {message}")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        inputs = preflight(args)
    except UsageError as exc:
        log(f"vtt: {exc}")
        return 2
    summary = Summary()
    try:
        run(inputs, args, summary)
    except KeyboardInterrupt:
        log("\ninterrupted; finished transcripts are kept, rerun to continue")
        print_summary(summary)
        return 130
    print_summary(summary)
    return 1 if summary.failed else 0
