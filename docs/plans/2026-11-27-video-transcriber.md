# Video Transcriber CLI Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `vtt INPUT_DIR OUTPUT_DIR`, a CLI that writes `.txt/.srt/.vtt/.json` Whisper transcripts for every video and HLS playlist at the top level of a folder.

**Architecture:** A `uv`-managed Python package in `src/vtt/` with one module per stage: discovery, HLS ingest, audio probe/extract (ffmpeg), transcription (mlx-whisper), export. `cli.py` runs two phases: download audio for all playlists first (signed links expire), then transcribe every item. Spec: `docs/specs/2026-11-27-video-transcriber-design.md`.

**Tech Stack:** Python 3.12, uv, hatchling, mlx-whisper 0.4.x, m3u8 6.x, ffmpeg/ffprobe (Homebrew), pytest.

---

> Where this plan's code differs from `src/vtt/`, the code is authoritative (review hardening was applied after the plan).

## Facts verified before writing this plan

- `mlx_whisper.transcribe(audio, *, path_or_hf_repo, verbose, language, ...)` returns a dict with `text`, `language`, `segments`.
- `mlx_whisper.writers.get_writer(fmt, output_dir)` returns a callable `writer(result, output_name, options=None)`. It writes `Path(output_dir) / output_name` **with `.with_suffix(ext)`**, so a dotted stem like `talk.final` would become `talk.txt`. `export.py` therefore always writes as `out` in a temp dir and renames.
- `options=None` is accepted by all writers. SRT output: `01:01:01,250 --> 01:01:02,000`. VTT: `00:00.000 --> 00:01.500`. TXT: one stripped segment per line.
- `m3u8.load(path)`: `.is_variant`, `.media` (`.type`, `.language`, `.name`, `.default == "YES"`, `.absolute_uri`), `.playlists` (`.stream_info.bandwidth`, `.absolute_uri`). Absolute file paths in URIs stay absolute. `m3u8.loads(text, uri=file_or_https_url)` resolves segment `absolute_uri` against that URL.
- ffmpeg refuses `https` URIs inside a local playlist unless given `-protocol_whitelist file,http,https,tcp,tls,crypto`.
- ffmpeg's HLS muxer cannot reliably emit subtitle renditions, so the test fixture writes the master and subtitle playlists by hand and uses ffmpeg only for audio/video segments.
- The Claude Code sandbox blocks all sockets, including localhost. Tests therefore use HLS playlists on disk: ffmpeg reads them via its `file` protocol, and `urllib` via `file://` URLs. The production code path is identical.

## File map

| File | Responsibility |
|---|---|
| `pyproject.toml` | Package metadata, `vtt` entry point, deps, pytest config |
| `src/vtt/__init__.py` | Package marker |
| `src/vtt/discover.py` | `find_inputs`, `is_playlist` |
| `src/vtt/audio.py` | `AudioInfo`, `AudioError`, `probe`, `extract` |
| `src/vtt/transcribe.py` | `transcribe` wrapper over mlx-whisper |
| `src/vtt/export.py` | `FORMATS`, `output_paths`, `outputs_exist`, `write_all` |
| `src/vtt/hls.py` | `HlsSource` & friends, `parse_master`, `check_expiry`, `audio_input`, `fetch_audio`, `join_webvtt`, `fetch_captions` |
| `src/vtt/cli.py` | Args, preflight, two-phase batch, progress, summary, exit codes |
| `tests/conftest.py` | `ffmpeg`, `make_video`, `make_hls` fixtures |
| `tests/fixtures/mux_master.m3u8` | Sanitized copy of a real Mux master playlist |
| `tests/test_*.py` | One test file per module, plus `test_cli.py`, `test_cli_hls.py`, `test_e2e.py` |
| `README.md` | Install and usage |


---

### Task 1: Scaffold the package

**Files:**
- Create: `pyproject.toml`, `src/vtt/__init__.py`, `tests/conftest.py`

- [ ] **Step 1: Write `pyproject.toml`**

```toml
[project]
name = "vtt"
version = "0.1.0"
description = "Transcribe a folder of videos and HLS playlists with mlx-whisper"
requires-python = ">=3.12"
dependencies = [
    "mlx-whisper>=0.4.3",
    "m3u8>=6.0",
]

[project.scripts]
vtt = "vtt.cli:main"

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[dependency-groups]
dev = ["pytest>=8"]

[tool.pytest.ini_options]
testpaths = ["tests"]
markers = ["slow: end-to-end test that downloads and runs a Whisper model"]
addopts = "-m 'not slow'"
```

- [ ] **Step 2: Write `src/vtt/__init__.py`**

```python
"""Transcribe a folder of videos and HLS playlists with mlx-whisper."""
```

- [ ] **Step 3: Write `tests/conftest.py`**

```python
import subprocess
from pathlib import Path

import pytest

VTT_SEGMENTS = [
    "WEBVTT\nX-TIMESTAMP-MAP=MPEGTS:900000,LOCAL:00:00:00.000\n\n"
    "00:00:00.500 --> 00:00:01.500\nhello there\n",
    "WEBVTT\nX-TIMESTAMP-MAP=MPEGTS:900000,LOCAL:00:00:00.000\n\n"
    "00:00:02.500 --> 00:00:03.500\nsecond cue\n",
]

TONE = "sine=frequency=440:sample_rate=44100:duration={seconds}"
PICTURE = "testsrc=size=160x120:rate=10:duration={seconds}"


def _run_ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", *args], check=True)


@pytest.fixture
def ffmpeg():
    """Run ffmpeg with the given arguments, failing the test on error."""
    return _run_ffmpeg


@pytest.fixture
def make_video():
    """Create a small test video, optionally without an audio track."""

    def _make(path: Path, seconds: int = 2, audio: bool = True) -> Path:
        args = ["-f", "lavfi", "-i", PICTURE.format(seconds=seconds)]
        maps = ["-map", "0:v"]
        codecs = ["-c:v", "libx264", "-pix_fmt", "yuv420p"]
        if audio:
            args += ["-f", "lavfi", "-i", TONE.format(seconds=seconds)]
            maps += ["-map", "1:a"]
            codecs += ["-c:a", "aac"]
        _run_ffmpeg(*args, *maps, *codecs, str(path))
        return path

    return _make


@pytest.fixture
def make_hls(tmp_path):
    """Write an HLS master playlist at `master` whose streams live on disk.

    Assets go in `tmp_path / f"{master.stem}-assets"`. The master references
    them by absolute path, mirroring a real master's absolute https URIs.
    """

    def _make(master: Path, audio_rendition: bool = True, subtitles: bool = True) -> Path:
        assets = tmp_path / f"{master.stem}-assets"
        assets.mkdir()
        hls_args = ["-f", "hls", "-hls_time", "1", "-hls_playlist_type", "vod"]

        _run_ffmpeg(
            "-f", "lavfi", "-i", PICTURE.format(seconds=4),
            "-f", "lavfi", "-i", TONE.format(seconds=4),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
            *hls_args, "-hls_segment_filename", str(assets / "vid_%03d.ts"),
            str(assets / "video.m3u8"),
        )
        lines = ["#EXTM3U", "#EXT-X-VERSION:5", "#EXT-X-INDEPENDENT-SEGMENTS"]
        stream_attrs = 'BANDWIDTH=200000,CODECS="mp4a.40.2,avc1.64000c"'

        if audio_rendition:
            _run_ffmpeg(
                "-f", "lavfi", "-i", TONE.format(seconds=4), "-c:a", "aac",
                *hls_args, "-hls_segment_filename", str(assets / "aud_%03d.ts"),
                str(assets / "audio.m3u8"),
            )
            lines.append(
                '#EXT-X-MEDIA:TYPE=AUDIO,GROUP-ID="aud",NAME="Default",DEFAULT=YES,'
                f'URI="{assets / "audio.m3u8"}"'
            )
            stream_attrs += ',AUDIO="aud"'

        if subtitles:
            entries = ""
            for i, segment in enumerate(VTT_SEGMENTS):
                (assets / f"sub_{i}.vtt").write_text(segment)
                entries += f"#EXTINF:2.0,\nsub_{i}.vtt\n"
            (assets / "subs.m3u8").write_text(
                "#EXTM3U\n#EXT-X-TARGETDURATION:2\n#EXT-X-PLAYLIST-TYPE:VOD\n"
                + entries
                + "#EXT-X-ENDLIST\n"
            )
            lines.append(
                '#EXT-X-MEDIA:TYPE=SUBTITLES,GROUP-ID="subs",NAME="English",LANGUAGE="en",'
                f'URI="{assets / "subs.m3u8"}"'
            )
            stream_attrs += ',SUBTITLES="subs"'

        lines += [f"#EXT-X-STREAM-INF:{stream_attrs}", str(assets / "video.m3u8")]
        master.write_text("\n".join(lines) + "\n")
        return master

    return _make
```

- [ ] **Step 4: Install dependencies and check the package imports**

Run: `uv sync && uv run python -c "import vtt, mlx_whisper, m3u8; print('ok')"`
Expected: dependency install output, then `ok`. `uv.lock` and `.venv/` are created.

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml uv.lock src/vtt/__init__.py tests/conftest.py
git commit -m "chore: scaffold vtt package with test fixtures"
```

---

### Task 2: Input discovery

**Files:**
- Create: `src/vtt/discover.py`
- Test: `tests/test_discover.py`

- [ ] **Step 1: Write the failing test**

```python
from pathlib import Path

from vtt.discover import find_inputs, is_playlist


def test_find_inputs_filters_and_sorts(tmp_path):
    for name in ["b.mp4", "A.MOV", "c.m3u8", "d.M3U", "e.mkv", "notes.txt", ".hidden.mp4"]:
        (tmp_path / name).touch()
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "nested.mp4").touch()
    (tmp_path / "folder.mp4").mkdir()

    assert [p.name for p in find_inputs(tmp_path)] == [
        "A.MOV", "b.mp4", "c.m3u8", "d.M3U", "e.mkv",
    ]


def test_is_playlist():
    assert is_playlist(Path("x.m3u8"))
    assert is_playlist(Path("x.M3U"))
    assert not is_playlist(Path("x.mp4"))
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_discover.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'vtt.discover'`

- [ ] **Step 3: Write `src/vtt/discover.py`**

```python
"""Find the videos and playlists to process in an input folder."""

from pathlib import Path

VIDEO_EXTS = frozenset({".mp4", ".mkv", ".mov", ".m4v", ".avi", ".webm"})
PLAYLIST_EXTS = frozenset({".m3u8", ".m3u"})


def is_playlist(path: Path) -> bool:
    return path.suffix.lower() in PLAYLIST_EXTS


def find_inputs(directory: Path) -> list[Path]:
    """Top-level, non-hidden video and playlist files, sorted by name."""
    return sorted(
        (
            p
            for p in directory.iterdir()
            if p.is_file()
            and not p.name.startswith(".")
            and p.suffix.lower() in VIDEO_EXTS | PLAYLIST_EXTS
        ),
        key=lambda p: p.name,
    )
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_discover.py -v`
Expected: 2 passed

- [ ] **Step 5: Commit**

```bash
git add src/vtt/discover.py tests/test_discover.py
git commit -m "feat: discover top-level videos and playlists"
```

---

### Task 3: Audio probe and extraction

**Files:**
- Create: `src/vtt/audio.py`
- Test: `tests/test_audio.py`

- [ ] **Step 1: Write the failing tests**

```python
import json
import subprocess

import pytest

from vtt.audio import AudioError, extract, probe


def stream_info(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "stream=codec_name,sample_rate,channels", "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout
    return json.loads(out)["streams"][0]


def test_probe_reports_audio_stream_and_duration(tmp_path, make_video):
    info = probe(make_video(tmp_path / "a.mp4", seconds=2))
    assert info.streams == 1
    assert 1.5 < info.duration < 2.5


def test_probe_rejects_video_without_audio(tmp_path, make_video):
    with pytest.raises(AudioError, match="no audio track"):
        probe(make_video(tmp_path / "silent.mp4", audio=False))


def test_probe_rejects_unreadable_file(tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video")
    with pytest.raises(AudioError, match="ffprobe failed"):
        probe(bad)


def test_extract_writes_16k_mono_pcm(tmp_path, make_video):
    wav = tmp_path / "out.wav"
    extract(make_video(tmp_path / "a.mp4"), wav)
    info = stream_info(wav)
    assert info["codec_name"] == "pcm_s16le"
    assert info["sample_rate"] == "16000"
    assert info["channels"] == 1
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_audio.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'vtt.audio'`

- [ ] **Step 3: Write `src/vtt/audio.py`**

```python
"""Inspect and extract audio with ffprobe/ffmpeg."""

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

WAV_HEADER_BYTES = 44


class AudioError(Exception):
    pass


@dataclass(frozen=True)
class AudioInfo:
    streams: int
    duration: float


def _last_line(stderr: str) -> str:
    lines = stderr.strip().splitlines()
    return lines[-1] if lines else "unknown error"


def probe(media: Path) -> AudioInfo:
    """Count audio streams and read the duration; raise if there is no audio."""
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a",
         "-show_entries", "stream=index:format=duration", "-of", "json", str(media)],
        capture_output=True, text=True,
    )
    if proc.returncode != 0:
        raise AudioError(f"ffprobe failed: {_last_line(proc.stderr)}")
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
        raise AudioError(f"ffmpeg failed: {_last_line(proc.stderr)}")
    if not wav.is_file() or wav.stat().st_size <= WAV_HEADER_BYTES:
        raise AudioError("extracted audio is empty")
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_audio.py -v`
Expected: 4 passed

- [ ] **Step 5: Commit**

```bash
git add src/vtt/audio.py tests/test_audio.py
git commit -m "feat: probe and extract audio with ffmpeg"
```

---

### Task 4: Transcription wrapper

**Files:**
- Create: `src/vtt/transcribe.py`
- Test: `tests/test_transcribe.py`

- [ ] **Step 1: Write the failing test**

```python
import mlx_whisper

from vtt import transcribe


def test_transcribe_forwards_arguments(monkeypatch, tmp_path):
    seen = {}

    def fake(audio, **kwargs):
        seen.update(audio=audio, **kwargs)
        return {"text": " hi", "language": "en", "segments": []}

    monkeypatch.setattr(mlx_whisper, "transcribe", fake)
    result = transcribe.transcribe(tmp_path / "a.wav", "repo/model", "en")

    assert result["text"] == " hi"
    assert seen == {
        "audio": str(tmp_path / "a.wav"),
        "path_or_hf_repo": "repo/model",
        "language": "en",
        "verbose": False,
    }
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_transcribe.py -v`
Expected: FAIL with `ImportError: cannot import name 'transcribe' from 'vtt'`

- [ ] **Step 3: Write `src/vtt/transcribe.py`**

```python
"""Speech-to-text with mlx-whisper on the Apple GPU."""

from pathlib import Path

import mlx_whisper


def transcribe(wav: Path, model: str, language: str | None) -> dict:
    """Return mlx-whisper's result dict (text, language, segments).

    `language=None` auto-detects. `verbose=False` shows a progress bar only.
    """
    return mlx_whisper.transcribe(
        str(wav), path_or_hf_repo=model, language=language, verbose=False
    )
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_transcribe.py -v`
Expected: 1 passed

- [ ] **Step 5: Commit**

```bash
git add src/vtt/transcribe.py tests/test_transcribe.py
git commit -m "feat: wrap mlx-whisper transcription"
```

---

### Task 5: Export the four formats

**Files:**
- Create: `src/vtt/export.py`
- Test: `tests/test_export.py`

- [ ] **Step 1: Write the failing tests**

```python
import json

from vtt.export import outputs_exist, write_all

RESULT = {
    "text": " Hello there. Bye.",
    "language": "en",
    "segments": [
        {"id": 0, "start": 0.0, "end": 1.5, "text": " Hello there."},
        {"id": 1, "start": 3661.25, "end": 3662.0, "text": " Bye."},
    ],
}


def test_write_all_writes_four_formats(tmp_path):
    # dotted stem guards against the writers' with_suffix behaviour
    write_all(RESULT, "talk.final", tmp_path)

    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "talk.final.json", "talk.final.srt", "talk.final.txt", "talk.final.vtt",
    ]
    assert (tmp_path / "talk.final.txt").read_text() == "Hello there.\nBye.\n"
    srt = (tmp_path / "talk.final.srt").read_text()
    assert "00:00:00,000 --> 00:00:01,500" in srt
    assert "01:01:01,250 --> 01:01:02,000" in srt
    vtt = (tmp_path / "talk.final.vtt").read_text()
    assert vtt.startswith("WEBVTT")
    assert "00:00.000 --> 00:01.500" in vtt
    assert json.loads((tmp_path / "talk.final.json").read_text())["language"] == "en"


def test_outputs_exist_requires_all_four(tmp_path):
    assert not outputs_exist("talk", tmp_path)
    write_all(RESULT, "talk", tmp_path)
    assert outputs_exist("talk", tmp_path)
    (tmp_path / "talk.srt").unlink()
    assert not outputs_exist("talk", tmp_path)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_export.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'vtt.export'`

- [ ] **Step 3: Write `src/vtt/export.py`**

```python
"""Write transcripts as txt/srt/vtt/json, atomically per file."""

import os
import tempfile
from pathlib import Path

from mlx_whisper.writers import get_writer

FORMATS = ("txt", "srt", "vtt", "json")


def output_paths(stem: str, out_dir: Path) -> list[Path]:
    return [out_dir / f"{stem}.{ext}" for ext in FORMATS]


def outputs_exist(stem: str, out_dir: Path) -> bool:
    return all(p.is_file() for p in output_paths(stem, out_dir))


def write_all(result: dict, stem: str, out_dir: Path) -> None:
    """Write every format into a temp dir inside out_dir, then move each into place.

    The writers apply `with_suffix` to the output name, so they always write
    `out.<ext>` and the rename restores the real stem.
    """
    with tempfile.TemporaryDirectory(dir=out_dir, prefix=".vtt-export-") as tmp:
        for ext in FORMATS:
            get_writer(ext, tmp)(result, "out")
        for ext, dest in zip(FORMATS, output_paths(stem, out_dir)):
            os.replace(Path(tmp) / f"out.{ext}", dest)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_export.py -v`
Expected: 2 passed

- [ ] **Step 5: Commit**

```bash
git add src/vtt/export.py tests/test_export.py
git commit -m "feat: export transcripts in four formats"
```

---

### Task 6: HLS master parsing and expiry

**Files:**
- Create: `src/vtt/hls.py`, `tests/fixtures/mux_master.m3u8`
- Test: `tests/test_hls_parse.py`

- [ ] **Step 1: Write the fixture `tests/fixtures/mux_master.m3u8`**

A real Mux master with hosts, IDs and signatures replaced.

```
#EXTM3U
#EXT-X-VERSION:5
#EXT-X-INDEPENDENT-SEGMENTS

#EXT-X-MEDIA:TYPE=SUBTITLES,GROUP-ID="sub1",CHARACTERISTICS="public.accessibility.transcribes-spoken-dialog",NAME="English (generated)",AUTOSELECT=YES,DEFAULT=NO,FORCED=NO,LANGUAGE="en",URI="https://cdn.example.com/sub-en/subtitles.m3u8?cdn=edgemv&expires=1795809600&skid=default&signature=REDACTED"
#EXT-X-MEDIA:TYPE=SUBTITLES,GROUP-ID="sub1",CHARACTERISTICS="public.accessibility.transcribes-spoken-dialog",NAME="Español",AUTOSELECT=YES,DEFAULT=NO,FORCED=NO,LANGUAGE="es",URI="https://cdn.example.com/sub-es/subtitles.m3u8?cdn=edgemv&expires=1795809600&skid=default&signature=REDACTED"
#EXT-X-MEDIA:TYPE=AUDIO,GROUP-ID="audio-hi-0",NAME="Default",CHANNELS="2",AUTOSELECT=YES,DEFAULT=YES,LANGUAGE="und",URI="https://cdn.example.com/audio/rendition.m3u8?cdn=edgemv&expires=1795809600&skid=default&signature=REDACTED"
#EXT-X-STREAM-INF:BANDWIDTH=3119600,AVERAGE-BANDWIDTH=3119600,CODECS="mp4a.40.2,avc1.64002a",AUDIO="audio-hi-0",RESOLUTION=1920x1080,CLOSED-CAPTIONS=NONE,SUBTITLES="sub1"
https://cdn.example.com/v1080/rendition.m3u8?cdn=edgemv&expires=1795809600&skid=default&signature=REDACTED
#EXT-X-STREAM-INF:BANDWIDTH=1610400,AVERAGE-BANDWIDTH=1610400,CODECS="mp4a.40.2,avc1.640020",AUDIO="audio-hi-0",RESOLUTION=1280x720,CLOSED-CAPTIONS=NONE,SUBTITLES="sub1"
https://cdn.example.com/v720/rendition.m3u8?cdn=edgemv&expires=1795809600&skid=default&signature=REDACTED
#EXT-X-STREAM-INF:BANDWIDTH=760100,AVERAGE-BANDWIDTH=760100,CODECS="mp4a.40.2,avc1.64001f",AUDIO="audio-hi-0",RESOLUTION=854x480,CLOSED-CAPTIONS=NONE,SUBTITLES="sub1"
https://cdn.example.com/v480/rendition.m3u8?cdn=edgemv&expires=1795809600&skid=default&signature=REDACTED
#EXT-X-STREAM-INF:BANDWIDTH=335500,AVERAGE-BANDWIDTH=335500,CODECS="mp4a.40.2,avc1.64001e",AUDIO="audio-hi-0",RESOLUTION=480x270,CLOSED-CAPTIONS=NONE,SUBTITLES="sub1"
https://cdn.example.com/v270/rendition.m3u8?cdn=edgemv&expires=1795809600&skid=default&signature=REDACTED
```

- [ ] **Step 2: Write the failing tests**

```python
from pathlib import Path

import pytest

from vtt import hls

FIXTURE = Path(__file__).parent / "fixtures" / "mux_master.m3u8"

NO_AUDIO_RENDITION = """#EXTM3U
#EXT-X-VERSION:3
#EXT-X-STREAM-INF:BANDWIDTH=900000
https://cdn.example.com/high.m3u8?expires=2000000000
#EXT-X-STREAM-INF:BANDWIDTH=100000
https://cdn.example.com/low.m3u8?expires=1900000000
"""

MEDIA_PLAYLIST = """#EXTM3U
#EXT-X-TARGETDURATION:10
#EXTINF:10.0,
seg0.ts
#EXT-X-ENDLIST
"""


def write(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text)
    return path


def test_parse_mux_master():
    source = hls.parse_master(FIXTURE)
    assert source.audio_uri.startswith("https://cdn.example.com/audio/rendition.m3u8?")
    assert [v.bandwidth for v in source.variants] == [3119600, 1610400, 760100, 335500]
    assert [(t.language, t.name) for t in source.subtitles] == [
        ("en", "English (generated)"),
        ("es", "Español"),
    ]
    assert source.subtitles[0].uri.startswith("https://cdn.example.com/sub-en/")
    assert source.expires == 1795809600


def test_audio_input_prefers_audio_rendition():
    source = hls.parse_master(FIXTURE)
    assert hls.audio_input(source) == source.audio_uri


def test_audio_input_falls_back_to_lowest_bandwidth_variant(tmp_path):
    source = hls.parse_master(write(tmp_path, "v.m3u8", NO_AUDIO_RENDITION))
    assert source.audio_uri is None
    assert hls.audio_input(source) == "https://cdn.example.com/low.m3u8?expires=1900000000"


def test_expires_is_earliest_across_uris(tmp_path):
    source = hls.parse_master(write(tmp_path, "v.m3u8", NO_AUDIO_RENDITION))
    assert source.expires == 1900000000


def test_rejects_plain_media_list(tmp_path):
    with pytest.raises(hls.HlsError, match="not an HLS playlist"):
        hls.parse_master(write(tmp_path, "list.m3u", "/music/a.mp3\n/music/b.mp3\n"))


def test_rejects_media_playlist(tmp_path):
    with pytest.raises(hls.HlsError, match="not an HLS master playlist"):
        hls.parse_master(write(tmp_path, "media.m3u8", MEDIA_PLAYLIST))


def test_check_expiry():
    source = hls.parse_master(FIXTURE)
    hls.check_expiry(source, now=1795809599)
    with pytest.raises(hls.HlsError, match="link expired at 2026-11-27 20:00 UTC"):
        hls.check_expiry(source, now=1795809600)


def test_html_escaped_ampersands_are_unescaped(tmp_path):
    escaped = FIXTURE.read_text().replace("&", "&amp;")
    source = hls.parse_master(write(tmp_path, "escaped.m3u8", escaped))
    assert "&amp;" not in source.audio_uri
    assert all("&amp;" not in t.uri for t in source.subtitles)
    assert all("&amp;" not in v.uri for v in source.variants)
    assert source.expires == 1795809600


def test_check_expiry_without_expires_param_passes():
    source = hls.HlsSource(audio_uri="https://x/a.m3u8", variants=(), subtitles=(), expires=None)
    hls.check_expiry(source, now=10**12)
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `uv run pytest tests/test_hls_parse.py -v`
Expected: FAIL with `ImportError: cannot import name 'hls' from 'vtt'`

- [ ] **Step 4: Write `src/vtt/hls.py` (parsing and expiry)**

```python
"""Parse HLS master playlists and download their audio and subtitle tracks."""

import html
import time
import urllib.parse
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import m3u8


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
    audio = next((m for m in audios if m.default == "YES"), audios[0] if audios else None)
    audio_uri = _clean_uri(audio.absolute_uri) if audio else None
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
    return html.unescape(uri)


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
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `uv run pytest tests/test_hls_parse.py -v`
Expected: 9 passed

- [ ] **Step 6: Commit (check the fixture is not git-ignored)**

```bash
git add src/vtt/hls.py tests/test_hls_parse.py tests/fixtures/mux_master.m3u8
git status --short tests/fixtures
```
Expected: `A  tests/fixtures/mux_master.m3u8`. Then:
```bash
git commit -m "feat: parse HLS master playlists and detect expired links"
```

---

### Task 7: HLS caption download

**Files:**
- Modify: `src/vtt/hls.py` (append functions and imports)
- Test: `tests/test_hls_captions.py`

- [ ] **Step 1: Write the failing tests**

```python
import pytest

from vtt import hls
from conftest import VTT_SEGMENTS


def test_join_webvtt_keeps_one_header_and_all_cues():
    joined = hls.join_webvtt(VTT_SEGMENTS)
    assert joined.startswith("WEBVTT\n\n")
    assert joined.count("WEBVTT") == 1
    assert "X-TIMESTAMP-MAP" not in joined
    assert joined.index("hello there") < joined.index("second cue")
    assert joined.endswith("second cue\n")


def test_join_webvtt_rejects_non_webvtt():
    with pytest.raises(hls.HlsError, match="not WebVTT"):
        hls.join_webvtt(["1\n00:00:00,000 --> 00:00:01,000\nsrt text\n"])


def test_fetch_captions_writes_joined_track(tmp_path, make_hls):
    source = hls.parse_master(make_hls(tmp_path / "talk.m3u8"))
    out = tmp_path / "out"
    out.mkdir()

    written, warnings = hls.fetch_captions(source, out, "talk")

    assert written == [out / "talk.captions-en.vtt"]
    assert warnings == []
    text = written[0].read_text()
    assert "hello there" in text and "second cue" in text
    assert not list(out.glob("*.part"))


def test_fetch_captions_suffixes_duplicate_languages(tmp_path, make_hls):
    track = hls.parse_master(make_hls(tmp_path / "talk.m3u8")).subtitles[0]
    source = hls.HlsSource(None, (), (track, track), None)

    written, _ = hls.fetch_captions(source, tmp_path, "talk")

    assert [p.name for p in written] == ["talk.captions-en.vtt", "talk.captions-en-2.vtt"]


def test_fetch_captions_reports_failed_track_as_warning(tmp_path):
    missing = hls.SubtitleTrack("es", "Español", str(tmp_path / "missing.m3u8"))
    source = hls.HlsSource(None, (), (missing,), None)

    written, warnings = hls.fetch_captions(source, tmp_path, "talk")

    assert written == []
    assert len(warnings) == 1 and warnings[0].startswith("captions es: ")
```

`from conftest import VTT_SEGMENTS` works because pytest puts the `tests/` rootdir on `sys.path` (default `prepend` import mode, no `__init__.py`).

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_hls_captions.py -v`
Expected: FAIL with `AttributeError: module 'vtt.hls' has no attribute 'join_webvtt'`

- [ ] **Step 3: Add imports to the top of `src/vtt/hls.py`**

Replace the import block with:

```python
import html
import time
import urllib.parse
import urllib.request
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import m3u8

HTTP_TIMEOUT = 60
```

- [ ] **Step 4: Append caption functions to `src/vtt/hls.py`**

```python
def join_webvtt(segments: list[str]) -> str:
    """Merge WebVTT segments into one file with a single header."""
    cues = []
    for segment in segments:
        text = segment.replace("\r\n", "\n").lstrip("\ufeff")
        header, _, body = text.partition("\n\n")
        if not header.startswith("WEBVTT"):
            raise HlsError("subtitle segment is not WebVTT")
        body = body.strip("\n")
        if body:
            cues.append(body)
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
        except (OSError, ValueError, HlsError) as exc:
            warnings.append(f"captions {track.language}: {exc}")
            continue
        part = dest.with_name(dest.name + ".part")
        part.write_text(text, encoding="utf-8")
        part.replace(dest)
        written.append(dest)
    return written, warnings


def _caption_name(stem: str, language: str, used: set[str]) -> str:
    base = f"{stem}.captions-{language}"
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
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `uv run pytest tests/test_hls_captions.py tests/test_hls_parse.py -v`
Expected: 14 passed

- [ ] **Step 6: Commit**

```bash
git add src/vtt/hls.py tests/test_hls_captions.py
git commit -m "feat: download and join HLS subtitle tracks"
```

---

### Task 8: HLS audio download

**Files:**
- Modify: `src/vtt/hls.py` (add `import subprocess`, constant, functions)
- Test: `tests/test_hls_audio.py`

- [ ] **Step 1: Write the failing tests**

```python
import pytest

from vtt import audio, hls


def test_fetch_audio_from_audio_rendition(tmp_path, make_hls):
    source = hls.parse_master(make_hls(tmp_path / "talk.m3u8"))
    dest = tmp_path / "talk.m4a"

    hls.fetch_audio(source, dest)

    info = audio.probe(dest)
    assert info.streams == 1
    assert 3.5 < info.duration < 4.5
    assert not (tmp_path / "talk.m4a.part").exists()


def test_fetch_audio_falls_back_to_variant(tmp_path, make_hls):
    source = hls.parse_master(make_hls(tmp_path / "talk.m3u8", audio_rendition=False))
    assert source.audio_uri is None
    dest = tmp_path / "talk.m4a"

    hls.fetch_audio(source, dest)

    assert audio.probe(dest).streams == 1


def test_fetch_audio_failure_leaves_nothing_behind(tmp_path):
    source = hls.HlsSource(str(tmp_path / "missing.m3u8"), (), (), None)
    dest = tmp_path / "talk.m4a"

    with pytest.raises(hls.HlsError, match="audio download failed"):
        hls.fetch_audio(source, dest)

    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "stderr",
    [
        "https://x/a.m3u8: Server returned 403 Forbidden (access denied)",
        "https://x/a.m3u8: Server returned 4XX Client Error, but not one of 40{0,1,3,4}",
    ],
)
def test_http_denied_maps_to_access_denied(stderr):
    assert hls._describe_ffmpeg_error(stderr) == "access denied (link expired or revoked)"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_hls_audio.py -v`
Expected: FAIL with `AttributeError: module 'vtt.hls' has no attribute 'fetch_audio'`

- [ ] **Step 3: Update the import block of `src/vtt/hls.py`**

```python
import html
import subprocess
import time
import urllib.parse
import urllib.request
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import m3u8

HTTP_TIMEOUT = 60
# needed for a local playlist that references https segments
FFMPEG_PROTOCOLS = "file,http,https,tcp,tls,crypto"
```

- [ ] **Step 4: Append audio download functions to `src/vtt/hls.py`**

```python
def fetch_audio(source: HlsSource, dest: Path) -> None:
    """Stream-copy the audio (no video) to `dest` as MP4/AAC.

    Writes to `<dest>.part` and renames on success; the part file is removed
    on any failure or interrupt.
    """
    part = dest.with_name(dest.name + ".part")
    cmd = [
        "ffmpeg", "-nostdin", "-v", "error", "-y",
        "-protocol_whitelist", FFMPEG_PROTOCOLS,
        "-i", audio_input(source),
        "-vn", "-c:a", "copy", "-f", "mp4", str(part),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    if proc.returncode != 0:
        part.unlink(missing_ok=True)
        raise HlsError(_describe_ffmpeg_error(proc.stderr))
    part.replace(dest)


def _describe_ffmpeg_error(stderr: str) -> str:
    if "Server returned 403" in stderr or "Server returned 4XX" in stderr:
        return "access denied (link expired or revoked)"
    lines = stderr.strip().splitlines()
    return f"audio download failed: {lines[-1] if lines else 'unknown error'}"
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `uv run pytest tests/test_hls_audio.py -v`
Expected: 5 passed

- [ ] **Step 6: Commit**

```bash
git add src/vtt/hls.py tests/test_hls_audio.py
git commit -m "feat: download HLS audio rendition with ffmpeg"
```

---

### Task 9: CLI for local videos

**Files:**
- Create: `src/vtt/cli.py`
- Test: `tests/test_cli.py`

- [ ] **Step 1: Write the failing tests**

```python
import pytest

from vtt import cli, transcribe

FAKE_RESULT = {
    "text": " hello world",
    "language": "en",
    "segments": [{"id": 0, "start": 0.0, "end": 1.0, "text": " hello world"}],
}


@pytest.fixture
def calls(monkeypatch):
    """Replace the model with a fake; records (event, ...) tuples in order."""
    log = []

    def fake(wav, model, language):
        assert wav.is_file()
        log.append(("transcribe", model, language))
        return FAKE_RESULT

    monkeypatch.setattr(transcribe, "transcribe", fake)
    return log


@pytest.fixture
def dirs(tmp_path):
    inp = tmp_path / "in"
    inp.mkdir()
    return inp, tmp_path / "out"


def test_transcribes_every_video(dirs, make_video, calls):
    inp, out = dirs
    make_video(inp / "a.mp4")
    make_video(inp / "b.MOV")

    assert cli.main([str(inp), str(out)]) == 0

    for stem in ("a", "b"):
        for ext in ("txt", "srt", "vtt", "json"):
            assert (out / f"{stem}.{ext}").is_file()
    assert (out / "a.txt").read_text() == "hello world\n"
    assert calls == [("transcribe", cli.DEFAULT_MODEL, None)] * 2


def test_passes_language_and_model(dirs, make_video, calls):
    inp, out = dirs
    make_video(inp / "a.mp4")

    assert cli.main([str(inp), str(out), "--language", "en", "--model", "x/y"]) == 0

    assert calls == [("transcribe", "x/y", "en")]


def test_skips_existing_unless_forced(dirs, make_video, calls, capsys):
    inp, out = dirs
    make_video(inp / "a.mp4")

    assert cli.main([str(inp), str(out)]) == 0
    assert cli.main([str(inp), str(out)]) == 0
    assert len(calls) == 1
    assert "skipped" in capsys.readouterr().err

    assert cli.main([str(inp), str(out), "--force"]) == 0
    assert len(calls) == 2


def test_failed_video_does_not_stop_batch(dirs, make_video, calls, capsys):
    inp, out = dirs
    make_video(inp / "a.mp4", audio=False)
    make_video(inp / "b.mp4")

    assert cli.main([str(inp), str(out)]) == 1

    assert not (out / "a.txt").exists()
    assert (out / "b.txt").is_file()
    err = capsys.readouterr().err
    assert "a.mp4" in err and "no audio track" in err
    assert "1 done, 0 skipped, 1 failed" in err


def test_transcription_error_is_reported(dirs, make_video, monkeypatch, capsys):
    inp, out = dirs
    make_video(inp / "a.mp4")

    def boom(wav, model, language):
        raise RuntimeError("model exploded")

    monkeypatch.setattr(transcribe, "transcribe", boom)

    assert cli.main([str(inp), str(out)]) == 1
    assert "model exploded" in capsys.readouterr().err


def test_same_stem_fails_later_input(dirs, make_video, calls, capsys):
    inp, out = dirs
    make_video(inp / "a.mkv")
    make_video(inp / "a.mp4")

    assert cli.main([str(inp), str(out)]) == 1

    assert len(calls) == 1
    assert "same name as a.mkv" in capsys.readouterr().err


def test_keyboard_interrupt_exits_130_and_leaves_no_temp_files(dirs, make_video, monkeypatch):
    inp, out = dirs
    make_video(inp / "a.mp4")

    def interrupt(wav, model, language):
        raise KeyboardInterrupt

    monkeypatch.setattr(transcribe, "transcribe", interrupt)

    assert cli.main([str(inp), str(out)]) == 130
    assert list(out.iterdir()) == []


def test_missing_input_dir_exits_2(tmp_path):
    assert cli.main([str(tmp_path / "nope"), str(tmp_path / "out")]) == 2


def test_empty_input_dir_exits_2(dirs, capsys):
    inp, out = dirs
    assert cli.main([str(inp), str(out)]) == 2
    assert "no videos or playlists" in capsys.readouterr().err


def test_missing_ffmpeg_exits_2(dirs, make_video, monkeypatch, capsys):
    inp, out = dirs
    make_video(inp / "a.mp4")
    monkeypatch.setattr(cli.shutil, "which", lambda name: None)

    assert cli.main([str(inp), str(out)]) == 2
    assert "ffmpeg not found" in capsys.readouterr().err


def test_fmt_duration():
    assert cli.fmt_duration(38.4) == "38s"
    assert cli.fmt_duration(252) == "4m12s"
    assert cli.fmt_duration(3725) == "1h02m05s"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_cli.py -v`
Expected: FAIL with `ImportError: cannot import name 'cli' from 'vtt'`

- [ ] **Step 3: Write `src/vtt/cli.py`**

```python
"""Command-line entry point: transcribe every video and HLS playlist in a folder."""

import argparse
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

from vtt import audio, discover, export, transcribe

DEFAULT_MODEL = "mlx-community/whisper-large-v3-mlx"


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
    return str(exc) or type(exc).__name__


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
        prog="vtt", description="Transcribe every video and HLS playlist in a folder."
    )
    parser.add_argument("input_dir", type=Path, help="folder containing videos / .m3u8 files")
    parser.add_argument("output_dir", type=Path, help="folder for transcripts (created if missing)")
    parser.add_argument("--language", help="force a language code, e.g. en (default: auto-detect)")
    parser.add_argument(
        "--model", default=DEFAULT_MODEL, help=f"mlx-whisper model repo (default: {DEFAULT_MODEL})"
    )
    parser.add_argument(
        "--force", action="store_true", help="redo items whose transcripts already exist"
    )
    return parser.parse_args(argv)


def preflight(args: argparse.Namespace) -> list[Path]:
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            raise UsageError(f"{tool} not found on PATH (install with: brew install ffmpeg)")
    if not args.input_dir.is_dir():
        raise UsageError(f"input folder not found: {args.input_dir}")
    inputs = discover.find_inputs(args.input_dir)
    if not inputs:
        raise UsageError(f"no videos or playlists found in {args.input_dir}")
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
            summary.skipped += 1
            continue
        pending.append(path)
    return pending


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
    pending = select_pending(inputs, args.output_dir, args.force, summary)
    transcribe_all(pending, {}, args, summary)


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
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = Summary()
    try:
        run(inputs, args, summary)
    except KeyboardInterrupt:
        log("\ninterrupted; finished transcripts are kept, rerun to continue")
        return 130
    print_summary(summary)
    return 1 if summary.failed else 0
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_cli.py -v`
Expected: 11 passed

- [ ] **Step 5: Commit**

```bash
git add src/vtt/cli.py tests/test_cli.py
git commit -m "feat: add vtt CLI for folders of videos"
```

---

### Task 10: CLI HLS ingest phase

**Files:**
- Modify: `src/vtt/cli.py` (imports, new constant, new `ingest`/`ingest_all`, replace `run`)
- Test: `tests/test_cli_hls.py`

- [ ] **Step 1: Write the failing tests**

```python
import shutil

import pytest

from vtt import cli, hls, transcribe

FAKE_RESULT = {
    "text": " hello world",
    "language": "en",
    "segments": [{"id": 0, "start": 0.0, "end": 1.0, "text": " hello world"}],
}

EXPIRED_MASTER = """#EXTM3U
#EXT-X-VERSION:5
#EXT-X-MEDIA:TYPE=AUDIO,GROUP-ID="a",NAME="Default",DEFAULT=YES,URI="https://cdn.example.com/a.m3u8?expires=1000000000"
#EXT-X-MEDIA:TYPE=SUBTITLES,GROUP-ID="s",NAME="English",LANGUAGE="en",URI="https://cdn.example.com/s.m3u8?expires=1000000000"
#EXT-X-STREAM-INF:BANDWIDTH=100000,AUDIO="a",SUBTITLES="s"
https://cdn.example.com/v.m3u8?expires=1000000000
"""


@pytest.fixture
def calls(monkeypatch):
    """Fake model plus a spy on fetch_audio; records events in order."""
    log = []

    def fake(wav, model, language):
        log.append(("transcribe",))
        return FAKE_RESULT

    real_fetch = hls.fetch_audio

    def spy_fetch(source, dest):
        log.append(("fetch", dest.name))
        real_fetch(source, dest)

    monkeypatch.setattr(transcribe, "transcribe", fake)
    monkeypatch.setattr(hls, "fetch_audio", spy_fetch)
    return log


@pytest.fixture
def dirs(tmp_path):
    inp = tmp_path / "in"
    inp.mkdir()
    return inp, tmp_path / "out"


def test_playlist_is_ingested_and_transcribed(dirs, make_hls, calls):
    inp, out = dirs
    make_hls(inp / "talk.m3u8")

    assert cli.main([str(inp), str(out)]) == 0

    for ext in ("txt", "srt", "vtt", "json"):
        assert (out / f"talk.{ext}").is_file()
    captions = (out / "talk.captions-en.vtt").read_text()
    assert captions.count("WEBVTT") == 1 and "second cue" in captions
    assert not (out / ".vtt-cache").exists()


def test_all_playlists_ingest_before_any_transcription(dirs, make_hls, make_video, calls):
    inp, out = dirs
    make_hls(inp / "a.m3u8")
    make_video(inp / "b.mp4")
    make_hls(inp / "c.m3u8")

    assert cli.main([str(inp), str(out)]) == 0

    assert [event[0] for event in calls] == [
        "fetch", "fetch", "transcribe", "transcribe", "transcribe",
    ]


def test_expired_playlist_fails_without_network(dirs, calls, capsys):
    inp, out = dirs
    (inp / "old.m3u8").write_text(EXPIRED_MASTER)

    assert cli.main([str(inp), str(out)]) == 1

    assert calls == []
    assert "link expired at 2001-09-09 01:46 UTC" in capsys.readouterr().err


def test_cached_audio_is_used_after_expiry(dirs, calls, ffmpeg, capsys):
    inp, out = dirs
    (inp / "old.m3u8").write_text(EXPIRED_MASTER)
    cache = out / ".vtt-cache"
    cache.mkdir(parents=True)
    ffmpeg("-f", "lavfi", "-i", "sine=frequency=440:duration=2", "-c:a", "aac",
           str(cache / "old.m4a"))

    assert cli.main([str(inp), str(out)]) == 0

    assert calls == [("transcribe",)]
    assert (out / "old.txt").is_file()
    assert not cache.exists()
    assert "captions not fetched" in capsys.readouterr().err


def test_caption_failure_is_only_a_warning(dirs, tmp_path, make_hls, calls, capsys):
    inp, out = dirs
    make_hls(inp / "talk.m3u8")
    (tmp_path / "talk-assets" / "subs.m3u8").unlink()

    assert cli.main([str(inp), str(out)]) == 0

    assert (out / "talk.txt").is_file()
    assert "warning talk.m3u8: captions en:" in capsys.readouterr().err


def test_audio_download_failure_fails_item(dirs, tmp_path, make_hls, calls, capsys):
    inp, out = dirs
    make_hls(inp / "talk.m3u8")
    shutil.rmtree(tmp_path / "talk-assets")

    assert cli.main([str(inp), str(out)]) == 1

    assert ("transcribe",) not in calls
    assert "audio download failed" in capsys.readouterr().err


def test_plain_m3u_is_rejected(dirs, calls, capsys):
    inp, out = dirs
    (inp / "music.m3u").write_text("/music/a.mp3\n")

    assert cli.main([str(inp), str(out)]) == 1
    assert "not an HLS playlist" in capsys.readouterr().err
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_cli_hls.py -v`
Expected: FAIL. Most tests fail because playlists go straight to `probe` (e.g. `ffprobe failed` / missing `talk.captions-en.vtt`); the ordering test fails on the event list.

- [ ] **Step 3: Update imports and constants in `src/vtt/cli.py`**

Replace:
```python
from vtt import audio, discover, export, transcribe

DEFAULT_MODEL = "mlx-community/whisper-large-v3-mlx"
```
with:
```python
from vtt import audio, discover, export, hls, transcribe

DEFAULT_MODEL = "mlx-community/whisper-large-v3-mlx"
CACHE_DIRNAME = ".vtt-cache"
```

- [ ] **Step 4: Add `ingest` and `ingest_all` above `transcribe_one` in `src/vtt/cli.py`**

```python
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
```

- [ ] **Step 5: Replace `run` in `src/vtt/cli.py`**

```python
def run(inputs: list[Path], args: argparse.Namespace, summary: Summary) -> None:
    """Ingest all playlists first (signed links expire), then transcribe everything."""
    out_dir = args.output_dir
    cache = out_dir / CACHE_DIRNAME
    pending = select_pending(inputs, out_dir, args.force, summary)
    playlists = [p for p in pending if discover.is_playlist(p)]
    cached_audio = ingest_all(playlists, out_dir, cache, summary)
    work = [p for p in pending if not discover.is_playlist(p) or p in cached_audio]
    transcribe_all(work, cached_audio, args, summary)
    if cache.is_dir() and not any(cache.iterdir()):
        cache.rmdir()
```

- [ ] **Step 6: Run the new and existing CLI tests**

Run: `uv run pytest tests/test_cli_hls.py tests/test_cli.py -v`
Expected: 18 passed

- [ ] **Step 7: Commit**

```bash
git add src/vtt/cli.py tests/test_cli_hls.py
git commit -m "feat: ingest HLS playlists before transcription"
```

---

### Task 11: End-to-end test, README, install

**Files:**
- Create: `tests/test_e2e.py`, `README.md`

- [ ] **Step 1: Write `tests/test_e2e.py`**

```python
import subprocess

import pytest

from vtt import cli


@pytest.mark.slow
def test_transcribes_spoken_video_with_tiny_model(tmp_path, ffmpeg):
    inp = tmp_path / "in"
    inp.mkdir()
    speech = tmp_path / "speech.aiff"
    subprocess.run(
        ["say", "-o", str(speech), "The quick brown fox jumps over the lazy dog."], check=True
    )
    ffmpeg(
        "-f", "lavfi", "-i", "color=c=black:size=160x120:rate=10", "-i", str(speech),
        "-shortest", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
        str(inp / "speech.mp4"),
    )

    code = cli.main(
        [str(inp), str(tmp_path / "out"), "--model", "mlx-community/whisper-tiny", "--language", "en"]
    )

    assert code == 0
    text = (tmp_path / "out" / "speech.txt").read_text().lower()
    assert "fox" in text and "dog" in text
```

- [ ] **Step 2: Run the slow test**

Run: `uv run pytest -m slow -v`
Expected: 1 passed. The first run downloads `whisper-tiny` (~75 MB) from Hugging Face. Inside the Claude Code sandbox, `huggingface.co` may be blocked; if so, ask the user to run `! uv run pytest -m slow -v` in their terminal.

- [ ] **Step 3: Write `README.md`**

````markdown
# vtt — video to transcript

Transcribes every video and HLS playlist at the top level of a folder using
[mlx-whisper](https://github.com/ml-explore/mlx-examples/tree/main/whisper) on the Apple GPU.

## Requirements

- Apple Silicon Mac
- `brew install ffmpeg uv`

## Install

```sh
uv tool install .
```

## Use

```sh
vtt INPUT_DIR OUTPUT_DIR [--language en] [--model mlx-community/whisper-large-v3-mlx] [--force]
```

- Inputs: `.mp4 .mkv .mov .m4v .avi .webm`, and HLS master playlists (`.m3u8`, `.m3u`).
- Outputs per input `talk.*`: `talk.txt`, `talk.srt`, `talk.vtt`, `talk.json`.
  Playlists with embedded subtitles also get `talk.captions-<lang>.vtt`.
- Existing transcripts are skipped; `--force` redoes them.
- Playlist audio is downloaded for all playlists before transcription starts, into
  `OUTPUT_DIR/.vtt-cache/`. Signed playlist links (e.g. Mux `expires=`) usually last
  hours, so run soon after exporting them. Cached audio survives an interrupted run.
- The first run downloads the model (~3 GB) to `~/.cache/huggingface`.
- Exit codes: `0` all succeeded, `1` some items failed, `2` usage error, `130` interrupted.

## Develop

```sh
uv sync
uv run pytest            # fast suite
uv run pytest -m slow    # end-to-end with the tiny model
```
````

- [ ] **Step 4: Run the full fast suite**

Run: `uv run pytest -v`
Expected: all tests pass (68 passed, 1 deselected).

- [ ] **Step 5: Install the tool and check the entry point**

Run: `uv tool install --force . && vtt --help`
Expected: usage text beginning `usage: vtt [-h] [--language LANGUAGE] [--model MODEL] [--force] input_dir output_dir`.

- [ ] **Step 6: Commit**

```bash
git add tests/test_e2e.py README.md
git commit -m "docs: add README and end-to-end test"
```

- [ ] **Step 7: Hand off the real-world check to the user**

Real Mux URLs and the large-v3 download are blocked inside the sandbox. Ask the user to export a fresh `.m3u8`, put it in a folder, and run:
```
! vtt ~/path/to/input ~/path/to/output
```
Confirm the four transcript files and `*.captions-en.vtt` / `*.captions-es.vtt` appear.
