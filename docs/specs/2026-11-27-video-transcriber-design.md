# Video Transcriber CLI — Design

## Goal

A command-line tool that takes a folder of videos and HLS playlists and writes a text transcript for every item into another folder. Fully local transcription on Apple Silicon. Transcription only — no LLM post-processing.

## Decisions

| Topic | Decision |
|---|---|
| Engine | `mlx-whisper` (Apple GPU via MLX), default model `mlx-community/whisper-large-v3-mlx` (fp16, unquantized) |
| Packaging | Python package managed with `uv`, installed via `uv tool install .`, entry point `vtt` |
| Inputs | Local video files and HLS playlists (`.m3u8` / `.m3u`) whose segments are online |
| Scope | Top-level files of the input folder only (no recursion) |
| Outputs | Whisper transcript as `.txt`, `.srt`, `.vtt`, `.json`; plus any captions embedded in an HLS playlist, saved as-is |
| Re-runs | Skip items whose four Whisper outputs all exist; `--force` reprocesses |
| Language | Auto-detect per item; `--language CODE` forces one. Translate mode is out of scope |

## CLI

```
vtt INPUT_DIR OUTPUT_DIR [--language CODE] [--model HF_REPO] [--force]
```

- `INPUT_DIR` must exist. `OUTPUT_DIR` is created if missing.
- Inputs are matched by extension, case-insensitive:
  - videos: `.mp4 .mkv .mov .m4v .avi .webm`
  - audio: `.mp3 .m4a .wav .flac .aac .ogg .opus`
  - playlists: `.m3u8 .m3u`
- Hidden files (leading `.`) are ignored. Files are processed in sorted name order.
- Input `talk.mp4` or `talk.m3u8` produces `OUTPUT_DIR/talk.{txt,srt,vtt,json}`. A playlist with embedded subtitle tracks additionally produces `OUTPUT_DIR/talk.captions-<lang>.vtt` per track.
- `--model` accepts any mlx-whisper Hugging Face repo (e.g. `mlx-community/whisper-tiny` for quick tests).

## Components (`src/vtt/`)

| Module | Interface | Responsibility | Depends on |
|---|---|---|---|
| `discover.py` | `find_inputs(dir: Path) -> list[Path]` | Top-level video and playlist files, filtered and sorted | stdlib |
| `hls.py` | `parse_master(path) -> HlsSource`; `check_expiry(source) -> None`; `expected_duration(uri) -> float`; `fetch_audio(source, dest: Path) -> None`; `fetch_captions(source, out_dir: Path, stem: str) -> tuple[list[Path], list[str]]` (files written, per-track warnings) | Parse HLS master playlists; fail fast on expired signed URLs; download the audio rendition and check it is complete; download and join subtitle tracks | `m3u8` library, `ffmpeg`, stdlib `urllib` |
| `audio.py` | `probe(media: Path) -> AudioInfo`; `extract(media: Path, wav: Path) -> None` | List audio streams via `ffprobe`; write mono 16 kHz PCM WAV via `ffmpeg` | `ffmpeg`, `ffprobe` on PATH |
| `transcribe.py` | `load(model: str) -> None`; `transcribe(wav: Path, model: str, language: str \| None) -> dict` | `load` preloads the model at fp16 into mlx-whisper's model cache; `transcribe` is a thin wrapper over `mlx_whisper.transcribe(audio, path_or_hf_repo=model, language=language)` | `mlx-whisper` |
| `export.py` | `outputs_exist(stem, out_dir) -> bool`; `write_all(result: dict, stem: str, out_dir: Path) -> None` | Skip check; write all four formats atomically using `mlx_whisper.writers.get_writer` | `mlx-whisper` writers |
| `cli.py` | `main(argv) -> int` | Argument parsing, preflight checks, two-phase batch loop, progress, summary, exit code | all of the above |

- `AudioInfo` holds the number of audio streams and the duration in seconds.
- `HlsSource` holds the audio rendition URI (or `None`; the `DEFAULT=YES` rendition, else the first), the video variants with bandwidth, the subtitle tracks (language, name, URI), and the earliest `expires=` timestamp found in any URI (or `None`). `&amp;` in URIs is unescaped to `&`.

## HLS ingest

- **Validation:** a playlist without `#EXTM3U` or any `#EXT-X-` tag fails with `not an HLS playlist`. A media playlist (segments but no variants or renditions) fails with `not an HLS master playlist`.
- **Expiry:** `check_expiry` reads the `expires=` query parameter (Unix seconds) from the signed URIs. If it is in the past, the item fails with `link expired at <UTC time>; re-export the playlist`, with no network request. If `.vtt-cache/<stem>.m4a` already exists, the expired link is tolerated: the cached audio is used and captions are skipped with a `captions not fetched: …` warning.
- **Audio:** `fetch_audio` stream-copies the audio rendition (`EXT-X-MEDIA TYPE=AUDIO`) with no video:
  ```
  ffmpeg -nostdin -v warning -y -protocol_whitelist file,http,https,tcp,tls,crypto -seg_max_retry 2 -rw_timeout 30000000 -i AUDIO_URI -vn -c:a copy -f mp4 DEST.m4a.part
  ```
  If the master has no separate audio rendition, it uses the lowest-bandwidth `EXT-X-STREAM-INF` variant with `-vn`. The whitelist is required: ffmpeg rejects `https` URIs referenced from a local playlist without it. The `.part` file is renamed to `.m4a` on success.
- **Completeness:** before the download, `fetch_audio` fetches the media playlist and sums its EXTINF durations; failure to do so means `audio download failed: cannot confirm audio is complete`. ffmpeg exits 0 when it skips unreadable segments, so `failed too many times, skipping` in its output means `audio incomplete: segments failed to download` (or `access denied` if the errors were 401/403/4XX). After the download, a probed duration more than 2 s short of the playlist total means `audio incomplete: got Xs of Ys`. The `.part` file is removed on any failure or interrupt.
- **Captions:** for each `EXT-X-MEDIA TYPE=SUBTITLES` track, `fetch_captions` downloads the subtitle media playlist and its WebVTT segments with `urllib`, and joins them into one file. The output has one `WEBVTT` header; each segment's header block (including `X-TIMESTAMP-MAP`) is dropped and its cues are appended in order. The output is `<stem>.captions-<lang>.vtt`; if two tracks share a language, the later one gets a numeric suffix (`-en-2`).
- **Cache:** downloaded audio goes to `OUTPUT_DIR/.vtt-cache/<stem>.m4a`, written to a `.part` name and renamed on success. When phase 1 finds an existing cached `.m4a`, it skips the download. The cache is reused even after the link has expired. The cached file is deleted after its transcripts are written.

## Batch flow

**Phase 1 — ingest playlists.** Signed playlist URLs can expire within hours while transcribing a batch can take longer, so every playlist is ingested before any transcription starts. For each playlist that is not skipped (skip check as below):

1. Parse and validate; check expiry (an expired link with cached audio falls back to the cache).
2. Fetch captions. A caption failure is logged as a warning and does not fail the item.
3. Fetch audio into the cache (unless already cached).

Any other failure marks the item failed, and it is excluded from phase 2.

**Phase 2 — transcribe.** For each local video and each successfully ingested playlist (using its cached `.m4a` as the media):

1. **Skip check** — if `outputs_exist` and not `--force`, record `skipped`.
2. **Probe** — no audio streams → `failed: no audio track`. Multiple streams → use the first and log the count.
3. **Extract** — `ffmpeg -i MEDIA -map 0:a:0 -vn -ac 1 -ar 16000 -c:a pcm_s16le WAV` into a temp directory. Missing or empty WAV → `failed`.
4. **Transcribe** — The model loads once via `transcribe.load` before phase 2, and mlx-whisper reuses it across calls. If loading fails, every pending item fails with `model load failed`, cached audio is kept, and the exit code is `1`. The first-ever run downloads the model (~3 GB) to `~/.cache/huggingface`.
5. **Export** — writers write into a temp directory inside `OUTPUT_DIR` (same filesystem), then each file is moved into place with `os.replace`. An interrupted run never leaves a partial set that the skip check would accept.
6. **Cleanup** — remove the temp WAV and temp export directory in all cases; remove the cached `.m4a` after a successful export.

The detected language is part of the result dict and is preserved in the `.json` output.

## Error handling

- A failure in any step for one item is caught, recorded with a one-line reason, and the batch continues. No Whisper outputs are written for a failed item.
- Preflight (before any item): `ffmpeg`/`ffprobe` on PATH, `INPUT_DIR` exists, at least one input found. Failure → message and exit `2`.
- Progress on stderr, one line per item per phase, e.g. `[ingest 1/3] talk.m3u8 … audio 41 MB, captions en,es`, `[3/12] talk.mp4 … transcribing` followed by `[3/12] talk.mp4 … done (4m12s audio in 38s, language en)`, `skipped`, `FAILED: <reason>`, `warning: captions es: <reason>`.
- Two inputs with the same stem (e.g. `talk.mp4` and `talk.m3u8`): the first in sorted order is processed; later ones fail with `same name as <first>`.
- HTTP 401, 403 or other 4XX-denied responses while fetching audio → `failed: access denied (link expired or revoked)`. URL query strings in messages are replaced with `?…`.
- Final summary: counts of done/skipped/failed, the list of failed items with reasons, and any caption warnings.
- Exit codes: `0` no failures, `1` one or more items failed, `2` usage/preflight error, `130` interrupted. Caption warnings do not affect the exit code.
- Ctrl-C: remove current temp files and `.part` downloads, print the summary so far, exit `130`. Completed items and fully cached audio remain; the next run resumes via the skip check and cache.
- Audio with no speech produces empty transcripts and counts as `done`.

## Testing (pytest)

- **Unit, no model, no network:**
  - `find_inputs`: extension filter, case-insensitivity, hidden files, ignores subfolders.
  - `parse_master` against a fixture derived from a real Mux master playlist with hosts and signatures replaced: audio rendition, four variants, two subtitle tracks, expiry timestamp. Also a master with no audio rendition (falls back to the lowest-bandwidth variant), and a non-HLS `.m3u` (rejected).
  - `check_expiry`: past, future, absent.
  - Caption joining: multi-segment WebVTT fixture → single file with one header.
  - `outputs_exist`; `write_all` from a hand-built result dict (all four files present, SRT/VTT timestamp formatting, no temp leftovers).
  - CLI with `transcribe` and the fetch functions mocked: exit codes, skip/force, phase ordering (all ingest before any transcription), caption warning does not fail the item.
- **ffmpeg integration:** generate a 2 s tone video with ffmpeg in a temp dir; `probe` reports one stream and `extract` yields a 16 kHz mono WAV. A generated video with no audio track yields the no-audio failure.
- **HLS integration:** use ffmpeg to segment a generated clip into a local HLS stream with a separate audio rendition and a WebVTT subtitle track, keep it as local files, and run `fetch_audio` and `fetch_captions` against it. The fixtures are read through ffmpeg's `file` protocol and `file://` URLs because the dev sandbox blocks sockets. Live https is verified by running against real playlists.
- **End-to-end, opt-in (`-m slow`):** generate speech with macOS `say`, mux it into a video, run the CLI with `mlx-community/whisper-tiny`, and assert the transcript contains the expected words.

## Out of scope

LLM cleanup/summaries, translation, recursive folders, speaker diarization, direct URL arguments, master-playlist-less media playlists given as input, DRM-protected HLS, selecting a non-default audio track, choosing embedded captions in place of Whisper.
