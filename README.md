# whisper-pipeline

`vtt` transcribes every video, audio file and HLS playlist at the top level of a folder using
[mlx-whisper](https://github.com/ml-explore/mlx-examples/tree/main/whisper) on the Apple GPU.

## Requirements

- Apple Silicon Mac
- `brew install ffmpeg uv`

## Install

```sh
uv tool install git+https://github.com/Rendord/whisper-pipeline
```

Or from a clone: `uv tool install .`

## Use

```sh
vtt INPUT_DIR OUTPUT_DIR [--language en] [--model mlx-community/whisper-large-v3-mlx] [--force]
```

- Inputs: videos (`.mp4 .mkv .mov .m4v .avi .webm`), audio (`.mp3 .m4a .wav .flac .aac .ogg .opus`), and HLS master playlists (`.m3u8`, `.m3u`).
- Outputs per input `talk.*`: `talk.txt`, `talk.srt`, `talk.vtt`, `talk.json`.
  Playlists with embedded subtitles also get `talk.captions-<lang>.vtt`.
- Existing transcripts are skipped; `--force` redoes them.
- Playlist audio is downloaded for all playlists before transcription starts, into
  `OUTPUT_DIR/.vtt-cache/`. Signed playlist links (e.g. Mux `expires=`) usually last
  hours, so run soon after exporting them. Cached audio survives an interrupted run and
  is reused on the next run, even after the link has expired.
- The first run downloads the model (~3 GB) to `~/.cache/huggingface`.
- Exit codes: `0` all succeeded, `1` some items failed, `2` usage error, `130` interrupted.

## Develop

```sh
uv sync
uv run pytest            # fast suite
uv run pytest -m slow    # end-to-end with the tiny model
```

## License

MIT. See [LICENSE](LICENSE).
