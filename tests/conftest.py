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
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-g", "10", "-c:a", "aac",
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
