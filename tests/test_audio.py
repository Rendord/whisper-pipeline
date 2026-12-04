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


def test_extract_rejects_zero_length_audio(tmp_path, ffmpeg):
    src = tmp_path / "empty.wav"
    ffmpeg("-f", "lavfi", "-i", "anullsrc=r=44100:cl=mono", "-t", "0", "-c:a", "pcm_s16le", str(src))
    with pytest.raises(AudioError, match="empty"):
        extract(src, tmp_path / "out.wav")
