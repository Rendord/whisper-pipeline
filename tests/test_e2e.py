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
