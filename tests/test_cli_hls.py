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


@pytest.fixture(autouse=True)
def no_model_load(monkeypatch):
    monkeypatch.setattr(transcribe, "load", lambda model: None)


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


def test_model_load_failure_fails_items_and_keeps_cached_audio(dirs, make_hls, calls, monkeypatch, capsys):
    inp, out = dirs
    make_hls(inp / "talk.m3u8")

    def boom(model):
        raise RuntimeError("no network")

    monkeypatch.setattr(transcribe, "load", boom)

    assert cli.main([str(inp), str(out)]) == 1

    err = capsys.readouterr().err
    assert "vtt: model load failed: RuntimeError: no network" in err
    assert "FAILED  talk.m3u8: model load failed" in err
    assert calls == [("fetch", "talk.m4a")]
    assert not (out / "talk.txt").exists()
    assert (out / ".vtt-cache" / "talk.m4a").is_file()
