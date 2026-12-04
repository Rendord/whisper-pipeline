import pytest

from vtt import cli, transcribe

FAKE_RESULT = {
    "text": " hello world",
    "language": "en",
    "segments": [{"id": 0, "start": 0.0, "end": 1.0, "text": " hello world"}],
}


@pytest.fixture(autouse=True)
def no_model_load(monkeypatch):
    monkeypatch.setattr(transcribe, "load", lambda model: None)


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
    assert "a.mp4 … skipped" in capsys.readouterr().err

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


def test_keyboard_interrupt_exits_130_and_leaves_no_temp_files(dirs, make_video, monkeypatch, capsys):
    inp, out = dirs
    make_video(inp / "a.mp4")

    def interrupt(wav, model, language):
        raise KeyboardInterrupt

    monkeypatch.setattr(transcribe, "transcribe", interrupt)

    assert cli.main([str(inp), str(out)]) == 130
    assert list(out.iterdir()) == []
    assert "0 done, 0 skipped, 0 failed" in capsys.readouterr().err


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


def test_unknown_language_exits_2(dirs):
    inp, out = dirs
    with pytest.raises(SystemExit) as exc:
        cli.main([str(inp), str(out), "--language", "xx"])
    assert exc.value.code == 2


@pytest.mark.parametrize("language", ["en", "english"])
def test_known_language_accepted(dirs, language):
    inp, out = dirs
    assert cli.parse_args([str(inp), str(out), "--language", language]).language == language


def test_output_path_that_is_a_file_exits_2(dirs, make_video, capsys):
    inp, out = dirs
    make_video(inp / "a.mp4")
    out.write_text("not a folder")

    assert cli.main([str(inp), str(out)]) == 2
    assert "cannot create output folder" in capsys.readouterr().err


def test_skipped_playlist_removes_stale_cache(dirs, capsys):
    inp, out = dirs
    (inp / "talk.m3u8").write_text("#EXTM3U\n")
    cache = out / cli.CACHE_DIRNAME
    cache.mkdir(parents=True)
    (cache / "talk.m4a").write_bytes(b"x")
    for ext in ("txt", "srt", "vtt", "json"):
        (out / f"talk.{ext}").write_text("done")

    assert cli.main([str(inp), str(out)]) == 0

    assert not cache.exists()
    assert "talk.m3u8 … skipped" in capsys.readouterr().err


def test_transcribes_audio_files(dirs, ffmpeg, calls):
    inp, out = dirs
    ffmpeg("-f", "lavfi", "-i", "sine=frequency=440:duration=2", "-c:a", "libmp3lame", str(inp / "episode.mp3"))

    assert cli.main([str(inp), str(out)]) == 0

    for ext in ("txt", "srt", "vtt", "json"):
        assert (out / f"episode.{ext}").is_file()
    assert len(calls) == 1
