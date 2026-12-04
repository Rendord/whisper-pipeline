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
        "https://x/a.m3u8: Server returned 401 Unauthorized (authorization failed)",
        "https://x/a.m3u8: HTTP error 401 Unauthorized",
        "https://x/a.m3u8: Server returned 4XX Client Error, but not one of 40{0,1,3,4}",
    ],
)
def test_http_denied_maps_to_access_denied(stderr):
    assert hls._describe_ffmpeg_error(stderr) == "access denied (link expired or revoked)"


def test_fetch_audio_fails_when_a_segment_is_missing(tmp_path, make_hls):
    source = hls.parse_master(make_hls(tmp_path / "talk.m3u8"))
    (tmp_path / "talk-assets" / "aud_002.ts").unlink()
    dest = tmp_path / "talk.m4a"

    with pytest.raises(hls.HlsError, match="audio incomplete"):
        hls.fetch_audio(source, dest)

    assert not dest.exists()
    assert not (tmp_path / "talk.m4a.part").exists()


def test_fetch_audio_fails_when_duration_is_short(tmp_path, make_hls):
    source = hls.parse_master(make_hls(tmp_path / "talk.m3u8"))
    playlist = tmp_path / "talk-assets" / "audio.m3u8"
    text = playlist.read_text()
    first = text.index("#EXTINF:")
    end = text.index("\n", first)
    playlist.write_text(text[:first] + "#EXTINF:30.0," + text[end:])
    dest = tmp_path / "talk.m4a"

    with pytest.raises(hls.HlsError, match="audio incomplete: got"):
        hls.fetch_audio(source, dest)

    assert not dest.exists()
    assert not (tmp_path / "talk.m4a.part").exists()


def test_expected_duration_sums_segments(tmp_path, make_hls):
    source = hls.parse_master(make_hls(tmp_path / "talk.m3u8"))
    assert 3.5 < hls.expected_duration(hls.audio_input(source)) < 4.5


def test_recovered_retries_are_not_failures():
    stderr = (
        "[hls] Failed to open segment 3 of playlist 0\n"
        "[hls] Failed to open segment 3 of playlist 0\n"
        "Error during demuxing: Input/output error\n"
    )
    assert not hls._segments_skipped(stderr)


def test_skipped_segment_is_detected():
    stderr = (
        "[hls] Failed to open segment 3 of playlist 0\n"
        "[hls] Segment 3 of playlist 0 failed too many times, skipping\n"
    )
    assert hls._segments_skipped(stderr)


def test_expected_duration_is_fetched_before_download(tmp_path, make_hls, monkeypatch):
    source = hls.parse_master(make_hls(tmp_path / "talk.m3u8"))
    real = hls._fetch_text
    calls = []

    def once(url):
        calls.append(url)
        if len(calls) > 1:
            raise OSError("link expired")
        return real(url)

    monkeypatch.setattr(hls, "_fetch_text", once)
    dest = tmp_path / "talk.m4a"

    hls.fetch_audio(source, dest)

    assert dest.exists() and len(calls) == 1


def test_duration_fetch_failure_downloads_nothing(tmp_path, make_hls, monkeypatch):
    source = hls.parse_master(make_hls(tmp_path / "talk.m3u8"))

    def fail(url):
        raise OSError("nope")

    monkeypatch.setattr(hls, "_fetch_text", fail)
    ran = []
    monkeypatch.setattr(hls.subprocess, "run", lambda *a, **k: ran.append(1))
    dest = tmp_path / "talk.m4a"

    with pytest.raises(hls.HlsError, match="cannot confirm"):
        hls.fetch_audio(source, dest)

    assert not ran


SIGNED = "https://cdn.example.com/a/b.m3u8?signature=SECRET&expires=1"


def test_redact_strips_query_strings():
    text = f"Error opening {SIGNED}: failed; also http://h/x?token=1 and https://h/plain"
    out = hls._redact(text)

    assert "SECRET" not in out and "token=1" not in out
    assert "https://cdn.example.com/a/b.m3u8?…" in out
    assert "http://h/x?…" in out and "https://h/plain" in out


def test_ffmpeg_error_message_is_redacted():
    msg = hls._describe_ffmpeg_error(f"Error opening input {SIGNED}")

    assert "SECRET" not in msg and "b.m3u8?…" in msg
