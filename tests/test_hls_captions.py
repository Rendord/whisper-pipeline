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


def _seg(*cues, header="WEBVTT"):
    return header + "\n\n" + "\n\n".join(cues) + "\n"


@pytest.mark.parametrize(
    "segments, expected",
    [
        (
            ["WEBVTT\r\n\r\n00:00:00.000 --> 00:00:01.000\r\na\r\n"],
            "WEBVTT\n\n00:00:00.000 --> 00:00:01.000\na\n",
        ),
        (
            [_seg("00:00:00.000 --> 00:00:01.000\na"), "WEBVTT\n"],
            "WEBVTT\n\n00:00:00.000 --> 00:00:01.000\na\n",
        ),
        (
            [_seg("NOTE comment", "00:00:00.000 --> 00:00:01.000\na")],
            "WEBVTT\n\nNOTE comment\n\n00:00:00.000 --> 00:00:01.000\na\n",
        ),
        (
            [
                _seg("00:00:00.000 --> 00:00:03.000\nspans"),
                _seg("00:00:00.000 --> 00:00:03.000\nspans", "00:00:03.000 --> 00:00:04.000\nnext"),
            ],
            "WEBVTT\n\n00:00:00.000 --> 00:00:03.000\nspans\n\n00:00:03.000 --> 00:00:04.000\nnext\n",
        ),
    ],
    ids=["crlf", "empty-segment", "note-block", "repeated-cue"],
)
def test_join_webvtt_cases(segments, expected):
    assert hls.join_webvtt(segments) == expected


def test_caption_language_cannot_escape_out_dir(tmp_path, make_hls):
    track = hls.parse_master(make_hls(tmp_path / "talk.m3u8")).subtitles[0]
    evil = hls.SubtitleTrack("../x", "x", track.uri)
    out = tmp_path / "out"
    out.mkdir()

    written, _ = hls.fetch_captions(hls.HlsSource(None, (), (evil,), None), out, "talk")

    assert [p.parent for p in written] == [out]


def test_fetch_captions_survives_incomplete_read(tmp_path, monkeypatch):
    import http.client

    def boom(uri):
        raise http.client.IncompleteRead(b"x")

    monkeypatch.setattr(hls, "_download_track", boom)
    source = hls.HlsSource(None, (), (hls.SubtitleTrack("en", "x", "u"),), None)

    written, warnings = hls.fetch_captions(source, tmp_path, "talk")

    assert written == [] and len(warnings) == 1


def test_join_webvtt_drops_all_cues_repeated_from_previous_segment():
    a = "00:00:00.000 --> 00:00:05.000\nA"
    b = "00:00:01.000 --> 00:00:05.000\nB"
    c = "00:00:05.000 --> 00:00:06.000\nC"
    joined = hls.join_webvtt([_seg(a, b), _seg(a, b, c)])
    assert joined == "WEBVTT\n\n" + "\n\n".join([a, b, c]) + "\n"
