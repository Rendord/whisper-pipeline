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


def test_clean_uri_only_unescapes_ampersand():
    uri = "https://x/a.m3u8?a=1&not=1&amp;expires=5"
    assert hls._clean_uri(uri) == "https://x/a.m3u8?a=1&not=1&expires=5"
