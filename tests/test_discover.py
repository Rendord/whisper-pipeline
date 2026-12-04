from pathlib import Path

from vtt.discover import find_inputs, is_playlist


def test_find_inputs_filters_and_sorts(tmp_path):
    for name in ["b.mp4", "A.MOV", "c.m3u8", "d.M3U", "e.mkv", "notes.txt", ".hidden.mp4"]:
        (tmp_path / name).touch()
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "nested.mp4").touch()
    (tmp_path / "folder.mp4").mkdir()

    assert [p.name for p in find_inputs(tmp_path)] == [
        "A.MOV", "b.mp4", "c.m3u8", "d.M3U", "e.mkv",
    ]


def test_is_playlist():
    assert is_playlist(Path("x.m3u8"))
    assert is_playlist(Path("x.M3U"))
    assert not is_playlist(Path("x.mp4"))


def test_find_inputs_includes_audio_files(tmp_path):
    for name in ["ep1.mp3", "ep2.M4A", "ep3.wav", "ep4.flac", "ep5.ogg", "ep6.opus", "ep7.aac", "cover.jpg"]:
        (tmp_path / name).touch()

    assert [p.name for p in find_inputs(tmp_path)] == [
        "ep1.mp3", "ep2.M4A", "ep3.wav", "ep4.flac", "ep5.ogg", "ep6.opus", "ep7.aac",
    ]
