import json

from vtt.export import outputs_exist, write_all

RESULT = {
    "text": " Hello there. Bye.",
    "language": "en",
    "segments": [
        {"id": 0, "start": 0.0, "end": 1.5, "text": " Hello there."},
        {"id": 1, "start": 3661.25, "end": 3662.0, "text": " Bye."},
    ],
}


def test_write_all_writes_four_formats(tmp_path):
    # dotted stem guards against the writers' with_suffix behaviour
    write_all(RESULT, "talk.final", tmp_path)

    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "talk.final.json", "talk.final.srt", "talk.final.txt", "talk.final.vtt",
    ]
    assert (tmp_path / "talk.final.txt").read_text() == "Hello there.\nBye.\n"
    srt = (tmp_path / "talk.final.srt").read_text()
    assert "00:00:00,000 --> 00:00:01,500" in srt
    assert "01:01:01,250 --> 01:01:02,000" in srt
    vtt = (tmp_path / "talk.final.vtt").read_text()
    assert vtt.startswith("WEBVTT")
    assert "00:00.000 --> 00:01.500" in vtt
    assert json.loads((tmp_path / "talk.final.json").read_text())["language"] == "en"


def test_outputs_exist_requires_all_four(tmp_path):
    assert not outputs_exist("talk", tmp_path)
    write_all(RESULT, "talk", tmp_path)
    assert outputs_exist("talk", tmp_path)
    (tmp_path / "talk.srt").unlink()
    assert not outputs_exist("talk", tmp_path)
