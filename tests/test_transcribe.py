import mlx_whisper

from vtt import transcribe


def test_transcribe_forwards_arguments(monkeypatch, tmp_path):
    seen = {}

    def fake(audio, **kwargs):
        seen.update(audio=audio, **kwargs)
        return {"text": " hi", "language": "en", "segments": []}

    monkeypatch.setattr(mlx_whisper, "transcribe", fake)
    result = transcribe.transcribe(tmp_path / "a.wav", "repo/model", "en")

    assert result["text"] == " hi"
    assert seen == {
        "audio": str(tmp_path / "a.wav"),
        "path_or_hf_repo": "repo/model",
        "language": "en",
        "verbose": False,
    }


def test_load_caches_model_with_transcribe_dtype(monkeypatch):
    import mlx.core as mx
    from mlx_whisper.transcribe import ModelHolder

    seen = []
    monkeypatch.setattr(
        ModelHolder, "get_model", classmethod(lambda cls, path, dtype: seen.append((path, dtype)))
    )
    transcribe.load("repo/model")

    assert seen == [("repo/model", mx.float16)]
