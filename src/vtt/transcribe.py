"""Speech-to-text with mlx-whisper on the Apple GPU."""

from pathlib import Path

import mlx.core as mx
import mlx_whisper
from mlx_whisper.transcribe import ModelHolder


def load(model: str) -> None:
    """Load `model` into mlx-whisper's cache so later `transcribe` calls reuse it.

    Uses the same dtype as `transcribe` (fp16 by default).
    """
    ModelHolder.get_model(model, mx.float16)


def transcribe(wav: Path, model: str, language: str | None) -> dict:
    """Return mlx-whisper's result dict (text, language, segments).

    `language=None` auto-detects. `verbose=False` shows a progress bar only.
    """
    return mlx_whisper.transcribe(
        str(wav), path_or_hf_repo=model, language=language, verbose=False
    )
