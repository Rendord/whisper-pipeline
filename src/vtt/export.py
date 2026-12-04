"""Write transcripts as txt/srt/vtt/json, atomically per file."""

import os
import tempfile
from pathlib import Path

from mlx_whisper.writers import get_writer

FORMATS = ("txt", "srt", "vtt", "json")


def output_paths(stem: str, out_dir: Path) -> list[Path]:
    return [out_dir / f"{stem}.{ext}" for ext in FORMATS]


def outputs_exist(stem: str, out_dir: Path) -> bool:
    return all(p.is_file() for p in output_paths(stem, out_dir))


def write_all(result: dict, stem: str, out_dir: Path) -> None:
    """Write every format into a temp dir inside out_dir, then move each into place.

    The writers apply `with_suffix` to the output name, so they always write
    `out.<ext>` and the rename restores the real stem.
    """
    with tempfile.TemporaryDirectory(dir=out_dir, prefix=".vtt-export-") as tmp:
        for ext in FORMATS:
            get_writer(ext, tmp)(result, "out")
        for ext, dest in zip(FORMATS, output_paths(stem, out_dir)):
            os.replace(Path(tmp) / f"out.{ext}", dest)
