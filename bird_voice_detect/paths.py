"""Project paths shared by the notebook, the evaluation script and the UI.

Only source-controlled files live next to the repository. Large downloads and
the Hugging Face cache go to ``work_data/`` (ignored by git).
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
DOCS_IMAGES_DIR = PROJECT_ROOT / "docs" / "images"
EXAMPLES_DIR = PROJECT_ROOT / "examples"
MINI_TEST_DIR = PROJECT_ROOT / "data" / "mini_birdset"

#: The cache can be moved to another disk without changing the code.
WORK_DATA_DIR = Path(os.environ.get("BIRD_VOICE_DATA_DIR", PROJECT_ROOT / "work_data"))
WORK_META_DIR = WORK_DATA_DIR / "birdset" / "metadata"
WORK_AUDIO_DIR = WORK_DATA_DIR / "birdset" / "audio_32k"
WORK_HF_HOME = WORK_DATA_DIR / "huggingface"


def ensure_dir(path: Path) -> Path:
    """Create ``path`` (including parents) and return it."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def configure_cache() -> None:
    """Point Hugging Face at the project-local cache before it is imported."""
    ensure_dir(WORK_HF_HOME)
    os.environ.setdefault("HF_HOME", str(WORK_HF_HOME))
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
