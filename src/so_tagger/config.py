"""Project-wide paths and default settings.

Every value here can be overridden from the command line (see ``so_tagger.train``),
so experiments never require editing code.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

AUTHOR = "franklin_kalfadang"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "stackoverflow_posts.csv"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"


@dataclass(frozen=True)
class DataConfig:
    """How the raw posts become train / validation / test sets."""

    top_k: int = 50  # number of most frequent tags (computed on train only) to predict
    val_size: float = 0.15
    test_size: float = 0.15
    seed: int = 42


def model_dir_name(model_type: str) -> str:
    """Directory name of a trained model; the author name is part of it, as required."""
    return f"{AUTHOR}_{model_type}"
