"""Model versions: where they live, which one is in production, and what data produced them.

    models/franklin_kalfadang_<type>/      one directory per model type
    ├── PRODUCTION                         pointer: the production version id, nothing else
    └── <AAAAMMJJ-HHMMSS>/                 one directory per model version (UTC training time)
        ├── metadata.json                  always tracked by git
        └── <weights>                      ignored by git, unless the version was in production

Vocabulary: see GLOSSARY.md. Storage decision: see docs/adr/0001.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from so_tagger.config import DataConfig

POINTER_FILE = "PRODUCTION"


def data_fingerprint(data_path: str | Path, config: DataConfig) -> str:
    """Identifies the raw posts *and* how they are split: equal fingerprints, same train/val/test.

    Format: sha256 hex of ``"<sha256 hex of the raw CSV bytes>\\n<split parameters>"``, where
    the split parameters are ``DataConfig`` (seed, val_size, test_size, top_k) as JSON with
    sorted keys and no spaces, e.g. ``{"seed":42,"test_size":0.15,"top_k":50,"val_size":0.15}``.
    """
    csv_sha = hashlib.sha256(Path(data_path).read_bytes()).hexdigest()
    params = json.dumps(asdict(config), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(f"{csv_sha}\n{params}".encode()).hexdigest()


def production_version(type_dir: str | Path) -> str:
    """Id of the production version of a model type, read from its pointer."""
    return (Path(type_dir) / POINTER_FILE).read_text().strip()


def production_dir(type_dir: str | Path) -> Path:
    """Directory of the production version of a model type; it must exist."""
    type_dir = Path(type_dir)
    version_dir = type_dir / production_version(type_dir)
    if not version_dir.is_dir():
        raise FileNotFoundError(
            f"{type_dir / POINTER_FILE} points to version {version_dir.name}, "
            f"but {version_dir} does not exist"
        )
    return version_dir


def resolve_version_dir(directory: str | Path) -> Path:
    """A model type directory resolves to its production version; any other directory to itself."""
    directory = Path(directory)
    return production_dir(directory) if (directory / POINTER_FILE).exists() else directory
