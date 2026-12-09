"""Model versions: where they live, which one is in production, and what data produced them.

    models/franklin_kalfadang_<type>/      one directory per model type
    ├── PRODUCTION                         pointer: the production version id, nothing else
    └── <AAAAMMJJ-HHMMSS>/                 one directory per model version (UTC training time)
        ├── metadata.json                  always tracked by git
        └── <weights>                      ignored by git, unless the version was in production

Vocabulary: see GLOSSARY.md. Storage decision: see docs/adr/0001.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import platform
import subprocess
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import TYPE_CHECKING, Any

from so_tagger.config import PROJECT_ROOT, DataConfig

if TYPE_CHECKING:
    from so_tagger.models.base import TagModel

POINTER_FILE = "PRODUCTION"
VERSION_FORMAT = "%Y%m%d-%H%M%S"  # UTC training time
CODE_PATHS = ("src", "pyproject.toml", "uv.lock")  # what "uncommitted code changes" covers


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


def create_version(
    type_dir: str | Path,
    model: TagModel,
    *,
    hyperparams: dict[str, Any],
    val_metrics: dict[str, float],
    test_metrics: dict[str, float],
    data_fingerprint: str,
    repo: Path = PROJECT_ROOT,
) -> Path:
    """Save a trained model as a new version of its model type; the pointer is never touched.

    The id is the UTC training time; if a version already has it (two trainings in the same
    second), the next free second is used, so no version is ever reused or overwritten.
    """
    type_dir = Path(type_dir)
    type_dir.mkdir(parents=True, exist_ok=True)
    trained_at = datetime.now(UTC).replace(microsecond=0)
    while True:
        version_dir = type_dir / trained_at.strftime(VERSION_FORMAT)
        try:
            version_dir.mkdir()
            break
        except FileExistsError:
            trained_at += timedelta(seconds=1)

    commit, dirty = git_state(repo)
    model.save(
        version_dir,
        extra_metadata={
            "hyperparams": hyperparams,
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
            "data_fingerprint": data_fingerprint,
            "trained_at": trained_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "git_commit": commit,
            "git_dirty": dirty,
            "libraries": library_versions(),
        },
    )
    return version_dir


def git_state(repo: Path) -> tuple[str | None, bool | None]:
    """Commit of the code, and whether the code has uncommitted changes; unknown outside git."""
    try:
        commit = _git(repo, "rev-parse", "HEAD")
        changes = _git(repo, "status", "--porcelain", "--", *CODE_PATHS)
    except (OSError, subprocess.CalledProcessError):
        return None, None
    return commit, bool(changes)


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
    ).stdout.strip()


def library_versions() -> dict[str, str]:
    """Versions a version's weights must be reloaded with; torch only when installed."""
    versions = {"python": platform.python_version()}
    for package in ("scikit-learn", "torch"):
        with contextlib.suppress(PackageNotFoundError):
            versions[package] = version(package)
    return versions
