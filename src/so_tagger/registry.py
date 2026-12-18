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
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import TYPE_CHECKING, Any

from so_tagger.config import PROJECT_ROOT, DataConfig
from so_tagger.metrics import binarize, paired_bootstrap_f1_delta

if TYPE_CHECKING:
    import pandas as pd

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


def known_versions(type_dir: str | Path) -> list[str]:
    """Every version of a model type, weights here or not (metadata only), the most recent first."""
    from so_tagger.models.base import METADATA_FILE

    type_dir = Path(type_dir)
    if not type_dir.is_dir():
        return []
    versions = (d.name for d in type_dir.iterdir() if (d / METADATA_FILE).is_file())
    return sorted(versions, reverse=True)  # ids are UTC times: name order is time order


def available_versions(type_dir: str | Path) -> list[str]:
    """Versions of a model type whose weights are on this machine, the most recent first."""
    return [v for v in known_versions(type_dir) if has_weights(Path(type_dir) / v)]


def has_weights(version_dir: str | Path) -> bool:
    """A version holds its weights when its directory has a file besides its metadata."""
    from so_tagger.models.base import METADATA_FILE

    version_dir = Path(version_dir)
    return (version_dir / METADATA_FILE).is_file() and any(
        p.name != METADATA_FILE for p in version_dir.iterdir()
    )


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


@dataclass(frozen=True)
class Promotion:
    """Decision on a candidate version; test metrics are informative only, never decisive."""

    accepted: bool
    reason: str
    f1_delta: float | None = None  # validation micro-F1, candidate minus production
    interval: tuple[float, float] | None = None  # 90 % paired bootstrap interval of f1_delta
    test_metrics: dict[str, dict] | None = None  # {"candidate": ..., "production": ...}
    staged: bool = False  # weights added to the git index (git add --force)


def promote(
    type_dir: str | Path, version_id: str, val_posts: pd.DataFrame, val_fingerprint: str
) -> Promotion:
    """Make a candidate version the production version, if the promotion rule accepts it.

    ``val_posts`` is the validation split (``title``, ``tags``) the data fingerprint
    ``val_fingerprint`` describes. A refused promotion changes nothing.
    """
    from so_tagger.models.base import METADATA_FILE, load_metadata, load_model

    type_dir = Path(type_dir)
    candidate_dir = type_dir / version_id
    if not (candidate_dir / METADATA_FILE).is_file():
        return Promotion(False, f"unknown version {version_id} in {type_dir}")
    try:
        candidate = load_model(candidate_dir)
    except FileNotFoundError as exc:
        return Promotion(False, f"weights of {version_id} are not on this machine: {exc}")

    if not (type_dir / POINTER_FILE).exists():
        return _accept(type_dir, candidate_dir, "first version of this model type")

    production_id = production_version(type_dir)
    if version_id == production_id:
        return Promotion(False, f"{version_id} is already the production version")
    candidate_meta, production_meta = load_metadata(candidate_dir), load_metadata(type_dir)
    if candidate_meta["data_fingerprint"] != production_meta["data_fingerprint"]:
        return Promotion(
            False,
            f"data fingerprint differs from production version {production_id}: they were not "
            "trained and validated on the same data. To compare like with like, retrain the "
            f"production configuration (hyperparams {production_meta.get('hyperparams')}) "
            "on the new data.",
        )
    if val_fingerprint != candidate_meta["data_fingerprint"]:
        return Promotion(
            False,
            f"the validation set given does not come from the data of {version_id}: "
            "use the same data and split parameters as its training",
        )

    production = load_model(type_dir)
    scored = []
    for model in (candidate, production):
        covered = model.label_space.keep_covered(val_posts)
        proba = model.predict_proba(covered["title"].tolist())
        scored += [model.label_space.encode(covered["tags"]), binarize(proba, model.threshold)]
    delta, interval = paired_bootstrap_f1_delta(*scored)
    details = {
        "f1_delta": delta,
        "interval": interval,
        "test_metrics": {
            "candidate": candidate_meta.get("test_metrics"),
            "production": production_meta.get("test_metrics"),
        },
    }
    if interval[0] <= 0:
        return Promotion(
            False,
            f"validation F1-micro gap over {production_id} ({delta:+.4f}) is not significantly "
            f"above 0: the lower bound of its 90 % interval is {interval[0]:+.4f}",
            **details,
        )
    return _accept(type_dir, candidate_dir, f"significantly better than {production_id}", details)


def _accept(
    type_dir: Path, version_dir: Path, reason: str, details: dict | None = None
) -> Promotion:
    (type_dir / POINTER_FILE).write_text(f"{version_dir.name}\n")
    try:
        _git(version_dir, "add", "--force", "--", ".")
        staged = True
    except (OSError, subprocess.CalledProcessError):
        staged = False
    return Promotion(True, reason, staged=staged, **(details or {}))
