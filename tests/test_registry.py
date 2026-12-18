import dataclasses
import importlib.util
import json
import re
import subprocess

import pytest

from so_tagger.config import DataConfig
from so_tagger.models import load_model
from so_tagger.models.base import METADATA_FILE
from so_tagger.registry import (
    POINTER_FILE,
    available_versions,
    create_version,
    data_fingerprint,
    git_state,
    known_versions,
    production_version,
)


@pytest.fixture
def raw_csv(tmp_path):
    path = tmp_path / "posts.csv"
    path.write_text("post_id,tag_name,tag_position,title\n1,python,0,read a file\n")
    return path


def test_fingerprint_is_stable(raw_csv):
    assert data_fingerprint(raw_csv, DataConfig()) == data_fingerprint(raw_csv, DataConfig())


def test_fingerprint_changes_with_the_csv(raw_csv):
    before = data_fingerprint(raw_csv, DataConfig())
    raw_csv.write_text(raw_csv.read_text() + "2,java,0,hashmap order\n")

    assert data_fingerprint(raw_csv, DataConfig()) != before


@pytest.mark.parametrize(
    "change", [{"seed": 7}, {"val_size": 0.2}, {"test_size": 0.1}, {"top_k": 30}]
)
def test_fingerprint_changes_with_each_split_parameter(raw_csv, change):
    config = DataConfig()

    assert data_fingerprint(raw_csv, dataclasses.replace(config, **change)) != data_fingerprint(
        raw_csv, config
    )


@pytest.fixture
def model_type_dir(toy_model, tmp_path):
    """A model type with two versions told apart by their threshold; the older one in production."""
    type_dir = tmp_path / "franklin_kalfadang_tfidf_logreg"
    for version, threshold in [("20260101-000000", 0.3), ("20260201-000000", 0.4)]:
        toy_model.threshold = threshold
        toy_model.save(type_dir / version)
    (type_dir / POINTER_FILE).write_text("20260101-000000\n")
    return type_dir


def test_production_version_follows_the_pointer(model_type_dir):
    assert production_version(model_type_dir) == "20260101-000000"


def test_loading_a_model_type_loads_its_production_version(model_type_dir):
    assert load_model(model_type_dir).threshold == 0.3

    (model_type_dir / POINTER_FILE).write_text("20260201-000000\n")

    assert load_model(model_type_dir).threshold == 0.4


def test_loading_a_version_directory_loads_that_version(model_type_dir):
    assert load_model(model_type_dir / "20260201-000000").threshold == 0.4


def test_available_versions_are_those_with_weights_most_recent_first(model_type_dir):
    without_weights = model_type_dir / "20260301-000000"
    without_weights.mkdir()
    (without_weights / METADATA_FILE).write_text("{}")

    assert available_versions(model_type_dir) == ["20260201-000000", "20260101-000000"]
    assert available_versions(model_type_dir / "missing") == []


def test_known_versions_include_those_without_weights(model_type_dir):
    without_weights = model_type_dir / "20260301-000000"
    without_weights.mkdir()
    (without_weights / METADATA_FILE).write_text("{}")
    (model_type_dir / "not-a-version").mkdir()

    assert known_versions(model_type_dir) == [
        "20260301-000000",
        "20260201-000000",
        "20260101-000000",
    ]
    assert known_versions(model_type_dir / "missing") == []


def test_pointer_to_a_missing_version_is_an_explicit_error(model_type_dir):
    (model_type_dir / POINTER_FILE).write_text("20990101-000000\n")

    with pytest.raises(FileNotFoundError, match="20990101-000000"):
        load_model(model_type_dir)


TRAINING_INFO = {
    "hyperparams": {"C": 10.0},
    "val_metrics": {"f1_micro": 0.5},
    "test_metrics": {"f1_micro": 0.4},
    "data_fingerprint": "abc123",
}


def test_each_training_creates_a_new_version_and_leaves_the_others_intact(
    model_type_dir, toy_model
):
    before = {p: p.read_bytes() for p in model_type_dir.rglob("*") if p.is_file()}

    first = create_version(model_type_dir, toy_model, **TRAINING_INFO)
    second = create_version(model_type_dir, toy_model, **TRAINING_INFO)

    assert first != second
    assert re.fullmatch(r"\d{8}-\d{6}", first.name) and re.fullmatch(r"\d{8}-\d{6}", second.name)
    assert {p: p.read_bytes() for p in before} == before  # older versions and pointer untouched
    assert production_version(model_type_dir) == "20260101-000000"
    assert load_model(second).label_space.classes == toy_model.label_space.classes


def test_new_version_metadata_is_traceable(tmp_path, toy_model):
    version_dir = create_version(tmp_path / "type", toy_model, **TRAINING_INFO)

    metadata = json.loads((version_dir / METADATA_FILE).read_text())
    assert metadata["model_type"] == "tfidf_logreg"
    assert metadata["classes"] == toy_model.label_space.classes
    assert metadata["threshold"] == toy_model.threshold
    for key, value in TRAINING_INFO.items():
        assert metadata[key] == value
    assert metadata["trained_at"].replace("-", "").replace(":", "")[:15] == (
        version_dir.name.replace("-", "T")
    )
    assert re.fullmatch(r"[0-9a-f]{40}", metadata["git_commit"])
    assert isinstance(metadata["git_dirty"], bool)
    assert {"python", "scikit-learn"} <= set(metadata["libraries"])
    has_torch = importlib.util.find_spec("torch") is not None
    assert ("torch" in metadata["libraries"]) == has_torch
    assert "reconstructed" not in metadata


def git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


def test_uncommitted_code_changes_are_flagged(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "train.py").write_text("C = 10\n")
    git(tmp_path, "init", "-q")
    git(tmp_path, "add", ".")
    git(tmp_path, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "init")

    commit, dirty = git_state(tmp_path)
    assert re.fullmatch(r"[0-9a-f]{40}", commit) and dirty is False

    (tmp_path / "src" / "train.py").write_text("C = 1\n")

    assert git_state(tmp_path) == (commit, True)


def test_git_state_is_unknown_outside_a_repository(tmp_path):
    assert git_state(tmp_path) == (None, None)
