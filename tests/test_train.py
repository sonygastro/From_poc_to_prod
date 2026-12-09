import json
import shutil

import pytest

from so_tagger.config import MODELS_DIR, model_dir_name
from so_tagger.registry import POINTER_FILE, production_version
from so_tagger.train import parse_args, train, validation_comparison

TYPE_DIR_NAME = model_dir_name("tfidf_logreg")


def test_training_creates_a_candidate_version_next_to_production(tmp_path, capsys):
    models_dir = tmp_path / "models"
    type_dir = shutil.copytree(MODELS_DIR / TYPE_DIR_NAME, models_dir / TYPE_DIR_NAME)
    production = production_version(type_dir)
    before = set(type_dir.iterdir())

    train(parse_args(["ml", "--output-dir", str(models_dir), "--reports-dir", str(tmp_path)]))

    [new_version] = set(type_dir.iterdir()) - before
    assert (type_dir / POINTER_FILE).read_text().strip() == production
    out = capsys.readouterr().out
    assert new_version.name in out
    assert f"production ({production})" in out
    report = json.loads((tmp_path / f"{TYPE_DIR_NAME}_{new_version.name}_metrics.json").read_text())
    assert report["version"] == new_version.name


@pytest.fixture
def candidate(toy_model):
    return {"val_metrics": {"f1_micro": 0.61}, "data_fingerprint": "same"}


def save_production(type_dir, toy_model, fingerprint):
    toy_model.save(
        type_dir / "20260101-000000",
        extra_metadata={"val_metrics": {"f1_micro": 0.55}, "data_fingerprint": fingerprint},
    )
    (type_dir / POINTER_FILE).write_text("20260101-000000\n")


def test_comparison_shows_both_validation_metrics_on_the_same_data(tmp_path, toy_model, candidate):
    save_production(tmp_path, toy_model, "same")

    text = validation_comparison(tmp_path, candidate)

    assert "production (20260101-000000)" in text
    assert "0.6100" in text and "0.5500" in text


def test_comparison_refuses_versions_trained_on_different_data(tmp_path, toy_model, candidate):
    save_production(tmp_path, toy_model, "other")

    text = validation_comparison(tmp_path, candidate)

    assert "data fingerprint" in text
    assert "0.5500" not in text


def test_comparison_without_production_version(tmp_path, candidate):
    assert "no production version" in validation_comparison(tmp_path, candidate)
