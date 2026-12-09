import dataclasses

import pytest

from so_tagger.config import DataConfig
from so_tagger.models import load_model
from so_tagger.registry import POINTER_FILE, data_fingerprint, production_version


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


def test_pointer_to_a_missing_version_is_an_explicit_error(model_type_dir):
    (model_type_dir / POINTER_FILE).write_text("20990101-000000\n")

    with pytest.raises(FileNotFoundError, match="20990101-000000"):
        load_model(model_type_dir)
