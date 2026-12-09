import json
import shutil

import pytest

from so_tagger.config import MODELS_DIR, model_dir_name
from so_tagger.evaluate import main
from so_tagger.models.base import METADATA_FILE
from so_tagger.registry import production_dir

SAVED_MODEL = MODELS_DIR / model_dir_name("tfidf_logreg")


@pytest.fixture
def saved_model_copy(tmp_path):
    return shutil.copytree(SAVED_MODEL, tmp_path / SAVED_MODEL.name)


def falsify_f1_micro(metadata):
    metadata["test_metrics"]["f1_micro"] = 0.99


def drop_test_metrics(metadata):
    del metadata["test_metrics"]


def drop_f1_micro(metadata):
    del metadata["test_metrics"]["f1_micro"]


def nudge_f1_micro(metadata):
    metadata["test_metrics"]["f1_micro"] += 0.0009  # beyond rounding noise, below the old 1e-3


@pytest.mark.parametrize(
    ("falsify", "expected_error"),
    [
        (falsify_f1_micro, "f1_micro"),
        (drop_test_metrics, "no test_metrics"),
        (drop_f1_micro, "f1_micro"),
        (nudge_f1_micro, "f1_micro"),
    ],
)
def test_evaluate_fails_when_reported_metrics_are_wrong(saved_model_copy, falsify, expected_error):
    metadata_path = production_dir(saved_model_copy) / METADATA_FILE
    metadata = json.loads(metadata_path.read_text())
    falsify(metadata)
    metadata_path.write_text(json.dumps(metadata))

    with pytest.raises(SystemExit, match=expected_error):
        main([str(saved_model_copy)])


def test_evaluate_accepts_saved_model_matching_its_reported_metrics(saved_model_copy, capsys):
    main([str(saved_model_copy)])

    assert SAVED_MODEL.name in capsys.readouterr().out
