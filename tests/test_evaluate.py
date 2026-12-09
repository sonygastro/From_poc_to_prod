import json
import shutil
from pathlib import Path

import pytest

from so_tagger.evaluate import main

SAVED_MODEL = Path(__file__).parents[1] / "models" / "franklin_kalfadang_tfidf_logreg"


def test_evaluate_fails_when_reported_metrics_are_wrong(tmp_path):
    model_dir = Path(shutil.copytree(SAVED_MODEL, tmp_path / SAVED_MODEL.name))
    metadata_path = model_dir / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["test_metrics"]["f1_micro"] = 0.99
    metadata_path.write_text(json.dumps(metadata))

    with pytest.raises(SystemExit, match="f1_micro"):
        main([str(model_dir)])
