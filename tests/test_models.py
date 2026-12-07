import re

import numpy as np
import pytest

from so_tagger.labels import LabelSpace
from so_tagger.models import load_model
from so_tagger.models.ml import TOKEN_PATTERN


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        ("Marshal a struct in C# and C++", ["c#", "c++"]),
        ("Read tags in .NET with asp.net", [".net", "asp.net"]),
        ("node.js vs objective-c?", ["node.js", "objective-c"]),
        ("end of sentence.", ["end", "sentence"]),
    ],
)
def test_tokenizer_keeps_tech_tokens(title, expected):
    tokens = re.findall(TOKEN_PATTERN, title.lower())
    assert all(token in tokens for token in expected)


def test_ml_model_predicts_relevant_tags(toy_model):
    [tags] = toy_model.predict(["sort a python list"])
    assert tags[0].tag == "python"
    assert [t.score for t in tags] == sorted((t.score for t in tags), reverse=True)


def test_ml_model_save_load_roundtrip(toy_model, tmp_path):
    toy_model.save(tmp_path / "model")
    reloaded = load_model(tmp_path / "model")

    titles = ["django view", "css margin"]
    np.testing.assert_allclose(reloaded.predict_proba(titles), toy_model.predict_proba(titles))
    assert reloaded.threshold == toy_model.threshold
    assert reloaded.label_space.classes == toy_model.label_space.classes


@pytest.mark.slow
def test_bert_model_save_load_roundtrip(toy_posts, tmp_path):
    pytest.importorskip("torch")
    from so_tagger.models.bert import BertTagger

    label_space = LabelSpace.from_train(toy_posts["tags"], top_k=10)
    y = label_space.encode(toy_posts["tags"])
    model = BertTagger(label_space, model_name="hf-internal-testing/tiny-random-bert")
    titles = toy_posts["title"].tolist()
    model.fit(titles, y, titles, y, epochs=1)
    model.save(tmp_path / "bert")

    reloaded = load_model(tmp_path / "bert")
    assert reloaded.predict_proba(titles).shape == (len(titles), len(label_space))
