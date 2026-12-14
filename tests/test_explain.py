import numpy as np
import pytest
from fastapi.testclient import TestClient

from so_tagger.api import create_app
from so_tagger.models.base import TagModel

TITLE = "Python  python list sort, css zzzz"


def logit(p):
    return np.log(p / (1 - p))


def test_intercept_plus_word_contributions_is_the_log_odds_of_every_tag(toy_model):
    tags = toy_model.label_space.classes

    explanation = toy_model.explain(TITLE, tags)

    proba = toy_model.predict_proba([TITLE])[0]
    assert explanation.words == ["Python", "python", "list", "sort,", "css", "zzzz"]
    assert explanation.contributions.shape == (len(tags), 6)
    np.testing.assert_allclose(
        explanation.intercepts + explanation.contributions.sum(axis=1), logit(proba)
    )


def test_words_the_model_never_saw_contribute_nothing(toy_model):
    explanation = toy_model.explain("zzzz python qqqq", ["python"])

    assert explanation.contributions[0, 0] == 0 and explanation.contributions[0, 2] == 0
    assert explanation.contributions[0, 1] > 0


def test_unknown_tag_cannot_be_explained(toy_model):
    with pytest.raises(ValueError):
        toy_model.explain(TITLE, ["cobol"])


class Opaque(TagModel):
    """A model that cannot explain itself, like BERT."""

    model_type = "opaque"

    def predict_proba(self, titles):
        return np.full((len(titles), len(self.label_space)), 0.6)

    def _save_weights(self, directory): ...

    @classmethod
    def _load(cls, directory, label_space, threshold): ...


@pytest.fixture
def client(toy_model):
    models = [toy_model, Opaque(toy_model.label_space)]
    with TestClient(create_app(models)) as test_client:
        yield test_client


def test_explain_defaults_to_the_predicted_tags(client):
    body = client.post("/explain", json={"title": "python list sort"}).json()
    predicted = client.post("/predict", json={"titles": ["python list sort"]}).json()

    assert body["model"] == "tfidf_logreg"
    assert body["words"] == ["python", "list", "sort"]
    assert [(t["tag"], t["score"]) for t in body["tags"]] == [
        (t["tag"], t["score"]) for t in predicted["predictions"][0]
    ]
    python = body["tags"][0]
    assert len(python["contributions"]) == 3
    assert python["contributions"][0] == max(python["contributions"])


def test_explain_the_requested_tags(client):
    body = client.post("/explain", json={"title": "python list sort", "tags": ["java", "css"]})

    assert [t["tag"] for t in body.json()["tags"]] == ["java", "css"]


@pytest.mark.parametrize(
    ("payload", "status"),
    [
        ({"title": "python", "tags": ["cobol"]}, 404),
        ({"title": "python", "version": "20990101-000000"}, 404),
        ({"title": "python", "model": "nope"}, 404),
        ({"title": "python", "model": "opaque"}, 422),
        ({"title": "   "}, 422),
    ],
)
def test_explain_errors(client, payload, status):
    assert client.post("/explain", json=payload).status_code == status
