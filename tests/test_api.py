import pytest
from fastapi.testclient import TestClient

from so_tagger.api import create_app, load_available_models


@pytest.fixture
def client(toy_model):
    with TestClient(create_app(toy_model)) as test_client:
        yield test_client


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "model": "tfidf_logreg"}


def test_predict_returns_one_tag_list_per_title(client):
    response = client.post("/predict", json={"titles": ["python list sort", "java hashmap"]})

    assert response.status_code == 200
    body = response.json()
    assert body["model"] == "tfidf_logreg"
    assert [tags[0]["tag"] for tags in body["predictions"]] == ["python", "java"]


@pytest.mark.parametrize("payload", [{"titles": []}, {"titles": ["   "]}, {"title": "x"}])
def test_predict_rejects_invalid_input(client, payload):
    assert client.post("/predict", json=payload).status_code == 422


def test_home_page_is_served(client):
    response = client.get("/")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "StackOverflow Tag Predictor" in response.text


def test_models_lists_loaded_models(client):
    assert client.get("/models").json() == [
        {"name": "tfidf_logreg", "threshold": 0.3, "test_metrics": None}
    ]


def test_predict_selects_model_by_name(client):
    response = client.post("/predict", json={"titles": ["java hashmap"], "model": "tfidf_logreg"})
    assert response.json()["predictions"][0][0]["tag"] == "java"

    unknown = client.post("/predict", json={"titles": ["java hashmap"], "model": "nope"})
    assert unknown.status_code == 404


def test_scores_rank_every_tag_and_match_predict(client, toy_model):
    body = client.post("/scores", json={"title": "python list sort"}).json()

    (scores,) = body["models"]
    values = [t["score"] for t in scores["scores"]]
    assert scores["model"] == "tfidf_logreg"
    assert sorted(t["tag"] for t in scores["scores"]) == sorted(toy_model.label_space.classes)
    assert values == sorted(values, reverse=True)
    predicted = client.post("/predict", json={"titles": ["python list sort"]}).json()
    assert scores["predicted"] == predicted["predictions"][0]


def test_models_that_cannot_be_loaded_are_skipped(toy_model, tmp_path):
    toy_model.save(tmp_path / "toy", extra_metadata={"test_metrics": {"f1_micro": 0.5}})

    loaded = load_available_models([tmp_path / "missing", tmp_path / "toy"])

    assert list(loaded) == ["tfidf_logreg"]
    assert loaded["tfidf_logreg"][1] == {"f1_micro": 0.5}
    with pytest.raises(RuntimeError):
        load_available_models([tmp_path / "missing"])


def upload(client, name, content, **params):
    return client.post("/predict-file", files={"file": (name, content)}, params=params)


def test_predict_file_txt_one_title_per_line(client):
    response = upload(client, "q.txt", b"python list sort\n\njava hashmap\npython list sort\n")

    assert response.status_code == 200
    body = response.json()
    assert (body["n_titles"], body["n_duplicates"], body["models"]) == (2, 1, ["tfidf_logreg"])
    assert [row["title"] for row in body["rows"]] == ["python list sort", "java hashmap"]
    assert [row["predictions"]["tfidf_logreg"][0]["tag"] for row in body["rows"]] == [
        "python",
        "java",
    ]


@pytest.mark.parametrize(
    "content",
    [
        b"post_id,Title\n1,python list sort\n2,java hashmap\n",  # "title" column, any case
        b"question\npython list sort\njava hashmap\n",  # no "title" column: first one
        '﻿question\n"python list sort"\njava hashmap\n'.encode(),  # Excel BOM, quotes
    ],
)
def test_predict_file_csv_finds_the_titles(client, content):
    body = upload(client, "q.csv", content).json()

    assert [row["title"] for row in body["rows"]] == ["python list sort", "java hashmap"]


def test_predict_file_rejects_bad_files(client, monkeypatch):
    assert upload(client, "empty.txt", b"\n  \n").status_code == 422
    assert upload(client, "empty.csv", b"").status_code == 422
    assert upload(client, "q.txt", b"java", model="nope").status_code == 404

    monkeypatch.setattr("so_tagger.api.MAX_FILE_TITLES", 2)
    assert upload(client, "q.txt", b"a\nb\nc\n").status_code == 422
