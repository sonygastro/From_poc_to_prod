import pytest
from fastapi.testclient import TestClient

from so_tagger.api import create_app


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
