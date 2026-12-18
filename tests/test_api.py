import pytest
from fastapi.testclient import TestClient

from so_tagger.api import create_app, load_available_models
from so_tagger.registry import POINTER_FILE


@pytest.fixture
def client(toy_model):
    with TestClient(create_app(toy_model)) as test_client:
        yield test_client


def test_health(client):
    body = client.get("/health").json()

    assert body["status"] == "ok"
    assert body["model"] == "tfidf_logreg"


@pytest.fixture
def model_type_dir(toy_model, tmp_path):
    """Production version 20260101-000000 (threshold 0.3), a candidate 20260201-000000
    (threshold 0.4), and a candidate 20260301-000000 whose weights are not on this machine."""
    type_dir = tmp_path / "franklin_kalfadang_tfidf_logreg"
    for version, threshold, C in [
        ("20260101-000000", 0.3, 10.0),
        ("20260201-000000", 0.4, 1.0),
        ("20260301-000000", 0.5, 30.0),
    ]:
        toy_model.threshold = threshold
        toy_model.save(
            type_dir / version,
            extra_metadata={
                "hyperparams": {"C": C},
                "data_fingerprint": f"data-{version}",
                "test_metrics": {"f1_micro": threshold},
                "val_metrics": {"f1_micro": threshold + 0.1},
                "trained_at": f"{version[:4]}-{version[4:6]}-01T00:00:00Z",
                "git_commit": f"commit-{version}",
                "git_dirty": False,
            },
        )
    toy_model.threshold = 0.3
    for path in (type_dir / "20260301-000000").iterdir():
        if path.name != "metadata.json":
            path.unlink()
    (type_dir / POINTER_FILE).write_text("20260101-000000\n")
    return type_dir


def served_by(directory, monkeypatch):
    monkeypatch.setenv("SO_TAGGER_MODEL_DIR", str(directory))
    with TestClient(create_app()) as client:
        return client.get("/health").json(), client.get("/models").json()


def test_health_and_models_show_the_production_version(model_type_dir, monkeypatch):
    health, models = served_by(model_type_dir, monkeypatch)

    assert health == {
        "status": "ok",
        "model": "tfidf_logreg",
        "version": "20260101-000000",
        "data_fingerprint": "data-20260101-000000",
    }
    assert models == [
        {
            "name": "tfidf_logreg",
            "threshold": 0.3,
            "test_metrics": {"f1_micro": 0.3},
            "version": "20260101-000000",
            "versions": [
                {
                    "id": "20260301-000000",
                    "production": False,
                    "has_weights": False,
                    "trained_at": "2026-03-01T00:00:00Z",
                    "hyperparams": {"C": 30.0},
                    "val_metrics": {"f1_micro": 0.6},
                    "test_metrics": {"f1_micro": 0.5},
                    "git_commit": "commit-20260301-000000",
                    "git_dirty": False,
                    "data_fingerprint": "data-20260301-000000",
                },
                {
                    "id": "20260201-000000",
                    "production": False,
                    "has_weights": True,
                    "trained_at": "2026-02-01T00:00:00Z",
                    "hyperparams": {"C": 1.0},
                    "val_metrics": {"f1_micro": 0.5},
                    "test_metrics": {"f1_micro": 0.4},
                    "git_commit": "commit-20260201-000000",
                    "git_dirty": False,
                    "data_fingerprint": "data-20260201-000000",
                },
                {
                    "id": "20260101-000000",
                    "production": True,
                    "has_weights": True,
                    "trained_at": "2026-01-01T00:00:00Z",
                    "hyperparams": {"C": 10.0},
                    "val_metrics": {"f1_micro": 0.4},
                    "test_metrics": {"f1_micro": 0.3},
                    "git_commit": "commit-20260101-000000",
                    "git_dirty": False,
                    "data_fingerprint": "data-20260101-000000",
                },
            ],
        }
    ]


def test_an_explicit_candidate_version_is_served_and_shown(model_type_dir, monkeypatch):
    health, models = served_by(model_type_dir / "20260201-000000", monkeypatch)

    assert health["version"] == "20260201-000000"
    assert models[0]["version"] == "20260201-000000"
    assert [(v["id"], v["production"]) for v in models[0]["versions"]] == [
        ("20260201-000000", False)
    ]


@pytest.fixture
def versions_client(model_type_dir, monkeypatch):
    monkeypatch.setenv("SO_TAGGER_MODEL_DIR", str(model_type_dir))
    with TestClient(create_app()) as client:
        yield client


def test_predict_answers_with_the_chosen_version(versions_client):
    titles = {"titles": ["python list sort"]}

    default = versions_client.post("/predict", json=titles).json()
    chosen = versions_client.post("/predict", json={**titles, "version": "20260201-000000"})
    production = versions_client.post("/predict", json={**titles, "version": "20260101-000000"})

    assert default["version"] == "20260101-000000"
    assert chosen.status_code == 200 and chosen.json()["version"] == "20260201-000000"
    assert production.json() == default
    assert versions_client.get("/health").json()["version"] == "20260101-000000"


@pytest.mark.parametrize("version", ["20990101-000000", "20260301-000000", "../x"])
def test_a_version_not_available_here_is_404_listing_the_available_ones(versions_client, version):
    response = versions_client.post("/predict", json={"titles": ["java"], "version": version})

    assert response.status_code == 404
    assert "20260201-000000" in response.json()["detail"]
    assert "20260101-000000" in response.json()["detail"]


def test_scores_use_the_chosen_version_of_each_model(versions_client):
    body = versions_client.post(
        "/scores",
        json={"title": "python list sort", "versions": {"tfidf_logreg": "20260201-000000"}},
    ).json()

    (scores,) = body["models"]
    assert (scores["version"], scores["threshold"]) == ("20260201-000000", 0.4)
    default = versions_client.post("/scores", json={"title": "python list sort"}).json()
    assert (default["models"][0]["version"], default["models"][0]["threshold"]) == (
        "20260101-000000",
        0.3,
    )
    unknown = versions_client.post("/scores", json={"title": "x", "versions": {"nope": "1"}})
    assert unknown.status_code == 404


def test_predict_file_uses_the_chosen_versions(versions_client):
    chosen = upload(versions_client, "q.txt", b"java", version="tfidf_logreg:20260201-000000")
    default = upload(versions_client, "q.txt", b"java")

    assert chosen.json()["versions"] == {"tfidf_logreg": "20260201-000000"}
    assert default.json()["versions"] == {"tfidf_logreg": "20260101-000000"}
    assert upload(versions_client, "q.txt", b"java", version="tfidf_logreg").status_code == 422
    assert upload(versions_client, "q.txt", b"java", version="nope:1").status_code == 404
    missing = upload(versions_client, "q.txt", b"java", version="tfidf_logreg:20990101-000000")
    assert missing.status_code == 404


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


def test_home_page_has_predict_and_models_tabs(client):
    html = client.get("/").text

    for panel in ("panel-predire", "panel-modeles", "panel-titre", "panel-fichier"):
        assert f'aria-controls="{panel}"' in html
        assert f'id="{panel}" role="tabpanel"' in html


def test_models_lists_loaded_models(client):
    assert client.get("/models").json() == [
        {
            "name": "tfidf_logreg",
            "threshold": 0.3,
            "test_metrics": None,
            "version": None,
            "versions": [],
        }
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


def test_without_settings_the_version_threshold_and_no_cap_apply(client, toy_model):
    titles = ["python django css java spring"]

    default = client.post("/predict", json={"titles": titles}).json()
    explicit = client.post("/predict", json={"titles": titles, "threshold": toy_model.threshold})

    assert explicit.json() == default
    assert [t.tag for t in toy_model.predict(titles)[0]] == [
        t["tag"] for t in default["predictions"][0]
    ]


def test_predict_applies_threshold_and_max_tags(client):
    title = {"titles": ["python django css java spring"]}
    every_tag = client.post("/predict", json={**title, "threshold": 0}).json()["predictions"][0]

    capped = client.post("/predict", json={**title, "threshold": 0, "max_tags": 2}).json()
    strict = client.post("/predict", json={**title, "threshold": 1}).json()

    assert len(every_tag) > 2
    assert capped["predictions"][0] == every_tag[:2]
    assert strict["predictions"][0] == every_tag[:1]  # still at least one tag


@pytest.mark.parametrize(
    "settings", [{"threshold": -0.1}, {"threshold": 1.5}, {"max_tags": 0}, {"max_tags": 1.5}]
)
def test_predict_rejects_settings_out_of_bounds(client, settings):
    assert client.post("/predict", json={"titles": ["java"], **settings}).status_code == 422


def test_scores_apply_the_threshold_of_each_model_and_report_it(client):
    title = "python django css java spring"
    default = client.post("/scores", json={"title": title}).json()["models"][0]
    tuned = client.post(
        "/scores", json={"title": title, "thresholds": {"tfidf_logreg": 0}, "max_tags": 3}
    ).json()["models"][0]

    assert (default["threshold"], default["tuned_threshold"], default["max_tags"]) == (
        0.3,
        0.3,
        None,
    )
    assert (tuned["threshold"], tuned["tuned_threshold"], tuned["max_tags"]) == (0, 0.3, 3)
    assert tuned["predicted"] == tuned["scores"][:3]
    assert tuned["scores"] == default["scores"]  # the scores never depend on the settings
    unknown = client.post("/scores", json={"title": title, "thresholds": {"nope": 0.5}})
    assert unknown.status_code == 404
    out = client.post("/scores", json={"title": title, "thresholds": {"tfidf_logreg": 2}})
    assert out.status_code == 422


def test_explain_predicts_its_tags_with_the_settings(client):
    body = client.post(
        "/explain", json={"title": "python django css java spring", "threshold": 0, "max_tags": 2}
    ).json()

    assert len(body["tags"]) == 2


def test_models_that_cannot_be_loaded_are_skipped(toy_model, tmp_path):
    toy_model.save(tmp_path / "toy", extra_metadata={"test_metrics": {"f1_micro": 0.5}})

    loaded = load_available_models([tmp_path / "missing", tmp_path / "toy"])

    assert list(loaded) == ["tfidf_logreg"]
    assert loaded["tfidf_logreg"].default.test_metrics == {"f1_micro": 0.5}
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


def test_predict_file_applies_threshold_and_max_tags(client):
    content = b"python django css java spring\njava"

    capped = upload(client, "q.txt", content, threshold="tfidf_logreg:0", max_tags=2).json()
    strict = upload(client, "q.txt", content, threshold="tfidf_logreg:1").json()

    assert [len(row["predictions"]["tfidf_logreg"]) for row in capped["rows"]] == [2, 2]
    assert (capped["thresholds"], capped["max_tags"]) == ({"tfidf_logreg": 0}, 2)
    default = upload(client, "q.txt", content).json()
    assert (default["thresholds"], default["max_tags"]) == ({"tfidf_logreg": 0.3}, None)
    assert [len(row["predictions"]["tfidf_logreg"]) for row in strict["rows"]] == [1, 1]
    for bad in ["tfidf_logreg:1.5", "tfidf_logreg:abc", "tfidf_logreg:nan", "tfidf_logreg"]:
        assert upload(client, "q.txt", content, threshold=bad).status_code == 422
    assert upload(client, "q.txt", content, threshold="nope:0.5").status_code == 404
    assert upload(client, "q.txt", content, max_tags=0).status_code == 422


def test_predict_file_rejects_bad_files(client, monkeypatch):
    assert upload(client, "empty.txt", b"\n  \n").status_code == 422
    assert upload(client, "empty.csv", b"").status_code == 422
    assert upload(client, "q.txt", b"java", model="nope").status_code == 404

    monkeypatch.setattr("so_tagger.api.MAX_FILE_TITLES", 2)
    assert upload(client, "q.txt", b"a\nb\nc\n").status_code == 422
