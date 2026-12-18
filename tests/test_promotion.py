import shutil
import subprocess

import pytest

from so_tagger.config import PROJECT_ROOT
from so_tagger.labels import LabelSpace
from so_tagger.models.ml import TfidfLogRegTagger
from so_tagger.promote import summary_markdown
from so_tagger.registry import POINTER_FILE, create_version, production_version, promote

FINGERPRINT = "same-data"


@pytest.fixture
def bad_model(toy_posts):
    """Same tags as toy_model, but trained on labels shifted to the wrong posts."""
    label_space = LabelSpace.from_train(toy_posts["tags"], top_k=10)
    shifted = list(toy_posts["tags"][6:]) + list(toy_posts["tags"][:6])
    model = TfidfLogRegTagger(label_space, threshold=0.3)
    return model.fit(toy_posts["title"], label_space.encode(shifted))


@pytest.fixture
def type_dir(tmp_path):
    return tmp_path / "models" / "franklin_kalfadang_tfidf_logreg"


def new_version(type_dir, model, fingerprint=FINGERPRINT, test_f1=0.5):
    return create_version(
        type_dir,
        model,
        hyperparams={"C": 10.0},
        val_metrics={},
        test_metrics={"f1_micro": test_f1},
        data_fingerprint=fingerprint,
    ).name


def pointer(type_dir):
    return production_version(type_dir) if (type_dir / POINTER_FILE).exists() else None


def test_first_version_of_a_model_type_is_promoted(type_dir, toy_model, toy_posts):
    version = new_version(type_dir, toy_model)

    decision = promote(type_dir, version, toy_posts, FINGERPRINT)

    assert decision.accepted
    assert pointer(type_dir) == version


def test_clearly_better_candidate_is_promoted(type_dir, toy_model, bad_model, toy_posts):
    production = new_version(type_dir, bad_model)
    promote(type_dir, production, toy_posts, FINGERPRINT)
    candidate = new_version(type_dir, toy_model)

    decision = promote(type_dir, candidate, toy_posts, FINGERPRINT)

    assert decision.accepted, decision.reason
    assert decision.interval[0] > 0
    assert pointer(type_dir) == candidate


def test_equivalent_candidate_is_refused(type_dir, toy_model, toy_posts):
    production = new_version(type_dir, toy_model)
    promote(type_dir, production, toy_posts, FINGERPRINT)
    candidate = new_version(type_dir, toy_model)  # same model, trained again

    decision = promote(type_dir, candidate, toy_posts, FINGERPRINT)

    assert not decision.accepted
    assert "not significant" in decision.reason
    assert pointer(type_dir) == production


def test_test_metrics_are_shown_but_never_decide(type_dir, toy_model, bad_model, toy_posts):
    production = new_version(type_dir, toy_model, test_f1=0.5)
    promote(type_dir, production, toy_posts, FINGERPRINT)
    candidate = new_version(type_dir, bad_model, test_f1=0.99)  # worse on val, "better" on test

    decision = promote(type_dir, candidate, toy_posts, FINGERPRINT)

    assert not decision.accepted
    assert decision.test_metrics == {
        "candidate": {"f1_micro": 0.99},
        "production": {"f1_micro": 0.5},
    }
    assert pointer(type_dir) == production


def test_different_data_fingerprint_is_refused(type_dir, toy_model, toy_posts):
    production = new_version(type_dir, toy_model)
    promote(type_dir, production, toy_posts, FINGERPRINT)
    candidate = new_version(type_dir, toy_model, fingerprint="new-data")

    decision = promote(type_dir, candidate, toy_posts, "new-data")

    assert not decision.accepted
    assert "retrain the production configuration" in decision.reason
    assert pointer(type_dir) == production


def test_validation_set_of_other_data_is_refused(type_dir, toy_model, toy_posts):
    production = new_version(type_dir, toy_model)
    promote(type_dir, production, toy_posts, FINGERPRINT)
    candidate = new_version(type_dir, toy_model)

    decision = promote(type_dir, candidate, toy_posts, "other-split")

    assert not decision.accepted
    assert "validation set" in decision.reason


def test_unknown_version_is_refused(type_dir, toy_model, toy_posts):
    production = new_version(type_dir, toy_model)
    promote(type_dir, production, toy_posts, FINGERPRINT)

    decision = promote(type_dir, "20990101-000000", toy_posts, FINGERPRINT)

    assert not decision.accepted
    assert "unknown version" in decision.reason
    assert pointer(type_dir) == production


def test_version_without_weights_is_refused(type_dir, toy_model, toy_posts):
    version = new_version(type_dir, toy_model)
    (type_dir / version / TfidfLogRegTagger.weights_file).unlink()

    decision = promote(type_dir, version, toy_posts, FINGERPRINT)

    assert not decision.accepted
    assert "weights" in decision.reason
    assert pointer(type_dir) is None


def git(repo, *args):
    return subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
    ).stdout


def test_promoted_weights_become_committable(tmp_path, type_dir, toy_model, toy_posts):
    git(tmp_path, "init", "-q")
    shutil.copy(PROJECT_ROOT / ".gitignore", tmp_path)
    version = new_version(type_dir, toy_model)
    weights = f"models/{type_dir.name}/{version}/{TfidfLogRegTagger.weights_file}"
    assert weights not in git(tmp_path, "status", "--porcelain", "--untracked-files=all")

    promote(type_dir, version, toy_posts, FINGERPRINT)

    status = git(tmp_path, "status", "--porcelain", "--untracked-files=all")
    assert f"A  {weights}" in status
    assert f"models/{type_dir.name}/{POINTER_FILE}" in status


def test_summary_of_an_accepted_promotion(type_dir, toy_model, bad_model, toy_posts):
    production = new_version(type_dir, bad_model, test_f1=0.2)
    promote(type_dir, production, toy_posts, FINGERPRINT)
    candidate = new_version(type_dir, toy_model, test_f1=0.7)
    decision = promote(type_dir, candidate, toy_posts, FINGERPRINT)

    summary = summary_markdown("tfidf_logreg", candidate, decision)

    assert summary.startswith(f"### ✅ Promotion acceptée : `tfidf_logreg` `{candidate}`")
    assert f"**{decision.f1_delta:+.4f}**" in summary
    assert "| f1_micro | 0.7 | 0.2 |" in summary
    assert "pour mémoire" in summary


def test_summary_of_a_refused_promotion_without_comparison(type_dir, toy_model, toy_posts):
    production = new_version(type_dir, toy_model)
    promote(type_dir, production, toy_posts, FINGERPRINT)
    candidate = new_version(type_dir, toy_model, fingerprint="other-data")
    decision = promote(type_dir, candidate, toy_posts, FINGERPRINT)

    summary = summary_markdown("tfidf_logreg", candidate, decision)

    assert summary.startswith("### ❌ Promotion refusée")
    assert decision.reason in summary
    assert "Écart" not in summary and "| métrique |" not in summary
