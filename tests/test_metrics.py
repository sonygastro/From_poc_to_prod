import numpy as np
import pytest

from so_tagger.metrics import binarize, evaluate, precision_at_k, recall_at_k, tune_threshold

Y_TRUE = np.array([[1, 0, 1], [0, 1, 0]])
PROBA = np.array([[0.9, 0.2, 0.6], [0.1, 0.3, 0.2]])


def test_binarize_always_predicts_at_least_one_tag():
    pred = binarize(PROBA, threshold=0.5)
    assert pred.tolist() == [[1, 0, 1], [0, 1, 0]]  # row 2: nothing >= 0.5, argmax kept


@pytest.mark.parametrize(
    ("threshold", "max_tags", "expected"),
    [
        (0.1, 1, [[1, 0, 0], [0, 1, 0]]),  # the cap keeps the most likely tag
        (0.1, 2, [[1, 0, 1], [0, 1, 1]]),
        (0.1, 10, [[1, 1, 1], [1, 1, 1]]),  # a cap above the number of tags changes nothing
        (0.99, 2, [[1, 0, 0], [0, 1, 0]]),  # threshold above every score: still one tag
        (0.5, None, [[1, 0, 1], [0, 1, 0]]),  # no cap: the threshold alone
    ],
)
def test_binarize_caps_the_number_of_tags(threshold, max_tags, expected):
    assert binarize(PROBA, threshold, max_tags).tolist() == expected


def test_binarize_cap_keeps_the_argmax_on_ties():
    tied = np.array([[0.4, 0.4, 0.1]])
    assert binarize(tied, 0.9, max_tags=1).tolist() == [[1, 0, 0]]


def test_ranking_metrics():
    assert precision_at_k(Y_TRUE, PROBA, 1) == 1.0
    assert recall_at_k(Y_TRUE, PROBA, 1) == pytest.approx((0.5 + 1.0) / 2)


def test_perfect_predictions_score_one():
    scores = evaluate(Y_TRUE, PROBA, threshold=0.5)
    assert scores["f1_micro"] == scores["f1_macro"] == 1.0


def test_tune_threshold_picks_value_that_separates_classes():
    threshold = tune_threshold(Y_TRUE, PROBA)
    assert evaluate(Y_TRUE, PROBA, threshold)["f1_micro"] == 1.0
