"""Evaluation of multi-label tag predictions.

Decision rule shared by every model: a tag is predicted when its probability is
>= ``threshold``; if no tag passes, the single most likely tag is predicted, since
every evaluated post has at least one true tag.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score

THRESHOLD_GRID = np.round(np.arange(0.05, 0.96, 0.05), 2)


def binarize(proba: np.ndarray, threshold: float) -> np.ndarray:
    """Probabilities -> 0/1 predictions, with at least one tag per row."""
    pred = (proba >= threshold).astype(np.int8)
    pred[np.arange(len(proba)), proba.argmax(axis=1)] = 1
    return pred


def precision_at_k(y_true: np.ndarray, proba: np.ndarray, k: int) -> float:
    """Share of the k highest-scored tags that are correct, averaged over posts."""
    top_k = np.argsort(-proba, axis=1)[:, :k]
    hits = np.take_along_axis(y_true, top_k, axis=1)
    return float(hits.mean())


def recall_at_k(y_true: np.ndarray, proba: np.ndarray, k: int) -> float:
    """Share of each post's true tags found among its k highest-scored tags."""
    top_k = np.argsort(-proba, axis=1)[:, :k]
    hits = np.take_along_axis(y_true, top_k, axis=1).sum(axis=1)
    return float((hits / y_true.sum(axis=1)).mean())


def evaluate(y_true: np.ndarray, proba: np.ndarray, threshold: float) -> dict[str, float]:
    """All the metrics reported for a model, rounded for readability."""
    y_pred = binarize(proba, threshold)
    scores = {
        "f1_micro": f1_score(y_true, y_pred, average="micro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "precision_micro": precision_score(y_true, y_pred, average="micro", zero_division=0),
        "recall_micro": recall_score(y_true, y_pred, average="micro", zero_division=0),
        "precision_at_1": precision_at_k(y_true, proba, 1),
        "recall_at_3": recall_at_k(y_true, proba, 3),
        "threshold": threshold,
    }
    return {name: round(float(value), 4) for name, value in scores.items()}


def tune_threshold(y_true: np.ndarray, proba: np.ndarray) -> float:
    """Global threshold maximising micro-F1 — to be called on the validation set, never on test."""
    scores = [
        f1_score(y_true, binarize(proba, t), average="micro", zero_division=0)
        for t in THRESHOLD_GRID
    ]
    return float(THRESHOLD_GRID[int(np.argmax(scores))])
