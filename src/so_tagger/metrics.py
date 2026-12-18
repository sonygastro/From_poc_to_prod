"""Evaluation of multi-label tag predictions.

Decision rule shared by every model: a tag is predicted when its probability is
>= ``threshold``; if no tag passes, the single most likely tag is predicted, since
every evaluated post has at least one true tag. An optional ``max_tags`` then keeps
only the most likely predicted tags (the API lets users set it; training never does).
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score

THRESHOLD_GRID = np.round(np.arange(0.05, 0.96, 0.05), 2)


def binarize(proba: np.ndarray, threshold: float, max_tags: int | None = None) -> np.ndarray:
    """Probabilities -> 0/1 predictions, with at least one tag and at most ``max_tags`` per row."""
    pred = (proba >= threshold).astype(np.int8)
    rows = np.arange(len(proba))
    pred[rows, proba.argmax(axis=1)] = 1
    if max_tags is not None:
        # stable: on ties, the tag argmax picked stays first
        ranked = np.argsort(-proba, axis=1, kind="stable")[:, :max_tags]
        kept = np.zeros_like(pred)
        kept[rows[:, None], ranked] = 1
        pred &= kept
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


def paired_bootstrap_f1_delta(
    y_new: np.ndarray,
    pred_new: np.ndarray,
    y_old: np.ndarray,
    pred_old: np.ndarray,
    draws: int = 1000,
    confidence: float = 0.90,
    seed: int = 0,
) -> tuple[float, tuple[float, float]]:
    """Micro-F1 of the new predictions minus the old ones, and its bootstrap interval.

    Paired: every draw resamples the same posts for both, so the interval measures the
    gap between the two models, not the noise of each one.
    """

    def per_post_counts(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
        tp = (pred * y).sum(axis=1)
        return np.stack([2 * tp, (pred * (1 - y)).sum(axis=1) + ((1 - pred) * y).sum(axis=1)])

    def f1_micro(counts: np.ndarray) -> np.ndarray:  # 2TP / (2TP + FP + FN)
        total = counts[0] + counts[1]
        return np.divide(counts[0], total, out=np.zeros(total.shape), where=total > 0)

    new, old = per_post_counts(y_new, pred_new), per_post_counts(y_old, pred_old)
    delta = float(f1_micro(new.sum(axis=1)) - f1_micro(old.sum(axis=1)))
    samples = np.random.default_rng(seed).integers(0, new.shape[1], size=(draws, new.shape[1]))
    deltas = f1_micro(new[:, samples].sum(axis=2)) - f1_micro(old[:, samples].sum(axis=2))
    tail = (1 - confidence) / 2 * 100
    low, high = np.percentile(deltas, [tail, 100 - tail])
    return delta, (float(low), float(high))
