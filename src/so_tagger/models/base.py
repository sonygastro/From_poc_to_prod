"""Common interface of every tag model, so training, evaluation and the API stay model-agnostic."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from so_tagger.labels import LabelSpace
from so_tagger.metrics import binarize
from so_tagger.registry import resolve_version_dir

METADATA_FILE = "metadata.json"


@dataclass(frozen=True)
class TagScore:
    tag: str
    score: float


@dataclass(frozen=True)
class Explanation:
    """Why a title gets its score for some tags, word by word, in log-odds.

    For tag i: ``intercepts[i] + contributions[i].sum()`` is its log-odds, whose sigmoid is
    its score; ``contributions[i, j]`` is what word ``words[j]`` adds (negative: takes away).
    """

    words: list[str]  # the title split on whitespace
    tags: list[str]
    intercepts: np.ndarray  # (len(tags),)
    contributions: np.ndarray  # (len(tags), len(words))


class TagModel(ABC):
    """A model mapping question titles to one probability per tag of its label space."""

    model_type: str  # stable identifier, stored in metadata.json to reload the right class

    def __init__(self, label_space: LabelSpace, threshold: float = 0.5):
        self.label_space = label_space
        self.threshold = threshold

    @abstractmethod
    def predict_proba(self, titles: Sequence[str]) -> np.ndarray:
        """Probabilities of shape (len(titles), len(label_space))."""

    @abstractmethod
    def _save_weights(self, directory: Path) -> None: ...

    @classmethod
    @abstractmethod
    def _load(cls, directory: Path, label_space: LabelSpace, threshold: float) -> TagModel: ...

    def explain(self, title: str, tags: Sequence[str]) -> Explanation:
        """Contribution of each word of the title to each tag; ValueError for an unknown tag."""
        raise NotImplementedError(f"the {self.model_type} model cannot explain its predictions")

    def predict(
        self, titles: Sequence[str], threshold: float | None = None, max_tags: int | None = None
    ) -> list[list[TagScore]]:
        """Predicted tags per title (at least one), most likely first.

        ``threshold`` defaults to the model's own, tuned on validation; no ``max_tags``: no cap.
        """
        proba = self.predict_proba(titles)
        selected = binarize(proba, self.threshold if threshold is None else threshold, max_tags)
        results = []
        for row_proba, row_selected in zip(proba, selected, strict=True):
            cols = np.flatnonzero(row_selected)
            cols = cols[np.argsort(-row_proba[cols])]
            results.append(
                [TagScore(self.label_space.classes[c], round(float(row_proba[c]), 4)) for c in cols]
            )
        return results

    def save(self, directory: Path, extra_metadata: dict[str, Any] | None = None) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self._save_weights(directory)
        metadata = {
            "model_type": self.model_type,
            "classes": self.label_space.classes,
            "threshold": self.threshold,
            **(extra_metadata or {}),
        }
        (directory / METADATA_FILE).write_text(json.dumps(metadata, indent=2))


def load_metadata(directory: str | Path) -> dict[str, Any]:
    """Metadata of a model version; a model type directory gives its production version's."""
    return json.loads((resolve_version_dir(directory) / METADATA_FILE).read_text())


def load_model(directory: str | Path) -> TagModel:
    """Reload a model version, or the production version of a model type directory.

    The deep-learning stack is only imported when needed.
    """
    directory = resolve_version_dir(directory)
    metadata = load_metadata(directory)
    model_type = metadata["model_type"]

    if model_type == "tfidf_logreg":
        from so_tagger.models.ml import TfidfLogRegTagger as model_cls
    elif model_type == "bert":
        from so_tagger.models.bert import BertTagger as model_cls
    else:
        raise ValueError(f"Unknown model type {model_type!r} in {directory}")

    return model_cls._load(directory, LabelSpace(metadata["classes"]), metadata["threshold"])
