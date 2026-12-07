"""Machine-learning model: TF-IDF features + one logistic regression per tag."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import FeatureUnion, Pipeline

from so_tagger.config import AUTHOR
from so_tagger.labels import LabelSpace
from so_tagger.models.base import TagModel

# Keeps tech tokens whole: "c#", "c++", ".net", "asp.net", "node.js", "objective-c".
# A trailing dot ("value.") is not part of the token.
TOKEN_PATTERN = r"\.?[a-z0-9][a-z0-9#+\-]*(?:\.[a-z0-9#+\-]+)*"


def build_pipeline(C: float = 10.0) -> Pipeline:
    """Word n-grams capture keywords; character n-grams add robustness to typos and rare words."""
    features = FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(token_pattern=TOKEN_PATTERN, ngram_range=(1, 2), sublinear_tf=True),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True
                ),
            ),
        ]
    )
    classifier = OneVsRestClassifier(LogisticRegression(C=C, max_iter=2000), n_jobs=-1)
    return Pipeline([("features", features), ("classifier", classifier)])


class TfidfLogRegTagger(TagModel):
    model_type = "tfidf_logreg"
    weights_file = f"{AUTHOR}_tfidf_logreg.joblib"

    def __init__(
        self,
        label_space: LabelSpace,
        threshold: float = 0.5,
        C: float = 10.0,
        pipeline: Pipeline | None = None,
    ):
        super().__init__(label_space, threshold)
        self.pipeline = pipeline if pipeline is not None else build_pipeline(C)

    def fit(self, titles: Sequence[str], y: np.ndarray) -> TfidfLogRegTagger:
        self.pipeline.fit(list(titles), y)
        return self

    def predict_proba(self, titles: Sequence[str]) -> np.ndarray:
        return self.pipeline.predict_proba(list(titles))

    def _save_weights(self, directory: Path) -> None:
        joblib.dump(self.pipeline, directory / self.weights_file)

    @classmethod
    def _load(cls, directory: Path, label_space: LabelSpace, threshold: float) -> TfidfLogRegTagger:
        pipeline = joblib.load(directory / cls.weights_file)
        return cls(label_space, threshold, pipeline=pipeline)
