"""Machine-learning model: TF-IDF features + one logistic regression per tag."""

from __future__ import annotations

import re
from bisect import bisect_right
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
from so_tagger.models.base import Explanation, TagModel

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

    def explain(self, title: str, tags: Sequence[str]) -> Explanation:
        """Exact for this linear model: each n-gram's weight x TF-IDF value goes to the words
        it comes from, so intercept + word contributions = log-odds, with no approximation."""
        columns = [self.label_space.classes.index(tag) for tag in tags]  # ValueError: unknown
        features = self.pipeline.named_steps["features"]
        estimators = self.pipeline.named_steps["classifier"].estimators_
        words, shares = feature_shares(features, title)
        x = features.transform([title]).tocsr()
        contributions = np.zeros((len(columns), len(words)))
        intercepts = np.zeros(len(columns))
        for row, column in enumerate(columns):
            estimator = estimators[column]
            weights = estimator.coef_[0]
            intercepts[row] = estimator.intercept_[0]
            for feature, value in zip(x.indices, x.data, strict=True):
                contributions[row] += weights[feature] * value * shares[feature]
        return Explanation(words, list(tags), intercepts, contributions)

    def _save_weights(self, directory: Path) -> None:
        joblib.dump(self.pipeline, directory / self.weights_file)

    @classmethod
    def _load(cls, directory: Path, label_space: LabelSpace, threshold: float) -> TfidfLogRegTagger:
        pipeline = joblib.load(directory / cls.weights_file)
        return cls(label_space, threshold, pipeline=pipeline)


def feature_shares(features: FeatureUnion, title: str) -> tuple[list[str], dict[int, np.ndarray]]:
    """Words of the title (split on whitespace, as the character analyzer does), and for each
    feature of the title the share of it that each word carries (the shares sum to 1).

    A word n-gram is shared equally by its words; a character n-gram goes to the words it comes
    from, in proportion to its occurrences in each.
    """
    text = title.lower()
    spans = [m.span() for m in re.finditer(r"\S+", text)]
    starts = [start for start, _ in spans]
    shares: dict[int, np.ndarray] = {}

    def add(feature: int, word: int, weight: float) -> None:
        shares.setdefault(feature, np.zeros(len(spans)))[word] += weight

    offset = 0
    for _, vectorizer in features.transformer_list:
        vocabulary = vectorizer.vocabulary_
        if vectorizer.analyzer == "word":
            tokens = [
                (m.group(), bisect_right(starts, m.start()) - 1)
                for m in re.finditer(vectorizer.token_pattern, text)
            ]
            low, high = vectorizer.ngram_range
            for n in range(low, high + 1):
                for i in range(len(tokens) - n + 1):
                    gram = tokens[i : i + n]
                    feature = vocabulary.get(" ".join(token for token, _ in gram))
                    if feature is not None:
                        for _, word in gram:
                            add(offset + feature, word, 1 / n)
        elif vectorizer.analyzer == "char_wb":
            analyze = vectorizer.build_analyzer()
            for word, (start, end) in enumerate(spans):
                for gram in analyze(text[start:end]):
                    feature = vocabulary.get(gram)
                    if feature is not None:
                        add(offset + feature, word, 1)
        else:
            raise NotImplementedError(f"no explanation for the {vectorizer.analyzer!r} analyzer")
        offset += len(vocabulary)
    words = [title[start:end] for start, end in spans]
    return words, {feature: share / share.sum() for feature, share in shares.items()}
