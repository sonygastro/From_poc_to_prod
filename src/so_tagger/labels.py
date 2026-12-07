"""The set of tags a model predicts, and the tags <-> binary matrix conversion."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd


class LabelSpace:
    """An ordered list of tags; column ``j`` of every target/probability matrix is ``classes[j]``.

    Build it with :meth:`from_train` on the **training set only**: choosing the
    top-K tags from all the data would leak test information into the model.
    """

    def __init__(self, classes: Sequence[str]):
        if len(set(classes)) != len(classes):
            raise ValueError("Duplicate tags in label space")
        self.classes: list[str] = list(classes)
        self._index = {tag: i for i, tag in enumerate(self.classes)}

    @classmethod
    def from_train(cls, tag_lists: Iterable[Sequence[str]], top_k: int) -> LabelSpace:
        """Keep the ``top_k`` most frequent tags (ties broken alphabetically, for determinism)."""
        counts = Counter(tag for tags in tag_lists for tag in tags)
        ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        return cls([tag for tag, _ in ranked[:top_k]])

    def __len__(self) -> int:
        return len(self.classes)

    def __contains__(self, tag: str) -> bool:
        return tag in self._index

    def encode(self, tag_lists: Iterable[Sequence[str]]) -> np.ndarray:
        """Tag lists -> binary matrix of shape (n_posts, n_classes). Unknown tags are ignored."""
        tag_lists = list(tag_lists)
        y = np.zeros((len(tag_lists), len(self)), dtype=np.int8)
        for row, tags in enumerate(tag_lists):
            for tag in tags:
                col = self._index.get(tag)
                if col is not None:
                    y[row, col] = 1
        return y

    def keep_covered(self, posts: pd.DataFrame) -> pd.DataFrame:
        """Drop posts that have none of the label-space tags (nothing to learn / evaluate)."""
        covered = posts["tags"].apply(lambda tags: any(tag in self for tag in tags))
        return posts[covered].reset_index(drop=True)
