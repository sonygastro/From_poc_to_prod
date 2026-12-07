"""Loading, cleaning and splitting the StackOverflow posts dataset.

The raw CSV is in *long* format: one row per (post, tag) pair. Models need one row
per post, with the title as input and the list of tags as target.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

REQUIRED_COLUMNS = {"post_id", "tag_name", "tag_position", "title"}
OTHER = "__other__"


def load_posts(path: str | Path) -> pd.DataFrame:
    """Read the raw CSV and return one row per post (``post_id``, ``title``, ``tags``)."""
    raw = pd.read_csv(path)
    missing = REQUIRED_COLUMNS - set(raw.columns)
    if missing:
        raise ValueError(f"Missing columns in {path}: {sorted(missing)}")
    return to_posts(raw)


def to_posts(raw: pd.DataFrame) -> pd.DataFrame:
    """Group the long (post, tag) rows into one row per post.

    Tags are lower-cased, de-duplicated and kept in ``tag_position`` order, so the
    first tag of the list is the post's primary tag. Rows with no tag or no title
    are dropped.
    """
    clean = raw.dropna(subset=["tag_name", "title"]).copy()
    clean["tag_name"] = clean["tag_name"].str.strip().str.lower()
    clean["title"] = clean["title"].str.strip()
    clean = clean[(clean["tag_name"] != "") & (clean["title"] != "")]
    clean = clean.drop_duplicates(subset=["post_id", "tag_name"])

    return (
        clean.sort_values(["post_id", "tag_position"])
        .groupby("post_id", sort=True)
        .agg(title=("title", "first"), tags=("tag_name", list))
        .reset_index()
    )


@dataclass(frozen=True)
class DatasetSplit:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame

    def __iter__(self):
        """Allows ``train, val, test = split``."""
        return iter((self.train, self.val, self.test))


def split_posts(posts: pd.DataFrame, val_size: float, test_size: float, seed: int) -> DatasetSplit:
    """Split posts into train / val / test, stratified on the primary tag.

    Full multi-label stratification would need an extra dependency; stratifying on
    the primary tag keeps the tag distribution close across splits, which is what
    matters for a fair evaluation.
    """
    train_val, test = train_test_split(
        posts, test_size=test_size, random_state=seed, stratify=_stratify_key(posts)
    )
    relative_val = val_size / (1.0 - test_size)
    train, val = train_test_split(
        train_val,
        test_size=relative_val,
        random_state=seed,
        stratify=_stratify_key(train_val),
    )
    return DatasetSplit(
        train=train.reset_index(drop=True),
        val=val.reset_index(drop=True),
        test=test.reset_index(drop=True),
    )


def _stratify_key(posts: pd.DataFrame, min_count: int = 10) -> pd.Series:
    """Primary tag of each post; rare primary tags are grouped so every stratum can split."""
    primary = posts["tags"].str[0]
    counts = primary.value_counts()
    rare = counts[counts < min_count].index
    return primary.where(~primary.isin(rare), OTHER)
