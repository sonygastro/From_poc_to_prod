import pandas as pd
import pytest

from so_tagger.data import load_posts, split_posts, to_posts
from so_tagger.labels import LabelSpace


def test_to_posts_groups_one_row_per_post_with_ordered_tags(raw_long_df):
    posts = to_posts(raw_long_df).set_index("post_id")

    assert list(posts.index) == [1, 2, 3]
    assert posts.loc[1, "tags"] == ["php", "mysql"]  # lower-cased, ordered by tag_position
    assert posts.loc[2, "tags"] == ["c#", ".net"]  # missing tag dropped
    assert posts.loc[3, "tags"] == ["java"]  # duplicate tag dropped


def test_load_posts_rejects_unexpected_schema(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"post_id": [1], "title": ["x"]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="Missing columns"):
        load_posts(path)


def test_split_is_disjoint_and_complete():
    posts = pd.DataFrame(
        {
            "post_id": range(200),
            "title": [f"title {i}" for i in range(200)],
            "tags": [["python"] if i % 2 else ["java", "spring"] for i in range(200)],
        }
    )
    split = split_posts(posts, val_size=0.15, test_size=0.15, seed=0)

    ids = [set(df["post_id"]) for df in split]
    assert sum(len(s) for s in ids) == 200
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
    assert len(split.test) == 30


def test_label_space_keeps_most_frequent_tags_with_deterministic_ties():
    label_space = LabelSpace.from_train([["a", "b"], ["a", "c"], ["b"], ["d"]], top_k=3)
    assert label_space.classes == ["a", "b", "c"]  # c and d tie at 1: alphabetical order


def test_encode_ignores_tags_outside_label_space():
    label_space = LabelSpace(["python", "java"])
    y = label_space.encode([["java", "unknown"], []])
    assert y.tolist() == [[0, 1], [0, 0]]


def test_keep_covered_drops_posts_without_known_tag():
    label_space = LabelSpace(["python"])
    posts = pd.DataFrame({"title": ["a", "b"], "tags": [["python", "x"], ["rare"]]})
    assert label_space.keep_covered(posts)["title"].tolist() == ["a"]
