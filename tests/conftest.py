import pandas as pd
import pytest

from so_tagger.labels import LabelSpace
from so_tagger.models.ml import TfidfLogRegTagger

TOY_POSTS = [
    ("How to read a file in python", ["python"]),
    ("Python list comprehension with condition", ["python"]),
    ("python dictionary sort by value", ["python"]),
    ("Django model foreign key in python", ["python", "django"]),
    ("Django template not rendering", ["django"]),
    ("django queryset filter by date", ["django"]),
    ("Java ArrayList NullPointerException", ["java"]),
    ("java hashmap iteration order", ["java"]),
    ("Spring bean injection in java", ["java", "spring"]),
    ("spring boot configuration properties", ["spring"]),
    ("Center a div with css", ["css", "html"]),
    ("html form submit button css style", ["html", "css"]),
]


@pytest.fixture
def raw_long_df() -> pd.DataFrame:
    """Raw CSV format: one row per (post, tag), with the quirks of the real file."""
    return pd.DataFrame(
        {
            "post_id": [1, 1, 2, 2, 2, 3, 3],
            "tag_name": ["mysql", "PHP", "c#", None, ".net", "java", "java"],
            "tag_id": [21, 5, 9, 0, 1, 17, 17],
            "tag_position": [1, 0, 0, 1, 2, 0, 1],
            "title": ["mysql in php"] * 2 + ["read m4a tags in .NET"] * 3 + ["java q"] * 2,
        }
    )


@pytest.fixture
def toy_posts() -> pd.DataFrame:
    titles, tags = zip(*TOY_POSTS, strict=True)
    return pd.DataFrame({"post_id": range(len(titles)), "title": titles, "tags": list(tags)})


@pytest.fixture
def toy_model(toy_posts) -> TfidfLogRegTagger:
    label_space = LabelSpace.from_train(toy_posts["tags"], top_k=10)
    model = TfidfLogRegTagger(label_space, threshold=0.3)
    return model.fit(toy_posts["title"], label_space.encode(toy_posts["tags"]))
