"""Predict tags from the command line.

python -m so_tagger.predict "How to parse JSON in Python?"
python -m so_tagger.predict --model models/franklin_kalfadang_bert "Center a div with CSS"
"""

from __future__ import annotations

import argparse
from pathlib import Path

from so_tagger.config import MODELS_DIR, model_dir_name
from so_tagger.models import load_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict StackOverflow tags for question titles.")
    parser.add_argument("titles", nargs="+")
    parser.add_argument("--model", type=Path, default=MODELS_DIR / model_dir_name("tfidf_logreg"))
    args = parser.parse_args()

    model = load_model(args.model)
    for title, tags in zip(args.titles, model.predict(args.titles), strict=True):
        formatted = ", ".join(f"{t.tag} ({t.score:.2f})" for t in tags)
        print(f"{title}\n  -> {formatted}")


if __name__ == "__main__":
    main()
