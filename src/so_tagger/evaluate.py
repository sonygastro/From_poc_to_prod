"""Re-evaluate saved models on the test split, straight from disk.

    python -m so_tagger.evaluate models/<model_dir> [models/<model_dir> ...]

A model type directory is checked through its production version.

Proves the saved artifacts reproduce the reported numbers (same split, same seed).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from so_tagger.config import DATA_PATH, DataConfig
from so_tagger.data import load_posts, split_posts
from so_tagger.metrics import evaluate
from so_tagger.models import load_model
from so_tagger.models.base import METADATA_FILE, load_metadata

# Both sides are rounded to 4 decimals: allow one flip of the last digit (float noise
# across platforms, e.g. BERT f1_macro 0.4926 vs 0.4927), nothing more.
METRIC_TOLERANCE = 1.5e-4


def evaluate_saved(model_dir: Path, data_path: Path = DATA_PATH) -> dict[str, float]:
    config = DataConfig()
    model = load_model(model_dir)
    test = split_posts(load_posts(data_path), config.val_size, config.test_size, config.seed).test
    test = model.label_space.keep_covered(test)
    y_test = model.label_space.encode(test["tags"])
    return evaluate(y_test, model.predict_proba(test["title"].tolist()), model.threshold)


def unreproduced_metrics(model_dir: Path, scores: dict[str, float]) -> list[str]:
    """Recomputed scores that don't match the test_metrics saved in metadata.json."""
    reported = load_metadata(model_dir).get("test_metrics")
    if not reported:
        return [f"{model_dir.name}: no test_metrics in {METADATA_FILE}"]
    return [
        f"{model_dir.name}: {m} reported {reported.get(m)} but reproduced {value}"
        for m, value in scores.items()
        if m not in reported or abs(value - reported[m]) > METRIC_TOLERANCE
    ]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dirs", nargs="+", type=Path)
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    args = parser.parse_args(argv)

    rows = {model_dir.name: evaluate_saved(model_dir, args.data) for model_dir in args.model_dirs}
    metrics = list(next(iter(rows.values())))
    width = max(len(name) for name in rows)
    print(f"{'model':<{width}}  " + "  ".join(f"{m:>15}" for m in metrics))
    for name, scores in rows.items():
        print(f"{name:<{width}}  " + "  ".join(f"{scores[m]:>15.4f}" for m in metrics))

    errors = [e for d in args.model_dirs for e in unreproduced_metrics(d, rows[d.name])]
    if errors:
        raise SystemExit("Metrics not reproduced:\n" + "\n".join(errors))


if __name__ == "__main__":
    main()
