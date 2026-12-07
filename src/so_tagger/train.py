"""Train, evaluate and save a model.

    python -m so_tagger.train ml
    python -m so_tagger.train bert --epochs 20

Steps (identical for every model, so results are comparable):
  1. load posts and split train / val / test (stratified on the primary tag)
  2. choose the top-K tags on train only, drop posts with none of them
  3. fit on train, tune the decision threshold on val
  4. evaluate once on test, next to a naive baseline
  5. save the model to models/franklin_kalfadang_<type>/ and metrics to reports/
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from so_tagger.config import DATA_PATH, MODELS_DIR, REPORTS_DIR, DataConfig, model_dir_name
from so_tagger.data import DatasetSplit, load_posts, split_posts
from so_tagger.labels import LabelSpace
from so_tagger.metrics import evaluate, tune_threshold

DEFAULT_BACKBONE = "google/bert_uncased_L-4_H-512_A-8"  # see models/bert.py


def prepare_data(data_path: Path, config: DataConfig) -> tuple[DatasetSplit, LabelSpace, dict]:
    posts = load_posts(data_path)
    split = split_posts(posts, config.val_size, config.test_size, config.seed)
    label_space = LabelSpace.from_train(split.train["tags"], config.top_k)

    covered = DatasetSplit(
        *(label_space.keep_covered(df) for df in (split.train, split.val, split.test))
    )
    stats = {
        "n_posts": len(posts),
        "n_tags_total": int(posts["tags"].explode().nunique()),
        **{
            f"n_{name}": f"{len(getattr(covered, name))} / {len(getattr(split, name))} covered"
            for name in ("train", "val", "test")
        },
    }
    return covered, label_space, stats


def prior_baseline(y_train: np.ndarray, y_val: np.ndarray, y_test: np.ndarray) -> dict:
    """Naive reference: every post gets the train tag frequencies as probabilities."""
    prior = y_train.mean(axis=0)
    threshold = tune_threshold(y_val, np.tile(prior, (len(y_val), 1)))
    return evaluate(y_test, np.tile(prior, (len(y_test), 1)), threshold)


def train(args: argparse.Namespace) -> dict:
    config = DataConfig(top_k=args.top_k, seed=args.seed)
    split, label_space, stats = prepare_data(args.data, config)
    y_train, y_val, y_test = (label_space.encode(df["tags"]) for df in split)
    titles = {
        name: df["title"].tolist() for name, df in zip(("train", "val", "test"), split, strict=True)
    }

    start = time.perf_counter()
    history = None
    if args.model == "ml":
        from so_tagger.models.ml import TfidfLogRegTagger

        model = TfidfLogRegTagger(label_space, C=args.C).fit(titles["train"], y_train)
        hyperparams = {"C": args.C}
    else:
        from so_tagger.models.bert import BertTagger

        model = BertTagger(label_space, model_name=args.backbone)
        history = model.fit(
            titles["train"],
            y_train,
            titles["val"],
            y_val,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            head_lr=args.head_lr,
            patience=args.patience,
            seed=args.seed,
        )
        hyperparams = {
            "backbone": args.backbone,
            "max_epochs": args.epochs,
            "best_epoch": max(history, key=lambda h: h["f1_micro"])["epoch"],
            "batch_size": args.batch_size,
            "lr": args.lr,
            "head_lr": args.head_lr,
            "patience": args.patience,
        }
    train_seconds = round(time.perf_counter() - start, 1)

    model.threshold = tune_threshold(y_val, model.predict_proba(titles["val"]))
    test_metrics = evaluate(y_test, model.predict_proba(titles["test"]), model.threshold)

    report = {
        "model": model_dir_name(model.model_type),
        "data": {**asdict(config), **stats},
        "hyperparams": hyperparams,
        "train_seconds": train_seconds,
        "test_metrics": test_metrics,
        "baseline_test_metrics": prior_baseline(y_train, y_val, y_test),
        "history": history,
    }

    out_dir = args.output_dir / model_dir_name(model.model_type)
    model.save(out_dir, extra_metadata={"test_metrics": test_metrics, "hyperparams": hyperparams})
    args.reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.reports_dir / f"{model_dir_name(model.model_type)}_metrics.json"
    report_path.write_text(json.dumps(report, indent=2))

    print(json.dumps({"test": test_metrics, "baseline": report["baseline_test_metrics"]}, indent=2))
    print(f"model saved to {out_dir}\nreport saved to {report_path}")
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("model", choices=["ml", "bert"])
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--output-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR)
    parser.add_argument("--top-k", type=int, default=DataConfig.top_k)
    parser.add_argument("--seed", type=int, default=DataConfig.seed)
    ml = parser.add_argument_group("ml")
    ml.add_argument("--C", type=float, default=10.0, help="inverse regularisation strength")
    dl = parser.add_argument_group("bert")
    dl.add_argument("--backbone", default=DEFAULT_BACKBONE)
    dl.add_argument("--epochs", type=int, default=30, help="maximum, early stopping applies")
    dl.add_argument("--patience", type=int, default=5)
    dl.add_argument("--batch-size", type=int, default=32)
    dl.add_argument("--lr", type=float, default=1e-4, help="encoder learning rate")
    dl.add_argument("--head-lr", type=float, default=3e-3, help="classification head learning rate")
    return parser.parse_args(argv)


if __name__ == "__main__":
    train(parse_args())
