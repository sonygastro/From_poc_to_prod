"""Promote a candidate model version to production version of its model type.

    python -m so_tagger.promote tfidf_logreg 20261209-121940

Accepted only if the candidate beats the production version on the validation set,
significantly (paired bootstrap) and on the same data. The test set never decides.
Roll back by reverting the promotion commit.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from so_tagger.config import DATA_PATH, MODELS_DIR, DataConfig, model_dir_name
from so_tagger.data import load_posts, split_posts
from so_tagger.registry import POINTER_FILE, data_fingerprint, promote


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("model_type", choices=["tfidf_logreg", "bert"])
    parser.add_argument("version", help="id of the candidate version, e.g. 20261209-121940")
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--data", type=Path, default=DATA_PATH, help="as given to the training")
    parser.add_argument("--top-k", type=int, default=DataConfig.top_k, help="as for the training")
    parser.add_argument("--seed", type=int, default=DataConfig.seed, help="as for the training")
    args = parser.parse_args(argv)

    config = DataConfig(top_k=args.top_k, seed=args.seed)
    val = split_posts(load_posts(args.data), config.val_size, config.test_size, config.seed).val
    type_dir = args.models_dir / model_dir_name(args.model_type)

    decision = promote(type_dir, args.version, val, data_fingerprint(args.data, config))

    if decision.f1_delta is not None:
        low, high = decision.interval
        interval = f"90 % interval {low:+.4f} .. {high:+.4f}"
        print(f"validation F1-micro gap: {decision.f1_delta:+.4f}  ({interval})")
        for name, metrics in decision.test_metrics.items():
            print(f"test metrics of the {name} (for the record, never decisive): {metrics}")
    if not decision.accepted:
        raise SystemExit(f"promotion refused: {decision.reason}")

    print(f"promoted {args.version}: {decision.reason}")
    print(f"{type_dir / POINTER_FILE} now points to {args.version}")
    if decision.staged:
        print(
            "its weights are staged (git add --force): commit them with the pointer and open a PR"
        )
    else:
        print(f"not in a git repository: add {type_dir / args.version} with git add --force")


if __name__ == "__main__":
    main()
