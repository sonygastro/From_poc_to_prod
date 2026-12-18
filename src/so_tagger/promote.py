"""Promote a candidate model version to production version of its model type.

    python -m so_tagger.promote tfidf_logreg 20261209-121940

Accepted only if the candidate beats the production version on the validation set,
significantly (paired bootstrap) and on the same data. The test set never decides.
Roll back by reverting the promotion commit.

--summary writes the decision as Markdown, accepted or refused (the training workflow puts it
in its pull request); the exit status stays 0 for accepted, 1 for refused.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from so_tagger.config import DATA_PATH, MODELS_DIR, DataConfig, model_dir_name
from so_tagger.data import load_posts, split_posts
from so_tagger.registry import POINTER_FILE, Promotion, data_fingerprint, promote

TEST_METRICS_SHOWN = ("f1_micro", "precision_at_1", "recall_at_3", "threshold")


def summary_markdown(model_type: str, version: str, decision: Promotion) -> str:
    """The decision in Markdown, in French like the pull requests: what was decided and why,
    the validation gap that decides, the test metrics for the record only."""
    verdict = "✅ Promotion acceptée" if decision.accepted else "❌ Promotion refusée"
    lines = [f"### {verdict} : `{model_type}` `{version}`", "", f"**Raison :** {decision.reason}"]
    if decision.f1_delta is not None:
        low, high = decision.interval
        lines += [
            "",
            "**Écart de F1-micro sur la validation** (candidate − production), celui qui décide : "
            f"**{decision.f1_delta:+.4f}**, intervalle à 90 % [{low:+.4f} ; {high:+.4f}]. "
            "La promotion exige que sa borne basse soit au-dessus de 0.",
        ]
    test = decision.test_metrics or {}
    candidate, production = test.get("candidate"), test.get("production")
    if candidate and production:
        lines += [
            "",
            "Métriques de **test**, pour mémoire : elles ne décident jamais.",
            "",
            "| métrique | candidate | production |",
            "|---|---:|---:|",
            *(
                f"| {name} | {candidate.get(name, '—')} | {production.get(name, '—')} |"
                for name in TEST_METRICS_SHOWN
            ),
        ]
    return "\n".join(lines) + "\n"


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
    parser.add_argument("--summary", type=Path, help="write the decision there, in Markdown")
    args = parser.parse_args(argv)

    config = DataConfig(top_k=args.top_k, seed=args.seed)
    val = split_posts(load_posts(args.data), config.val_size, config.test_size, config.seed).val
    type_dir = args.models_dir / model_dir_name(args.model_type)

    decision = promote(type_dir, args.version, val, data_fingerprint(args.data, config))
    if args.summary:
        args.summary.write_text(summary_markdown(args.model_type, args.version, decision))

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
