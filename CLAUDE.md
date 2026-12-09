# CLAUDE.md

## Data leakage

Fit every target-derived statistic on train and tune on validation: the tag vocabulary (`LabelSpace.from_train` on `split.train`), decision thresholds (`tune_threshold` on val), hyperparameters and early stopping (val scores). The test split is read once, for the final `test_metrics` that `so_tagger.evaluate` checks: a number computed on test is a report, never an input. Leakage inflates exactly the metrics the CI gate trusts.

## Agent skills

### Issue tracker

Issues are tracked in GitHub Issues (sonygastro/From_poc_to_prod) via the `gh` CLI. See `docs/agents/issue-tracker.md`.

### Triage labels

Default vocabulary: needs-triage, needs-info, ready-for-agent, ready-for-human, wontfix. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: one `GLOSSARY.md` + `docs/adr/` at the repo root. See `docs/agents/domain.md`.
