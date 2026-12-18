#!/usr/bin/env bash
# Train a TF-IDF candidate version, try to promote it, and commit the result on a new branch.
#
#     scripts/train_candidate.sh <C> <seed>
#
# Run by the "Entraîner une version candidate" workflow (.github/workflows/train.yml), which then
# pushes the branch and opens the pull request; works the same from a clean local checkout.
# The commit holds the version's metadata and report, plus its weights and the PRODUCTION
# pointer if the promotion accepted it. Writes to $OUT (default: a temporary directory) the
# branch name, the pull request title and body (body.md), and the training and promotion logs.
set -euo pipefail

C=${1:?usage: scripts/train_candidate.sh <C> <seed>}
SEED=${2:?usage: scripts/train_candidate.sh <C> <seed>}
OUT=${OUT:-$(mktemp -d)}
TYPE_DIR=models/franklin_kalfadang_tfidf_logreg

if [ -n "$(git status --porcelain -- src pyproject.toml uv.lock models reports)" ]; then
  echo "uncommitted changes in the code, models or reports: start from a clean checkout" >&2
  exit 1
fi
mkdir -p "$OUT"
rm -f "$OUT/summary.md"
commit=$(git rev-parse --short HEAD)

uv run python -m so_tagger.train ml --C "$C" --seed "$SEED" | tee "$OUT/train.log"
metadata=$(git ls-files --others --exclude-standard -- "$TYPE_DIR/*/metadata.json")
if [ -z "$metadata" ] || [ "$(wc -l <<< "$metadata")" -ne 1 ]; then
  echo "expected exactly one new version in $TYPE_DIR, found: ${metadata:-none}" >&2
  exit 1
fi
version=$(basename "$(dirname "$metadata")")

if uv run python -m so_tagger.promote tfidf_logreg "$version" --seed "$SEED" \
     --summary "$OUT/summary.md" 2>&1 | tee "$OUT/promote.log"; then  # pipefail: promote's status
  promoted=true
elif [ -s "$OUT/summary.md" ]; then
  promoted=false  # refused: the summary says why
else
  echo "the promotion did not reach a decision" >&2
  exit 1
fi

branch="entrainement/tfidf_logreg-$version"
git switch -q -c "$branch"
git add -- "$TYPE_DIR/$version/metadata.json" "reports/franklin_kalfadang_tfidf_logreg_${version}_metrics.json"
if [ "$promoted" = true ]; then
  git add -- "$TYPE_DIR/PRODUCTION"  # the promotion already staged the weights (git add --force)
  outcome="promue en version de production"
  subject="Promote TF-IDF candidate $version (C=$C, seed=$SEED)"
  after="La CI vérifie que la nouvelle version de production reproduit ses métriques, puis Render la sert."
else
  outcome="refusée, reste candidate"
  subject="Add TF-IDF candidate $version (C=$C, seed=$SEED), not promoted"
  after="Seules ses métadonnées et son rapport entrent dans git (ADR-0001) : la version apparaît, grisée, dans l'onglet Modèles, et ses poids ne sont pas conservés."
fi
git commit -q -m "$subject" \
  -m "Trained on $commit by scripts/train_candidate.sh: python -m so_tagger.train ml --C $C --seed $SEED, then python -m so_tagger.promote tfidf_logreg $version."

echo "$branch" > "$OUT/branch"
echo "Version candidate TF-IDF $version (C=$C, seed=$SEED) : $outcome" > "$OUT/title"
cat > "$OUT/body.md" <<EOF
## Paramètres

| C | seed | code entraîné |
|---:|---:|---|
| $C | $SEED | \`$commit\` |

\`python -m so_tagger.train ml --C $C --seed $SEED\`, puis \`python -m so_tagger.promote tfidf_logreg $version\`.

## Décision

$(cat "$OUT/summary.md")

## Après la fusion

$after
EOF
echo "branch $branch committed; pull request title and body in $OUT"
