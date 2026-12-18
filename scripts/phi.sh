#!/usr/bin/env bash
# Collects rollouts of the base policy on SUITE (one GPU) and fits Phi.
# Usage: scripts/phi.sh SUITE [SEED ...]
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

SUITE=$1
SEEDS=${*:2}
SEEDS=${SEEDS:-0}
dirs=()
for seed in $SEEDS; do
  dir=$OUT/phi/$SUITE/rollouts_seed$seed
  python -m atlas.collect atlas.suite="$SUITE" atlas.collect_dir="$dir" \
    actor.model.model_path="$BASE" env.eval.seed="$seed"
  dirs+=("$dir")
done
python -m atlas.phi.fit --suite "$SUITE" --out "$OUT/phi/$SUITE/phi.npz" "${dirs[@]}"
