#!/usr/bin/env bash
# Trains ATLAS on SUITE with 4 GPUs. Extra arguments are Hydra overrides.
# Usage: scripts/train.sh SUITE [OVERRIDES ...]
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

SUITE=$1
python -m atlas.train atlas.suite="$SUITE" atlas.run_dir="$OUT/train/$SUITE" \
  atlas.phi_head="$OUT/phi/$SUITE/phi.npz" actor.model.model_path="$BASE" "${@:2}"
