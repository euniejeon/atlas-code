#!/usr/bin/env bash
# Evaluates a policy on the four tasks of SUITE: 24 episodes per task with the
# evaluation layouts (seed 101), then reports order and strict success.
# Usage: scripts/evaluate.sh SUITE [CHECKPOINT]
#   CHECKPOINT: an RLinf global_step_N directory or an openpi checkpoint
#   (default: epoch 10 of scripts/train.sh)
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

SUITE=$1
CKPT=${2:-$OUT/train/$SUITE/$SUITE/checkpoints/global_step_10}
PORT=${PORT:-8000}
NAME=$(basename "$(dirname "$(dirname "$CKPT")")")_$(basename "$CKPT")
POLICY=$CKPT
if [ -d "$CKPT/actor" ]; then
  POLICY=$OUT/export/$NAME
  [ -f "$POLICY/model.safetensors" ] || python -m atlas.export --ckpt "$CKPT" --base "$BASE" --out "$POLICY"
fi
EVAL=$OUT/eval/$SUITE/$NAME

python -m atlas.serve --dir "$POLICY" --port "$PORT" &
SERVER=$!
trap 'kill $SERVER' EXIT
until python -c "from openpi_client.websocket_client_policy import WebsocketClientPolicy as W; \
W('localhost', $PORT)" >/dev/null 2>&1; do sleep 10; done

for task in $(python -c "from atlas.suites import SUITES; print(*SUITES['$SUITE'].tasks)"); do
  python -m atlas.evaluate --robolab "$TP/RoboLab" --layout-seed 101 -- \
    --policy pi05 --task "$task" --num-envs 24 --headless --remote-port "$PORT" \
    --instruction-type default --seed 101 --rendering-type balanced --video-mode none \
    --output-folder-name "$EVAL/$task" --device cuda:0
done
python -m atlas.score --suite "$SUITE" "$EVAL"
