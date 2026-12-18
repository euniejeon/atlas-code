# Environment shared by the scripts. Sourced by the other scripts.
set -euo pipefail

export ATLAS_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
TP=$ATLAS_ROOT/third_party
OUT=${ATLAS_OUTPUTS:-$ATLAS_ROOT/outputs}
BASE=${ATLAS_BASE_MODEL:-$OUT/pi05_droid_jointpos}

export PYTHONPATH=${PYTHONPATH:-}
source "$TP/RoboLab/.venv/bin/activate"
export PYTHONPATH=$ATLAS_ROOT:$TP/RLinf:$PYTHONPATH
export EMBODIED_PATH=$TP/RLinf/examples/embodiment
export OMNI_KIT_ACCEPT_EULA=Y RAY_ADDRESS=local
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
