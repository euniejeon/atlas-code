#!/usr/bin/env bash
# Installs RoboLab (IsaacSim 5.1) and RLinf at the tested commits with the ATLAS
# patches, and adds the training stack and ATLAS to RoboLab's environment.
# PyTorch, NumPy and the IsaacSim stack keep RoboLab's versions.
set -euo pipefail

ROBOLAB_COMMIT=0aef241fb088ca21bb4ebd24448940ed56620d17
RLINF_COMMIT=4677808adb9caa5fc3eaddeed0d5e360ed66070a
OPENPI_COMMIT=c5dc4b9296a1a4739bf52828f28a579f12dce763
LEROBOT_COMMIT=0cf864870cf29f4738d3ade893e6fd13fbd7cdb5  # the one openpi pins
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
TP=$ROOT/third_party

checkout() {  # URL DIR COMMIT [PATCH]
  if [ ! -d "$2" ]; then
    git clone "$1" "$2"
    git -C "$2" checkout "$3"
    if [ $# -gt 3 ]; then git -C "$2" apply "$4"; fi
  fi
}

checkout https://github.com/NVlabs/RoboLab.git "$TP/RoboLab" "$ROBOLAB_COMMIT" "$TP/robolab.patch"
checkout https://github.com/RLinf/RLinf.git "$TP/RLinf" "$RLINF_COMMIT" "$TP/rlinf.patch"
checkout https://github.com/RLinf/openpi.git "$TP/openpi" "$OPENPI_COMMIT"

cd "$TP/RoboLab"
git lfs pull
uv venv --allow-existing --python 3.11
uv sync --extra isaac51
export VIRTUAL_ENV=$TP/RoboLab/.venv

uv pip freeze | grep -iE '^(torch|torchvision|torchaudio|triton|numpy|warp-lang|isaac|nvidia-)' \
  > "$TP/robolab-constraints.txt"
uv pip install -r "$ROOT/requirements.txt" -c "$TP/robolab-constraints.txt"
uv pip install --no-deps -e "$TP/openpi" -e "$TP/openpi/packages/openpi-client"
uv pip install --no-deps "lerobot @ git+https://github.com/huggingface/lerobot@$LEROBOT_COMMIT"
# NCCL 2.26.2 (pinned by torch 2.7.0) fails in FSDP on some Blackwell GPUs
uv pip install --no-deps nvidia-nccl-cu12==2.27.3
SITE=$("$VIRTUAL_ENV/bin/python" -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
cp -r "$TP/openpi/src/openpi/models_pytorch/transformers_replace/"* "$SITE/transformers/"
uv pip install --no-deps -e "$ROOT"
echo "installed into $VIRTUAL_ENV"
