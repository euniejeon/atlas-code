#!/usr/bin/env bash
# Downloads pi0.5-DROID (joint position) and converts it to PyTorch: the base policy.
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

JAX=$(python -c "from openpi.shared import download; \
print(download.maybe_download('gs://openpi-assets-simeval/pi05_droid_jointpos'))")
JAX_PLATFORMS=cpu python -c "
import runpy, sys
from atlas.openpi_configs import register
register()
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name='__main__')
" "$TP/openpi/examples/convert_jax_model_to_pytorch.py" \
  --checkpoint_dir "$JAX" --config_name pi05_droid_jointpos --output_path "$BASE" \
  --precision bfloat16
rm -rf "$BASE/assets"
cp -r "$JAX/assets" "$BASE/assets"
echo "base policy: $BASE"
