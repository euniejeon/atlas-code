"""Serves an exported checkpoint to RoboLab's pi0 client over a websocket.

Builds the policy as openpi's ``create_trained_policy`` does for PyTorch
checkpoints, with the normalization statistics stored in the checkpoint.

Usage: python -m atlas.serve --dir EXPORTED_CHECKPOINT --port 8000
"""

import argparse
import os
from pathlib import Path

os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")


def load_policy(checkpoint: Path, config_name: str):
    from openpi import transforms
    from openpi.policies.policy import Policy
    from openpi.shared import normalize
    from openpi.training import config as openpi_config

    from atlas.openpi_configs import register

    register()
    cfg = openpi_config.get_config(config_name)
    model = cfg.model.load_pytorch(cfg, str(checkpoint / "model.safetensors"))
    model.paligemma_with_expert.to_bfloat16_for_selected_params("bfloat16")
    data = cfg.data.create(cfg.assets_dirs, cfg.model)
    stats = normalize.load(checkpoint / "assets" / data.asset_id)
    quantiles = data.use_quantile_norm
    return Policy(
        model,
        transforms=[
            transforms.InjectDefaultPrompt(None),
            *data.data_transforms.inputs,
            transforms.Normalize(stats, use_quantiles=quantiles),
            *data.model_transforms.inputs,
        ],
        output_transforms=[
            *data.model_transforms.outputs,
            transforms.Unnormalize(stats, use_quantiles=quantiles),
            *data.data_transforms.outputs,
        ],
        metadata=cfg.policy_metadata,
        is_pytorch=True,
        pytorch_device="cuda",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True, type=Path)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--config", default="pi05_droid_jointpos")
    args = parser.parse_args()

    from openpi.serving.websocket_policy_server import WebsocketPolicyServer

    policy = load_policy(args.dir, args.config)
    server = WebsocketPolicyServer(policy=policy, host="0.0.0.0", port=args.port)
    server.serve_forever()


if __name__ == "__main__":
    main()
