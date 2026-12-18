"""Converts an RLinf checkpoint into an openpi PyTorch checkpoint for serving.

The LoRA adapters are merged into the backbone and the value head is dropped.

Usage: python -m atlas.export --ckpt RUN/checkpoints/global_step_10 --base BASE_MODEL --out OUT
"""

import argparse
import json
import shutil
from pathlib import Path

import safetensors.torch
import torch
from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
from openpi.training import config as openpi_config
from peft import LoraConfig, get_peft_model

from atlas.openpi_configs import register

# The target modules of RLinf's LoRA.
LORA_TARGETS = (
    "proj qkv fc1 fc2 q kv fc3 out_proj "
    "q_proj k_proj v_proj o_proj gate_proj up_proj down_proj lm_head"
).split()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True, type=Path, help="RLinf global_step_N directory")
    parser.add_argument("--base", required=True, type=Path, help="base model with assets/")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--config", default="pi05_droid_jointpos")
    args = parser.parse_args()

    register()
    train_cfg = openpi_config.get_config(args.config)
    model = PI0Pytorch(config=train_cfg.model)
    weights = args.ckpt / "actor" / "model_state_dict" / "full_weights.pt"
    state = torch.load(weights, map_location="cpu", mmap=True, weights_only=False)

    lora = [k for k in state if ".lora_A." in k]
    if lora:
        rank = state[lora[0]].shape[0]
        config = LoraConfig(r=rank, lora_alpha=rank, lora_dropout=0.0, target_modules=LORA_TARGETS)
        backbone = model.paligemma_with_expert
        backbone.paligemma = get_peft_model(backbone.paligemma, config)
        model.load_state_dict({k: state[k] for k in model.state_dict()}, strict=True)
        backbone.paligemma = backbone.paligemma.merge_and_unload()
    else:
        model.load_state_dict({k: state[k] for k in model.state_dict()}, strict=True)

    args.out.mkdir(parents=True, exist_ok=True)
    safetensors.torch.save_model(model, str(args.out / "model.safetensors"))
    if not (args.out / "assets").exists():
        shutil.copytree(args.base / "assets", args.out / "assets")
    (args.out / "config.json").write_text(
        json.dumps(
            {
                "openpi_config": args.config,
                "action_horizon": train_cfg.model.action_horizon,
                "exported_from": str(args.ckpt),
            },
            indent=2,
        )
    )
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
