"""openpi configs of the pi0.5 DROID joint-position policy.

``pi05_droid_jointpos`` serves the policy to RoboLab's evaluation client.
``pi05_robolab_rl`` is the same model and transforms with the observation keys
of RLinf: 7 joints as deltas, the gripper as an absolute value.
"""

import dataclasses

import einops
import numpy as np
import openpi.models.pi0_config as pi0_config
import openpi.transforms as _transforms
from openpi.models import model as _model
from openpi.policies import droid_policy
from openpi.training import config as _config

JOINT_MASK = _transforms.make_bool_mask(7, -1)


def _parse_image(image) -> np.ndarray:
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
    if image.shape[0] == 3:
        image = einops.rearrange(image, "c h w -> h w c")
    return image


@dataclasses.dataclass(frozen=True)
class RLinfDroidInputs(_transforms.DataTransformFn):
    """``droid_policy.DroidInputs`` for the observation keys of RLinf."""

    def __call__(self, data: dict) -> dict:
        base = _parse_image(data["observation/image"])
        wrist = _parse_image(data["observation/wrist_image"])
        names = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
        inputs = {
            "state": np.asarray(data["observation/state"]),
            "image": dict(zip(names, (base, wrist, np.zeros_like(base)), strict=True)),
            "image_mask": dict(zip(names, (np.True_, np.True_, np.False_), strict=True)),
        }
        if "actions" in data:
            inputs["actions"] = np.asarray(data["actions"])
        if "prompt" in data:
            prompt = data["prompt"]
            inputs["prompt"] = prompt.decode("utf-8") if isinstance(prompt, bytes) else prompt
        return inputs


def _data_config(inputs: _transforms.DataTransformFn) -> _config.SimpleDataConfig:
    return _config.SimpleDataConfig(
        assets=_config.AssetsConfig(asset_id="droid"),
        data_transforms=lambda model: _transforms.Group(
            inputs=[inputs, _transforms.DeltaActions(JOINT_MASK)],
            outputs=[_transforms.AbsoluteActions(JOINT_MASK), droid_policy.DroidOutputs()],
        ),
        base_config=_config.DataConfig(prompt_from_task=True),
    )


MODEL = pi0_config.Pi0Config(pi05=True, action_horizon=15)
CONFIGS = (
    _config.TrainConfig(
        name="pi05_droid_jointpos",
        model=MODEL,
        data=_data_config(droid_policy.DroidInputs(model_type=_model.ModelType.PI05)),
    ),
    _config.TrainConfig(name="pi05_robolab_rl", model=MODEL, data=_data_config(RLinfDroidInputs())),
)


def register() -> None:
    """Makes the configs available to openpi and to RLinf."""
    registries = [_config._CONFIGS_DICT]
    try:
        from rlinf.models.embodiment.openpi import dataconfig

        registries.append(dataconfig._CONFIGS_DICT)
    except ImportError:
        pass
    for registry in registries:
        for cfg in CONFIGS:
            registry[cfg.name] = cfg
