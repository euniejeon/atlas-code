"""Rollout worker that attaches the group key and the skill potentials to each chunk."""

from collections import Counter
from pathlib import Path

import numpy as np
from rlinf.workers.rollout.hf.huggingface_worker import MultiStepRolloutWorker

from atlas.openpi_configs import register
from atlas.phi.head import PhiHead, PrefixFeatures

register()


class AtlasRolloutWorker(MultiStepRolloutWorker):
    """With ``atlas.phi_head`` set, stores ``phi`` [B, 2] in the forward inputs.

    With ``atlas.shaping.episodic`` it also stores ``final_phi`` and
    ``final_group_key``, those of the last observation of an episode that ended
    during the previous chunk (of the current observation otherwise).

    With ``atlas.collect_dir`` set (``atlas.collect``), writes the pooled
    features and the group key of every chunk to that directory instead.
    """

    def init_worker(self):
        super().init_worker()
        atlas = self.cfg.atlas
        self.phi_head = self.features = None
        self.collect_dir = atlas.get("collect_dir", None)
        self.episodic = bool(atlas.get("shaping", {}).get("episodic", False))
        self.forward_inputs = None
        if atlas.get("phi_head", None):
            device = next(self.hf_model.parameters()).device
            self.phi_head = PhiHead(atlas.phi_head, device=device)
            self.features = PrefixFeatures(self.hf_model, self.phi_head.layers)
        elif self.collect_dir:
            self.features = PrefixFeatures(self.hf_model, atlas.phi_layers)
            self.calls = Counter()

    def predict(self, env_obs, mode="train"):
        actions, result = super().predict(env_obs, mode=mode)
        group_key = env_obs.get("group_key", None)
        if group_key is None:
            return actions, result
        forward_inputs = result["forward_inputs"]
        forward_inputs["group_key"] = group_key
        if self.phi_head is not None:
            phi = self.phi_head(self.features.value).to(group_key.device)
            forward_inputs["phi"] = phi
            if self.episodic:
                forward_inputs["final_phi"] = phi.clone()
                forward_inputs["final_group_key"] = group_key.clone()
        self.forward_inputs = forward_inputs
        if self.collect_dir:
            self._write(self.features.value, group_key)
        return actions, result

    def get_bootstrap_values(self, final_obs):
        """Also records Phi of ``final_obs``, which the value bootstrap runs the policy on."""
        current = self.forward_inputs
        values = super().get_bootstrap_values(final_obs)
        if final_obs is not None and self.episodic and current is not None:
            last = self.forward_inputs
            if last is current:
                raise RuntimeError("atlas.shaping.episodic needs a value head")
            current["final_phi"] = last["phi"]
            current["final_group_key"] = last["group_key"]
        return values

    def bootstrap_forward_inputs(self, result):
        """The potentials the env worker needs for the last chunk of the rollout window."""
        if not self.episodic:
            return {}
        keys = ("phi", "group_key", "final_phi", "final_group_key")
        return {k: result["forward_inputs"][k] for k in keys}

    def _write(self, features, group_key):
        group_key = group_key.cpu().numpy()
        tasks = np.unique(group_key // 10)
        if len(tasks) != 1:
            raise ValueError("an environment instance must run a single task")
        task = int(tasks[0])
        call = self.calls[task]
        self.calls[task] += 1
        np.savez(
            Path(self.collect_dir) / f"rank{self._rank}_task{task}_call{call:03d}.npz",
            features=features.half().cpu().numpy(),
            group_key=group_key,
        )
