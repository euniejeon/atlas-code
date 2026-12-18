"""Env worker that shapes the rewards chunk by chunk (``atlas.shaping.episodic``).

The potential of the state after chunk t is taken from the observation the
rollout worker sees next. Where an episode ended during the chunk, it is the
potential of the last observation of that episode instead (``final_phi``,
1 after success), and the potential of the observation that follows the
rollout window shapes the window's last chunk.
"""

import torch
from rlinf.workers.env.env_worker import EnvWorker

from atlas.phi.shaping import add_to_last_step, task_potential


class AtlasEnvWorker(EnvWorker):
    def init_worker(self):
        super().init_worker()
        atlas = self.cfg.atlas
        self.shaping_weight = atlas.shaping.weight if atlas.shaping.episodic else 0.0
        self.potential = {}

    def compute_bootstrap_rewards(
        self, env_output, bootstrap_values, reward_model_output, rollout_result=None, stage_id=0
    ):
        rewards = super().compute_bootstrap_rewards(
            env_output, bootstrap_values, reward_model_output
        )
        if not self.shaping_weight or rollout_result is None:
            return rewards
        inputs = rollout_result.forward_inputs
        potential = task_potential(inputs["phi"].float(), inputs["group_key"].long())
        previous = self.potential.get(stage_id)
        self.potential[stage_id] = potential
        if rewards is None or previous is None:
            return rewards
        final = task_potential(inputs["final_phi"].float(), inputs["final_group_key"].long())
        ended = env_output.dones[:, -1].to(potential.device)
        following = torch.where(ended, final, potential)
        term = self.cfg.algorithm.gamma * following - previous
        return add_to_last_step(rewards, self.shaping_weight * term.to(rewards.device))
