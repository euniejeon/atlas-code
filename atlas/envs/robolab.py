"""RoboLab tasks as an RLinf environment.

Every environment instance runs one task of the suite with all of its parallel
environments: instance ``i`` runs ``tasks[i % len(tasks)]`` (all four by default).
The simulator lives in a subprocess (``SubProcIsaacLabEnv``), which steps whole
action chunks.

Observations match RoboLab's pi0 client: the over-shoulder and wrist cameras
resized with padding to 224x224, and the state is 7 joint positions plus the
gripper position. ``group_key`` is ``task_index * 10 + phase``, where the phase
is the number of completed subtasks read from RoboLab's subtask counter.
"""

import copy

import numpy as np
import torch
from omegaconf import open_dict
from rlinf.envs.isaaclab.isaaclab_env import IsaaclabBaseEnv

from atlas.envs.image import resize_with_pad
from atlas.envs.layout import LayoutCfg
from atlas.suites import SUITES


class _Simulator:
    """Runs inside the subprocess and turns RoboLab's evaluation semantics into RL ones.

    RoboLab freezes finished environments until the whole batch is reset. Here a
    reset of a subset is allowed, and the reward is +1 once, when the task
    succeeds.
    """

    def __init__(self, env):
        self.env = env
        self.device = env.device
        self._rewarded = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def reset(self, seed=None, env_ids=None):
        env = self.env
        if env_ids is None:
            env._frozen_envs[:] = False
            env._pre_step_frozen[:] = False
            env._env_results.clear()
            env._env_term_step.clear()
            self._rewarded[:] = False
        else:
            ids = torch.as_tensor(env_ids, device=env.device).reshape(-1)
            env._frozen_envs[ids] = False
            env._pre_step_frozen[ids] = False
            for i in ids.tolist():
                env._env_results.pop(i, None)
                env._env_term_step.pop(i, None)
            self._rewarded[ids] = False
        has_stepped, env._has_stepped = env._has_stepped, False
        try:
            return env.reset(seed=seed, env_ids=env_ids)
        finally:
            env._has_stepped = has_stepped

    def step(self, actions):
        """Steps a chunk [N, C, action_dim]; returns per-step rewards and flags [N, C]."""
        actions = torch.as_tensor(np.asarray(actions) if not torch.is_tensor(actions) else actions)
        rewards, terminations, truncations = [], [], []
        for i in range(actions.shape[1]):
            obs, _, terminated, truncated, _ = self.env.step(
                actions[:, i].to(device=self.device, dtype=torch.float32)
            )
            rewards.append((terminated & ~self._rewarded).float())
            self._rewarded |= terminated
            terminations.append(terminated)
            truncations.append(truncated)
        info = {"subtask_completed": self._subtasks_completed()}
        stack = lambda x: torch.stack(x, dim=1)  # noqa: E731
        return obs, stack(rewards), stack(terminations), stack(truncations), info

    def _subtasks_completed(self) -> torch.Tensor:
        from robolab.core.logging.results import get_all_env_subtask_infos

        infos = get_all_env_subtask_infos(self.env)
        out = torch.zeros(self.env.num_envs, dtype=torch.long)
        for i, info in enumerate(infos[: self.env.num_envs]):
            out[i] = int((info or {}).get("completed", 0) or 0)
        return out

    def close(self):
        self.env.close()


def _make_env_fn(
    task, instruction, num_envs, seed, layout, cam_h, cam_w, rendering_type, render_interval
):
    def make_env():
        import os

        os.environ.pop("DISPLAY", None)
        os.environ["ROBOLAB_CAM_H"] = str(cam_h)
        os.environ["ROBOLAB_CAM_W"] = str(cam_w)
        os.environ["ROBOLAB_RENDER_INTERVAL"] = str(render_interval)
        os.environ["ROBOLAB_HDF5_EXPORT"] = "0"
        import cv2  # noqa: F401  (RoboLab imports cv2 before Isaac Lab)
        from isaaclab.app import AppLauncher

        app = AppLauncher(headless=True, enable_cameras=True).app
        from robolab.core.environments import runtime
        from robolab.registrations.droid.auto_env_registrations_jointpos import (
            auto_register_droid_envs,
        )

        from atlas.envs.layout import with_layout

        auto_register_droid_envs(task=[task])
        env, env_cfg = with_layout(runtime.create_env, layout)(
            task,
            device="cuda:0",
            seed=seed,
            num_envs=num_envs,
            instruction_type="default",
            policy="pi05",
            rendering_mode=rendering_type,
        )
        if env_cfg.instruction != instruction:
            raise ValueError(f"{task}: instruction {env_cfg.instruction!r} != {instruction!r}")
        return _Simulator(env), app

    return make_env


class RoboLabEnv(IsaaclabBaseEnv):
    """RLinf environment for one task of an ATLAS suite.

    ``init_params``: ``suite``, ``tasks``, ``layout_seed``, ``layout_seed_per_instance``,
    ``cam_h``, ``cam_w``, ``rendering_type`` and ``render_interval``.
    """

    def __init__(self, cfg, num_envs, seed_offset, total_num_processes, worker_info):
        suite = SUITES[cfg.init_params.suite]
        tasks = cfg.init_params.get("tasks") or range(len(suite.tasks))
        self.task_index = int(tasks[seed_offset % len(tasks)])
        cfg = copy.deepcopy(cfg)
        with open_dict(cfg):
            cfg.init_params.id = suite.tasks[self.task_index]
            cfg.init_params.task_description = suite.instructions[self.task_index]
        self.instance = seed_offset
        self.phase = torch.zeros(num_envs, dtype=torch.long)
        super().__init__(cfg, num_envs, seed_offset, total_num_processes, worker_info)

    def _make_env_function(self):
        p = self.cfg.init_params
        layout_seed = int(p.layout_seed)
        if p.layout_seed_per_instance:
            layout_seed += self.instance
        return _make_env_fn(
            task=p.id,
            instruction=p.task_description,
            num_envs=int(p.num_envs),
            seed=self.seed,
            layout=LayoutCfg(seed=layout_seed),
            cam_h=int(p.cam_h),
            cam_w=int(p.cam_w),
            rendering_type=p.rendering_type,
            render_interval=int(p.render_interval),
        )

    def reset(self, seed=None, env_ids=None):
        if env_ids is None:
            self.phase.zero_()
        else:
            self.phase[torch.as_tensor(env_ids).cpu()] = 0
        return super().reset(seed=seed, env_ids=env_ids)

    def chunk_step(self, chunk_actions):
        """Steps a chunk in one round trip to the simulator."""
        chunk = chunk_actions.shape[1]
        obs, rewards, terminations, truncations, info = self.env.step(chunk_actions)
        self.phase = info["subtask_completed"].clone()
        obs = self._wrap_obs(obs)
        rewards, terminations = rewards.clone(), terminations.clone()
        steps = self._elapsed_steps.unsqueeze(1) + torch.arange(1, chunk + 1, device=self.device)
        truncations = truncations.clone() | (steps >= self.cfg.max_episode_steps)
        self._elapsed_steps += chunk
        self.returns += rewards.sum(dim=1)
        self.success_once = self.success_once | (rewards > 0).any(dim=1)
        episode = {
            "success_once": self.success_once.clone(),
            "return": self.returns.clone(),
            "episode_len": self.elapsed_steps.clone(),
            f"success_{self.cfg.init_params.id}": self.success_once.clone(),
        }
        episode["reward"] = episode["return"] / episode["episode_len"]
        infos = {"episode": episode}
        terminated, truncated = terminations.any(dim=1), truncations.any(dim=1)
        if self.ignore_terminations:
            infos["episode"]["success_at_end"] = terminated.clone()
        if (terminated | truncated).any() and self.auto_reset:
            obs, infos = self._handle_auto_reset(terminated | truncated, obs, infos)
        if self.auto_reset or self.ignore_terminations:
            terminations = torch.zeros_like(terminations)
            terminations[:, -1] = terminated
            truncations = torch.zeros_like(truncations)
            truncations[:, -1] = truncated
        return [obs], rewards, terminations, truncations, [infos]

    def _wrap_obs(self, obs):
        images, proprio = obs["image_obs"], obs["proprio_obs"]
        gripper = proprio["gripper_pos"].float()
        if gripper.ndim == 1:
            gripper = gripper.unsqueeze(-1)
        states = torch.cat([proprio["arm_joint_pos"].float(), gripper], dim=-1)
        return {
            "main_images": resize_with_pad(images["over_shoulder_left_camera"], 224, 224),
            "wrist_images": resize_with_pad(images["wrist_cam"], 224, 224),
            "states": states,
            "task_descriptions": [self.task_description] * self.num_envs,
            "group_key": (self.task_index * 10 + self.phase).to(states.device),
        }
