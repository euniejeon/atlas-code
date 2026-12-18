"""Object layout randomization used in training and evaluation.

Two levels, both on top of the jitter defined by each task:

* a base layout per environment, drawn deterministically from the layout seed
  and accepted only if the objects stay put when the physics runs;
* a uniform pose perturbation at every reset (``reset_pose_randomize``).
"""

import random
from dataclasses import dataclass

import torch

FIXED_ASSETS = {"robot", "table", "scene", "dome_light", "sphere_light"}
RESET_EVENT = "reset_pose_randomize"


@dataclass(frozen=True)
class LayoutCfg:
    seed: int
    base_xy: float = 0.07
    reset_xy: float = 0.07
    reset_yaw: float = 0.5
    collision_margin: float = 0.02
    rounds: int = 12
    settle_steps: int = 30
    tolerance: float = 0.01


def reset_pose_events(cfg: LayoutCfg):
    """``events`` argument of RoboLab's ``create_env``.

    The term name sorts after ``reset``, so it runs after the scene is reset to
    its default state.
    """

    def events(env_cfg):
        from isaaclab.managers import EventTermCfg
        from robolab.core.events.reset_pose import reset_pose_uniform

        objects = [
            name
            for name in dir(env_cfg.scene)
            if not name.startswith("_")
            and getattr(getattr(env_cfg.scene, name, None), "init_state", None) is not None
            and name not in FIXED_ASSETS
        ]
        xy, yaw = cfg.reset_xy, cfg.reset_yaw
        return {
            RESET_EVENT: EventTermCfg(
                func=reset_pose_uniform,
                mode="reset",
                params={
                    "pose_range": {"x": (-xy, xy), "y": (-xy, xy), "yaw": (-yaw, yaw)},
                    "velocity_range": {},
                    "asset_cfg": objects,
                    "collision_margin": cfg.collision_margin,
                    "max_retries": 100,
                },
            )
        }

    return events


def _settle(env, steps: int) -> None:
    """Steps the physics only; the arm receives no command."""
    dt = env.sim.get_physics_dt()
    for _ in range(steps):
        env.sim.step(render=False)
        env.scene.update(dt)


def _set_reset_range(env, pose_range):
    manager = env.event_manager
    term = manager.get_term_cfg(RESET_EVENT)
    previous = dict(term.params["pose_range"])
    term.params["pose_range"] = pose_range
    manager.set_term_cfg(RESET_EVENT, term)
    return previous


def apply_base_layout(env, cfg: LayoutCfg) -> int:
    """Moves the default pose of every object, separately in every environment.

    Candidates are uniform in ``base_xy`` around the authored position, inside
    the bounding box of the authored positions padded by ``base_xy``. A
    candidate is kept if, after a reset and a few physics steps, the object moved
    less than ``tolerance`` in xy and rests at its usual height. Rejected ones are
    drawn again, for up to ``rounds`` rounds, and then keep the authored pose.
    Returns the number of objects left at the authored pose.
    """
    paused = _set_reset_range(env, {"x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (0.0, 0.0)})
    num_envs = env.num_envs
    names = [n for n in sorted(env.scene.rigid_objects) if n not in FIXED_ASSETS]
    assets = {n: env.scene.rigid_objects[n] for n in names}
    authored = {n: assets[n].data.default_root_state[:, 0:3].clone() for n in names}
    xs = torch.cat([authored[n][:, 0] for n in names])
    ys = torch.cat([authored[n][:, 1] for n in names])
    pad = cfg.base_xy
    x_lo, x_hi = float(xs.min()) - pad, float(xs.max()) + pad
    y_lo, y_hi = float(ys.min()) - pad, float(ys.max()) + pad

    def local_pos(name):
        return assets[name].data.root_pos_w.detach() - env.scene.env_origins

    env.reset()
    _settle(env, cfg.settle_steps)
    rest_z = {n: local_pos(n)[:, 2].clone() for n in names}

    fixed = {n: [False] * num_envs for n in names}
    current = {n: authored[n].clone() for n in names}
    for rnd in range(cfg.rounds):
        pending = [(n, e) for n in names for e in range(num_envs) if not fixed[n][e]]
        if not pending:
            break
        for n, e in pending:
            ox, oy = float(authored[n][e, 0]), float(authored[n][e, 1])
            rng = random.Random(f"{cfg.seed}|{n}|{e}|{rnd}")
            for _ in range(60):
                cx, cy = ox + rng.uniform(-pad, pad), oy + rng.uniform(-pad, pad)
                if x_lo <= cx <= x_hi and y_lo <= cy <= y_hi:
                    break
            else:
                cx, cy = ox, oy
            current[n][e, 0], current[n][e, 1] = cx, cy
        for n in names:
            assets[n].data.default_root_state[:, 0:3] = current[n]
        env.reset()
        _settle(env, cfg.settle_steps)
        for n in names:
            pos = local_pos(n)
            drift = (pos[:, 0:2] - current[n][:, 0:2]).norm(dim=-1)
            sink = (pos[:, 2] - rest_z[n]).abs()
            for e in range(num_envs):
                if drift[e] <= cfg.tolerance and sink[e] <= cfg.tolerance:
                    fixed[n][e] = True

    stuck = [(n, e) for n in names for e in range(num_envs) if not fixed[n][e]]
    for n, e in stuck:
        current[n][e] = authored[n][e]
    for n in names:
        assets[n].data.default_root_state[:, 0:3] = current[n]
    env.reset()
    _settle(env, cfg.settle_steps)
    _set_reset_range(env, paused)
    return len(stuck)


def with_layout(create_env, layout: LayoutCfg):
    """Wraps RoboLab's ``create_env`` with both levels of layout randomization."""

    def wrapped(*args, **kwargs):
        env, env_cfg = create_env(*args, events=reset_pose_events(layout), **kwargs)
        stuck = apply_base_layout(env, layout)
        if stuck:
            print(f"[atlas] {stuck} objects kept their authored pose", flush=True)
        return env, env_cfg

    return wrapped
