"""Potential-based reward shaping with the task potential of Eq. (2)-(3)."""

import torch


def active_skill(task: torch.Tensor, phase: torch.Tensor) -> torch.Tensor:
    """Tensor version of ``Suite.skill``: A, B, A->B, B->A."""
    return torch.where(
        task == 0, 0, torch.where(task == 1, 1, torch.where(task == 2, phase, 1 - phase))
    )


def task_potential(phi: torch.Tensor, group_key: torch.Tensor) -> torch.Tensor:
    """``(n + Phi_k(o)) / N``, and 1 once all N phases are done.

    phi [T, B, 2] holds both skill potentials; group_key [T, B] is
    ``task_index * 10 + phase``.
    """
    task, phase = group_key // 10, group_key % 10
    num_phases = torch.where(task < 2, 1, 2)
    active = active_skill(task, phase.clamp(max=1))
    active_phi = phi.gather(-1, active.unsqueeze(-1)).squeeze(-1)
    potential = (phase + active_phi) / num_phases
    return torch.where(phase >= num_phases, torch.ones_like(potential), potential)


def add_to_last_step(rewards: torch.Tensor, term: torch.Tensor) -> torch.Tensor:
    """Adds ``term`` to ``rewards`` [..., C] at the last step of each chunk, or to [...]."""
    out = rewards.clone().float()
    if out.dim() == term.dim() + 1:
        out[..., -1] += term
    else:
        out += term
    return out


def shape_rewards(rewards, phi, group_key, gamma: float, weight: float) -> torch.Tensor:
    """Adds ``weight * (gamma * Phi(s_{t+1}) - Phi(s_t))`` to the reward of chunk t.

    rewards [T, B] or [T, B, C] (the term goes to the last step of the chunk).
    The last chunk has no next observation and gets no shaping.
    """
    steps = min(rewards.shape[0], phi.shape[0], group_key.shape[0])
    potential = task_potential(
        phi[:steps].to(rewards.device).float(), group_key[:steps].to(rewards.device).long()
    )
    shaping = torch.zeros_like(potential)
    shaping[:-1] = gamma * potential[1:] - potential[:-1]
    out = rewards.clone().float()
    out[:steps] = add_to_last_step(out[:steps], weight * shaping)
    return out
