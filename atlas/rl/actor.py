"""Actor worker of ATLAS: PPO with Phi shaping, task-wise baselines, group weights
and atomic-to-composite hidden-state distillation."""

import torch
import torch.distributed as dist
from rlinf.scheduler import Worker
from rlinf.workers.actor.fsdp_actor_worker import EmbodiedFSDPActor

from atlas.openpi_configs import register
from atlas.phi.shaping import shape_rewards
from atlas.rl.distill import HiddenStateDistillation
from atlas.suites import SUITES

register()

NUM_GROUPS = 100  # group keys are task_index * 10 + phase


def _align(group_key: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """Broadcasts group keys [T, B] to a per-chunk tensor such as advantages [T, B, 1]."""
    key = group_key[: like.shape[0]].to(like.device).long()
    return key.reshape(*key.shape, *([1] * (like.dim() - key.dim()))).expand_as(like)


def _all_reduce(x: torch.Tensor) -> torch.Tensor:
    x = x.to(Worker.torch_platform.current_device())
    dist.all_reduce(x, op=dist.ReduceOp.SUM)
    return x.cpu()


class AtlasActor(EmbodiedFSDPActor):
    def init_worker(self):
        super().init_worker()
        atlas = self.cfg.atlas
        self.group_weights = None
        self.distill = None
        if atlas.distill.weight > 0:
            self.distill = HiddenStateDistillation(
                self.model,
                SUITES[atlas.suite],
                layer=atlas.distill.layer,
                max_samples=atlas.distill.max_samples,
                align=atlas.distill.align,
                mask_padding=atlas.distill.mask_padding,
            )
            self._checked_teacher = False

    def compute_advantages_and_returns(self):
        atlas = self.cfg.atlas
        inputs = self.rollout_batch["forward_inputs"]
        group_key = inputs["group_key"]
        if atlas.shaping.weight > 0 and not atlas.shaping.episodic:
            self.rollout_batch["rewards"] = shape_rewards(
                self.rollout_batch["rewards"],
                inputs["phi"],
                group_key,
                gamma=self.cfg.algorithm.gamma,
                weight=atlas.shaping.weight,
            )
        metrics = super().compute_advantages_and_returns()
        if atlas.task_baseline:
            self.rollout_batch["advantages"] = self._normalize_per_task(
                self.rollout_batch["advantages"], group_key, atlas.min_group_size
            )
        return metrics

    def _normalize_per_task(self, adv, group_key, min_count):
        """Centers each task on its own mean over all ranks, then applies one global scale.

        A task with fewer than ``min_count`` chunks is centered on the pooled mean.
        """
        task = (_align(group_key, adv) // 10).reshape(-1).cpu()
        a = adv.detach().double().reshape(-1).cpu()
        mask = self.rollout_batch.get("loss_mask", None)
        if mask is not None:
            keep = mask[: adv.shape[0]].bool().reshape(-1).cpu()
            task, a = task[keep], a[keep]
        stats = torch.stack(
            [
                torch.bincount(task, minlength=NUM_GROUPS).double(),
                torch.bincount(task, weights=a, minlength=NUM_GROUPS),
                torch.bincount(task, weights=a * a, minlength=NUM_GROUPS),
            ]
        )
        count, total, square = _all_reduce(stats)
        n = count.sum().clamp_min(1.0)
        pooled = total.sum() / n
        mean = torch.where(count >= min_count, total / count.clamp_min(1.0), pooled)
        centered_sq = (square - 2 * mean * total + count * mean**2).sum() / n
        centered = (total - count * mean).sum() / n
        inv_std = torch.rsqrt((centered_sq - centered**2).clamp_min(0.0) + 1e-5)
        per_chunk = mean.to(adv.device)[_align(group_key, adv) // 10]
        return ((adv.double() - per_chunk) * inv_std.item()).float()

    def run_training(self):
        if self.cfg.atlas.group_weight.enabled:
            self.group_weights = self._group_weights()
        return super().run_training()

    def _group_weights(self) -> torch.Tensor:
        """Inverse-frequency weights of the (task, phase) groups, unit mean over chunks."""
        atlas = self.cfg.atlas.group_weight
        steps = self.rollout_batch["prev_logprobs"].shape[0]
        key = self.rollout_batch["forward_inputs"]["group_key"][:steps].reshape(-1).long().cpu()
        count = _all_reduce(torch.bincount(key, minlength=NUM_GROUPS).double())
        live = count > 0
        weight = torch.zeros(NUM_GROUPS, dtype=torch.float64)
        weight[live] = 1.0 / count[live].clamp_min(atlas.floor)
        weight /= (weight * count).sum() / count.sum()
        weight = weight.clamp(max=atlas.cap)
        weight /= (weight * count).sum() / count.sum()
        return weight.float()

    def extra_loss_kwargs(self, micro_batch):
        if self.group_weights is None:
            return {}
        key = micro_batch["forward_inputs"]["group_key"].reshape(-1).long()
        return {"sample_weight": self.group_weights.to(key.device)[key]}

    def auxiliary_loss(self, micro_batch, critic_warmup, metrics):
        if self.distill is None or critic_warmup:
            return None
        inputs = micro_batch["forward_inputs"]
        group_key = inputs["group_key"].reshape(-1)
        if not self._checked_teacher:
            self._check_teacher(inputs, group_key)
        out = self.distill(inputs, group_key)
        if out is None:
            return None
        loss, cos = out
        metrics["atlas/distill_loss"] = loss.detach().item()
        metrics["atlas/distill_cos"] = cos.item()
        return self.cfg.atlas.distill.weight * loss

    def _check_teacher(self, inputs, group_key):
        """On atomic rows the teacher prompt is the student prompt, token for token."""
        rows = torch.nonzero(group_key // 10 < 2).flatten()
        if rows.numel() == 0:
            return
        atomic = {k: v[rows] for k, v in inputs.items() if "/" in k or k.startswith("tokenized")}
        tokens, _ = self.distill._teacher_tokens(atomic, group_key[rows])
        if not torch.equal(
            tokens.to(atomic["tokenized_prompt"].device), atomic["tokenized_prompt"]
        ):
            raise RuntimeError("teacher prompts do not reproduce the atomic tasks' prompts")
        self._checked_teacher = True
