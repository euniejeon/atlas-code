"""Phase-conditioned atomic-to-composite hidden-state alignment (Eq. 4).

For a composite chunk in phase p, the student is the policy given the composite
instruction and the teacher is the same policy given the atomic instruction of
phase p, under stop-gradient. The loss compares the outputs of one decoder
layer of the prefix on the language tokens, normalized by the teacher's mean
square. ``align`` chooses the tokens that are compared:

- ``position``: the prompt tokens, position by position (with ``mask_padding``,
  only positions that are valid in both prompts);
- ``subtask``: the tokens of the current subtask's clause in the composite
  prompt and the same tokens in the atomic prompt (the instruction without its
  first word, so a capitalized verb still matches);
- ``mean``: the mean over the valid prompt tokens.
"""

import torch
from openpi.models import model as _model
from openpi.models.tokenizer import PaligemmaTokenizer

from atlas.suites import Suite


def _policy(model):
    """The openpi policy inside the FSDP wrapper."""
    while hasattr(model, "module"):
        model = model.module
    return model


def _find(sequence: list[int], pattern: list[int]):
    """Start of the first occurrence of ``pattern`` in ``sequence``, or None."""
    n = len(pattern)
    for start in range(len(sequence) - n + 1):
        if sequence[start : start + n] == pattern:
            return start
    return None


class HiddenStateDistillation:
    ALIGN = ("position", "subtask", "mean")

    def __init__(
        self,
        model,
        suite: Suite,
        layer: int,
        max_samples: int,
        align: str = "position",
        mask_padding: bool = False,
    ):
        if align not in self.ALIGN:
            raise ValueError(f"align must be one of {self.ALIGN}, got {align!r}")
        self.policy = _policy(model)
        self.suite = suite
        self.max_samples = max_samples
        self.align = align
        self.mask_padding = mask_padding
        if align == "subtask":
            encode = PaligemmaTokenizer()._tokenizer.encode
            self.clauses = [
                encode(" " + text.split(" ", 1)[1]) for text in suite.atomic_instructions
            ]
        self._hidden = None
        self._active = False
        decoder = self.policy.paligemma_with_expert.paligemma.language_model.layers
        decoder[layer].register_forward_hook(self._hook)

    def _hook(self, module, inputs, output):
        if self._active:
            self._hidden = output[0] if isinstance(output, tuple) else output

    def _layer_output(self, forward_inputs, grad: bool) -> torch.Tensor:
        policy = self.policy
        observation = _model.Observation.from_dict(
            policy.input_transform(forward_inputs, transpose=False)
        )
        images, img_masks, lang_tokens, lang_masks, _ = policy._preprocess_observation(
            observation, train=False
        )
        device = forward_inputs["chains"].device
        self._active = True
        try:
            with torch.set_grad_enabled(grad):
                policy._build_prefix_cache(
                    [x.to(device) for x in images],
                    [x.to(device) for x in img_masks],
                    lang_tokens.to(device),
                    lang_masks.to(device),
                )
        finally:
            self._active = False
        hidden, self._hidden = self._hidden, None
        return hidden[:, -lang_tokens.shape[1] :]

    def _teacher_tokens(self, forward_inputs, group_key):
        """Tokenizes the atomic instruction of each row with that row's state.

        pi0.5 writes the discretized state into the prompt, so the tokens differ
        from row to row even for the same instruction.
        """
        inputs = {k: v for k, v in forward_inputs.items() if "/" in k}
        inputs["prompt"] = [
            self.suite.atomic_instructions[Suite.skill(int(k) // 10, min(int(k) % 10, 1))]
            for k in group_key.tolist()
        ]
        tokens = self.policy.input_transform(inputs, transpose=False)
        return tokens["tokenized_prompt"], tokens["tokenized_prompt_mask"]

    def __call__(self, forward_inputs, group_key):
        """Returns (loss, cosine similarity), or None without composite rows."""
        rows = torch.nonzero(group_key // 10 >= 2).flatten()
        if rows.numel() == 0:
            return None
        rows = rows[torch.randperm(rows.numel(), device=rows.device)[: self.max_samples]]
        batch = forward_inputs["chains"].shape[0]
        student = {
            k: v[rows.to(v.device)]
            if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == batch
            else v
            for k, v in forward_inputs.items()
        }
        tokens, mask = self._teacher_tokens(student, group_key[rows])
        device = student["tokenized_prompt"].device
        teacher = dict(
            student, tokenized_prompt=tokens.to(device), tokenized_prompt_mask=mask.to(device)
        )
        target = self._layer_output(teacher, grad=False).float()
        hidden = self._layer_output(student, grad=True).float()
        if self.align == "position" and self.mask_padding:
            valid = student["tokenized_prompt_mask"].bool() & mask.to(device).bool()
            valid = valid.to(hidden.device)
            hidden, target = hidden[valid], target[valid]
        elif self.align == "mean":
            hidden = self._mean(hidden, student["tokenized_prompt_mask"])
            target = self._mean(target, mask)
        elif self.align == "subtask":
            pairs = self._subtask_tokens(
                student["tokenized_prompt"], tokens, group_key[rows], hidden, target
            )
            if pairs is None:
                return None
            hidden, target = pairs
        hidden, target = hidden.reshape(-1, hidden.shape[-1]), target.reshape(-1, target.shape[-1])
        loss = (hidden - target).pow(2).mean() / target.pow(2).mean().clamp_min(1e-8)
        cos = torch.nn.functional.cosine_similarity(hidden.detach(), target, dim=-1).mean()
        return loss, cos

    @staticmethod
    def _mean(hidden, mask):
        mask = mask.to(hidden.device, hidden.dtype).unsqueeze(-1)
        return (hidden * mask).sum(1) / mask.sum(1).clamp_min(1.0)

    def _subtask_tokens(self, student_tokens, teacher_tokens, group_key, hidden, target):
        """Hidden states [N, D] of the current clause in both prompts, row by row."""
        student_rows, teacher_rows = [], []
        for i, key in enumerate(group_key.tolist()):
            clause = self.clauses[Suite.skill(int(key) // 10, min(int(key) % 10, 1))]
            s = _find(student_tokens[i].tolist(), clause)
            t = _find(teacher_tokens[i].tolist(), clause)
            if s is None or t is None:
                continue
            student_rows.append(hidden[i, s : s + len(clause)])
            teacher_rows.append(target[i, t : t + len(clause)])
        if not student_rows:
            return None
        return torch.cat(student_rows), torch.cat(teacher_rows)
