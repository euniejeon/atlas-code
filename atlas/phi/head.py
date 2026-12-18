"""Progress potentials: linear heads on pooled image-token features of the policy.

``Phi_k(o) = clip((f(o) - mean_k) @ w_k + bias_k, 0, 1)`` for every skill k, where
``f(o)`` concatenates, over the chosen decoder layers, the mean of the valid
image tokens of the prefix after that layer.
"""

import json
from pathlib import Path

import numpy as np
import torch


def _decoder_layers(model):
    return model.paligemma_with_expert.paligemma.language_model.layers


class PrefixFeatures:
    """Captures ``f(o)`` whenever the policy builds its prefix cache.

    Wraps ``model._build_prefix_cache``, which runs the prefix through the
    language model alone, so forward hooks on its decoder layers fire. After
    each call ``self.value`` holds the features [B, len(layers) * width].
    """

    def __init__(self, model, layers):
        self.layers = list(layers)
        self.value = None
        self._hidden = {}
        self._active = False
        decoder = _decoder_layers(model)
        for i in self.layers:
            decoder[i].register_forward_hook(self._hook(i))
        build_prefix_cache = model._build_prefix_cache

        def wrapped(images, img_masks, lang_tokens, lang_masks):
            self._hidden.clear()
            self._active = True
            try:
                out = build_prefix_cache(images, img_masks, lang_tokens, lang_masks)
            finally:
                self._active = False
            prefix_output, prefix_pad_masks, _ = out
            num_image_tokens = prefix_output.shape[1] - lang_tokens.shape[1]
            self.value = self._pool(prefix_pad_masks, num_image_tokens)
            self._hidden.clear()
            return out

        model._build_prefix_cache = wrapped

    def _hook(self, index):
        def hook(module, inputs, output):
            if self._active:
                self._hidden[index] = (output[0] if isinstance(output, tuple) else output).detach()

        return hook

    def _pool(self, pad_masks, num_image_tokens):
        mask = pad_masks.clone()
        mask[:, num_image_tokens:] = False
        weight = mask.unsqueeze(-1).float()
        denom = weight.sum(1).clamp_min(1e-6)
        return torch.cat(
            [(self._hidden[i].float() * weight).sum(1) / denom for i in self.layers], dim=-1
        )


class PhiHead:
    """Ridge heads, one per skill, as written by ``atlas.phi.fit``."""

    def __init__(self, path, device=None):
        data = np.load(path)
        self.layers = [int(x) for x in data["layers"]]
        self.skills = [str(x) for x in data["skills"]]
        as_tensor = lambda x: torch.as_tensor(x, dtype=torch.float32, device=device)  # noqa: E731
        self.w = torch.stack([as_tensor(data[f"w_{k}"]) for k in range(len(self.skills))], dim=1)
        self.mean = torch.stack([as_tensor(data[f"Xm_{k}"]) for k in range(len(self.skills))])
        self.bias = as_tensor(np.array([data[f"ym_{k}"] for k in range(len(self.skills))]))

    def __call__(self, features: torch.Tensor) -> torch.Tensor:
        """[B, dim] -> [B, num_skills], each in [0, 1]."""
        f = features.float().unsqueeze(1) - self.mean.unsqueeze(0)
        out = torch.einsum("bkd,dk->bk", f, self.w) + self.bias
        return out.clamp(0.0, 1.0)


def save_head(path, layers, skills, heads, metadata) -> None:
    """``heads[k] = (w, mean, bias)``; writes ``path`` (.npz) and a .json sidecar."""
    arrays = {"layers": np.array(layers), "skills": np.array(skills)}
    for k, (w, mean, bias) in enumerate(heads):
        arrays[f"w_{k}"] = w.astype(np.float32)
        arrays[f"Xm_{k}"] = mean.astype(np.float32)
        arrays[f"ym_{k}"] = np.float32(bias)
    np.savez(path, **arrays)
    meta = {"layers": list(layers), "skills": list(skills), **metadata}
    Path(path).with_suffix(".json").write_text(json.dumps(meta, indent=2))
