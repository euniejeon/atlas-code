"""Fits the progress potentials on rollouts collected by ``atlas.collect``.

Each chunk t whose active skill k is not finished gets the target of Eq. (1):
``gamma_phi ** (T - t)`` if the skill is completed during chunk T within the
task budget, else 0. One ridge regression per skill is fit on all such chunks
of the atomic tasks.

Usage: python -m atlas.phi.fit --suite suite1 --out phi/suite1.npz ROLLOUT_DIR [ROLLOUT_DIR ...]
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from atlas.phi.head import save_head
from atlas.suites import CHUNKS_PER_PHASE, SUITES, Suite


def load_rollouts(directory: Path):
    """Yields (task_index, features [C, B, D], group_key [C, B]) per environment instance."""
    calls = defaultdict(dict)
    for path in directory.glob("rank*_task*_call*.npz"):
        rank, task, call = (int(part[4:]) for part in path.stem.split("_"))
        calls[rank, task][call] = path
    for (_, task), files in sorted(calls.items()):
        series = [np.load(files[c]) for c in sorted(files)]
        yield (
            task,
            np.stack([s["features"] for s in series]),
            np.stack([s["group_key"] for s in series]),
        )


def targets(task: int, group_key: np.ndarray, gamma: float):
    """Returns (chunk, env, skill, target) of every labeled chunk."""
    phases = group_key % 10
    num_phases = Suite.num_phases(task)
    budget = CHUNKS_PER_PHASE * num_phases
    rows = []
    for env in range(phases.shape[1]):
        p = phases[:, env]
        for t in range(min(budget, len(p) - 1)):
            if p[t] >= num_phases:
                continue
            later = np.nonzero(p[t + 1 :] > p[t])[0]
            done_at = t + later[0] if len(later) else None
            y = gamma ** (done_at - t) if done_at is not None and done_at < budget else 0.0
            rows.append((t, env, Suite.skill(task, int(p[t])), y))
    return rows


def ridge(x: np.ndarray, y: np.ndarray, alpha: float):
    """Closed-form ridge regression with centered inputs; returns (w, x_mean, y_mean)."""
    x_mean, y_mean = x.mean(0), y.mean()
    xc, yc = x - x_mean, y - y_mean
    n, d = xc.shape
    if n >= d:
        w = np.linalg.solve(xc.T @ xc + alpha * np.eye(d), xc.T @ yc)
    else:
        w = xc.T @ np.linalg.solve(xc @ xc.T + alpha * np.eye(n), yc)
    return w, x_mean, y_mean


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dirs", nargs="+", type=Path)
    parser.add_argument("--suite", required=True, choices=sorted(SUITES))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--alpha", type=float, default=30.0)
    parser.add_argument("--gamma", type=float, default=0.94)
    args = parser.parse_args()

    suite = SUITES[args.suite]
    features, labels = [[], []], [[], []]
    layers = None
    for directory in args.dirs:
        meta = json.loads((directory / "meta.json").read_text())
        if meta["suite"] != suite.name or (layers and meta["layers"] != layers):
            raise ValueError(f"{directory} was collected for {meta}")
        layers = meta["layers"]
        for task, feats, keys in load_rollouts(directory):
            if Suite.num_phases(task) > 1:
                continue
            for t, env, skill, y in targets(task, keys, args.gamma):
                features[skill].append(feats[t, env].astype(np.float64))
                labels[skill].append(y)

    heads = []
    for k, name in enumerate(suite.skills):
        x, y = np.stack(features[k]), np.asarray(labels[k])
        w, x_mean, y_mean = ridge(x, y, args.alpha)
        pred = np.clip((x - x_mean) @ w + y_mean, 0, 1)
        corr = np.corrcoef(pred, y)[0, 1] if y.std() > 0 and pred.std() > 0 else float("nan")
        print(f"{name}: {len(y)} chunks, {int((y > 0).sum())} positive, train corr {corr:.3f}")
        heads.append((w, x_mean, y_mean))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_head(
        args.out,
        layers,
        suite.skills,
        heads,
        {"alpha": args.alpha, "gamma_phi": args.gamma, "rollouts": [str(d) for d in args.dirs]},
    )
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
