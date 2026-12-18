"""Success rates of an evaluation, in order and strict.

``order``: RoboLab's success, the objects reached the bin in the instructed order.
``strict``: additionally, no other object rested in the bin for ``k`` consecutive
steps before it was allowed (any time for distractors, before the first subtask
for the second object of a composite). Uses the recorded bounding boxes, so the
evaluation must run with HDF5 export on (the default).

Usage: python -m atlas.score --suite suite1 EVAL_DIR
  EVAL_DIR holds one RoboLab output folder per task, named after the task.
"""

import argparse
import json
import re
from pathlib import Path

import h5py
import numpy as np

from atlas.suites import SUITES, Suite

FIRST_SUBTASK = re.compile(r"Completed subtask '.*?' 1/2")
IGNORED = {"table", "grey_bin"}


def first_subtask_step(log: Path):
    if not log.exists():
        return None
    for event in json.loads(log.read_text()).get("events") or []:
        if FIRST_SUBTASK.search(event.get("info") or ""):
            return int(event["step"])
    return None


def first_run(mask: np.ndarray, k: int):
    """First step that starts k consecutive True values, else None."""
    hits = np.nonzero(np.convolve(mask.astype(int), np.ones(k, int), mode="valid") == k)[0]
    return int(hits[0]) if len(hits) else None


def wrong_placements(demo, targets, first_done, k):
    box = demo["bbox/bbox_mm/grey_bin"][:].astype(np.float32) / 1000.0
    lo, hi = box.min(1), box.max(1)
    steps = lo.shape[0]
    wrong = []
    for name in demo["bbox/centroid"]:
        if name in IGNORED or name == targets[0]:
            continue
        c = demo[f"bbox/centroid/{name}"][:].astype(np.float32)
        inside = (
            (c[:, 0] >= lo[:, 0]) & (c[:, 0] <= hi[:, 0])
            & (c[:, 1] >= lo[:, 1]) & (c[:, 1] <= hi[:, 1])
            & (c[:, 2] >= lo[:, 2]) & (c[:, 2] <= hi[:, 2] + 0.02)
        )  # fmt: skip
        if inside[0]:
            continue
        if len(targets) == 2 and name == targets[1]:
            inside[first_done if first_done is not None else steps :] = False
        if first_run(inside, k) is not None:
            wrong.append(name)
    return wrong


def score_task(folder: Path, task: str, targets, k: int):
    lines = (folder / "episode_results.jsonl").read_text().splitlines()
    episodes = [json.loads(x) for x in lines if x.strip()]
    episodes = [e for e in episodes if e.get("task_name") == task]
    order = strict = 0
    for e in episodes:
        success = bool(e.get("success"))
        order += success
        if not success:
            continue
        run, env = int(e.get("run", 0)), int(e["env_id"])
        with h5py.File(folder / task / f"run_{run}.hdf5", "r") as f:
            demo = f[f"data/demo_{env}"]
            first_done = first_subtask_step(folder / task / f"log_{run}_env{env}.json")
            strict += not wrong_placements(demo, targets, first_done, k)
    return len(episodes), order, strict


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("eval_dir", type=Path)
    parser.add_argument("--suite", required=True, choices=sorted(SUITES))
    parser.add_argument("--k", type=int, default=10)
    args = parser.parse_args()

    suite = SUITES[args.suite]
    rows = []
    for i, task in enumerate(suite.tasks):
        targets = [suite.skills[Suite.skill(i, p)] for p in range(Suite.num_phases(i))]
        n, order, strict = score_task(args.eval_dir / task, task, targets, args.k)
        rows.append((task, n, order, strict))
        print(f"{task:32s} {n:3d} episodes  order {order / n:6.1%}  strict {strict / n:6.1%}")
    print(
        f"{'mean':32s} {'':12s}  order {np.mean([o / n for _, n, o, _ in rows]):6.1%}"
        f"  strict {np.mean([s / n for _, n, _, s in rows]):6.1%}"
    )


if __name__ == "__main__":
    main()
