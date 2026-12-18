"""Rolls out a policy on the atomic tasks of a suite and records, for every chunk,
the pooled prefix features and the group key. Input of ``atlas.phi.fit``.

Usage: python -m atlas.collect atlas.suite=suite1 atlas.collect_dir=... actor.model.model_path=...
"""

import json
from pathlib import Path

import hydra
import torch.multiprocessing as mp
from omegaconf import OmegaConf
from rlinf.config import validate_cfg
from rlinf.runners.embodied_eval_runner import EmbodiedEvalRunner
from rlinf.scheduler import Cluster
from rlinf.utils.placement import HybridComponentPlacement
from rlinf.workers.env.env_worker import EnvWorker

from atlas.rl.rollout import AtlasRolloutWorker


@hydra.main(version_base="1.1", config_path="../configs", config_name="collect")
def main(cfg) -> None:
    out = Path(cfg.atlas.collect_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta = {
        "suite": cfg.atlas.suite,
        "layers": list(cfg.atlas.phi_layers),
        "model": cfg.rollout.model.model_path,
        "seed": cfg.env.eval.seed,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    cfg = validate_cfg(cfg)
    cluster = Cluster(cluster_cfg=cfg.cluster)
    placement = HybridComponentPlacement(cfg, cluster)

    def launch(worker_class, role, name):
        return worker_class.create_group(cfg).launch(
            cluster, name=name, placement_strategy=placement.get_strategy(role)
        )

    runner = EmbodiedEvalRunner(
        cfg=cfg,
        rollout=launch(AtlasRolloutWorker, "rollout", cfg.rollout.group_name),
        env=launch(EnvWorker, "env", cfg.env.group_name),
    )
    runner.init_workers()
    runner.run()
    OmegaConf.save(cfg, out / "config.yaml")


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
