"""PPO training of ATLAS on one suite.

Usage: python -m atlas.train atlas.suite=suite1 atlas.phi_head=... atlas.run_dir=...
"""

import hydra
import torch.multiprocessing as mp
from rlinf.config import validate_cfg
from rlinf.runners.embodied_runner import EmbodiedRunner
from rlinf.scheduler import Cluster
from rlinf.utils.placement import HybridComponentPlacement

from atlas.rl.actor import AtlasActor
from atlas.rl.env import AtlasEnvWorker
from atlas.rl.rollout import AtlasRolloutWorker


@hydra.main(version_base="1.1", config_path="../configs", config_name="train")
def main(cfg) -> None:
    cfg = validate_cfg(cfg)
    cluster = Cluster(cluster_cfg=cfg.cluster)
    placement = HybridComponentPlacement(cfg, cluster)

    def launch(worker_class, role, name):
        return worker_class.create_group(cfg).launch(
            cluster, name=name, placement_strategy=placement.get_strategy(role)
        )

    runner = EmbodiedRunner(
        cfg=cfg,
        actor=launch(AtlasActor, "actor", cfg.actor.group_name),
        rollout=launch(AtlasRolloutWorker, "rollout", cfg.rollout.group_name),
        env=launch(AtlasEnvWorker, "env", cfg.env.group_name),
    )
    runner.init_workers()
    runner.run()


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
