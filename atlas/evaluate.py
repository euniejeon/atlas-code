"""Runs RoboLab's pi0 evaluation client with the evaluation layouts.

Every argument after the options below goes to RoboLab's
``policies/pi0_family/run.py``. The policy is served separately by ``atlas.serve``.

Usage: python -m atlas.evaluate --robolab ROBOLAB --layout-seed 101 -- --task T --num-envs 24 ...
"""

import argparse
import os
import runpy
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--robolab", required=True, type=Path)
    parser.add_argument("--layout-seed", type=int, default=101)
    parser.add_argument("--cam-h", type=int, default=360)
    parser.add_argument("--cam-w", type=int, default=640)
    parser.add_argument("--render-interval", type=int, default=60)
    args, robolab_args = parser.parse_known_args()
    if robolab_args[:1] == ["--"]:
        robolab_args = robolab_args[1:]

    os.environ["ROBOLAB_CAM_H"] = str(args.cam_h)
    os.environ["ROBOLAB_CAM_W"] = str(args.cam_w)
    os.environ["ROBOLAB_RENDER_INTERVAL"] = str(args.render_interval)

    from robolab.eval import runner

    from atlas.envs.layout import LayoutCfg, with_layout

    run_evaluation = runner.run_evaluation

    def run_with_layout(*a, **kw):
        from robolab.core.environments import runtime

        runtime.create_env = with_layout(runtime.create_env, LayoutCfg(seed=args.layout_seed))
        return run_evaluation(*a, **kw)

    runner.run_evaluation = run_with_layout
    script = args.robolab / "policies" / "pi0_family" / "run.py"
    sys.path.insert(0, str(args.robolab))
    sys.argv = [str(script), *robolab_args]
    os.chdir(args.robolab)
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
