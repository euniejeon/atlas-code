# Atomic-to-Composite Distillation via Task-wise Progress Potentials and Hidden-State Alignment in Vision-Language-Action Models (ICLR 2027)

[Suh Yoon Jeon](https://euniejeon.github.io/)\*<sup>1</sup>,
[Ji Ha Jang](https://jeeit17.github.io/)\*<sup>1</sup>,
Hyunjin Cho<sup>1</sup>,
Chaeeun Lee<sup>1</sup>,
YongHyeok Seo<sup>2,3</sup>,
Yuhyeon Hwang<sup>3</sup>,
Dongin Shin<sup>3</sup>,
[Se Young Chun](https://icl.snu.ac.kr/pi)<sup>1</sup>  
<sup>1</sup>Seoul National University, <sup>2</sup>Korea University,
<sup>3</sup>Korea Electronics Technology Institute (KETI)  
\*denotes equal contribution

### [Project Page](https://euniejeon.github.io/atlas) <sub>(coming soon)</sub> | [Paper](https://arxiv.org/abs/XXXX.XXXXX) <sub>(coming soon)</sub>

<p align="center">
  <img src="assets/overview.png" width="100%"/>
</p>

**Motivation.** VLA models achieve strong performance on individual manipulation skills, yet
**their success drops substantially when these skills must be executed sequentially as
composite tasks.**

**ATLAS** addresses this with the policy's own atomic-task competence, through end-to-end RL
and without inference-time planners or prompt switching. It fine-tunes the policy with PPO
on two atomic tasks A, B and the composites A→B and B→A, with two additions:

- **Task-wise progress potentials.** Linear heads on the policy's own features estimate the
  progress of each skill, and their task-wise potential shapes the reward.
- **Phase-conditioned hidden-state alignment.** On composite tasks, the policy's hidden
  states are aligned with those it produces for the atomic instruction of the current phase.

## Installation

Requirements: Linux, NVIDIA GPUs supported by IsaacSim 5.1 (4 GPUs with 80 GB or more for
training), [uv](https://docs.astral.sh/uv/), `git-lfs` and `ffmpeg`.

```bash
bash install.sh
```

The code builds on π0.5-DROID, [RLinf](https://github.com/RLinf/RLinf) and
[RoboLab](https://github.com/NVlabs/RoboLab). `install.sh` clones RoboLab, RLinf and openpi
at the tested commits into `third_party/`, applies `third_party/robolab.patch` (example
tasks, 15 Hz control) and `third_party/rlinf.patch` (RoboLab environment, auxiliary-loss
hooks) and installs everything into RoboLab's environment.

## Usage

All outputs go to `outputs/` (set `ATLAS_OUTPUTS` to change it).

```bash
scripts/prepare.sh            # download π0.5-DROID (joint position), convert to PyTorch
scripts/phi.sh SUITE          # collect atomic rollouts (1 GPU) and fit the progress heads
scripts/train.sh SUITE        # 10 epochs of ATLAS (4 GPUs)
scripts/evaluate.sh SUITE     # 24 episodes per task, order and strict success
```

A suite is two atomic tasks A, B and the composites A→B and B→A. `atlas/suites.py` defines
the four suites of the paper as examples: `suite1` (banana, Rubik's cube), `suite2` (green
block, red block), `suite3` (mug, banana) and `suite4` (red block, yellow block). A new suite
needs its four RoboLab tasks (see the example task files in the patch) and an entry in
`SUITES`.

**Training.** `configs/base.yaml` holds the settings of the paper; any value can be
overridden on the command line, e.g. `scripts/train.sh suite1 atlas.distill.weight=0`.

**Evaluation.** `scripts/evaluate.sh SUITE [CHECKPOINT]` exports an RLinf checkpoint, serves
it and runs every task on the held-out evaluation layouts. The protocol follows the paper.

**Released model.** The ATLAS policy trained on Suite 1 is available at
[Hugging Face](https://huggingface.co/jeeit17/atlas):

```bash
hf download jeeit17/atlas --local-dir outputs/models/atlas_suite1
scripts/evaluate.sh suite1 outputs/models/atlas_suite1
```

## Code

```
atlas/
  suites.py           suite definition and the example suites
  envs/robolab.py     RoboLab tasks as an RLinf environment, with the (task, phase) key
  envs/layout.py      object layout randomization
  phi/head.py         pooled prefix features and the progress heads
  phi/shaping.py      task potential and reward shaping
  phi/fit.py          labels and ridge fit
  rl/actor.py         PPO actor: shaping, per-task baselines, group weights, alignment
  rl/distill.py       hidden-state alignment loss
  rl/rollout.py       rollout worker that attaches the key and Φ to each chunk
  train.py, collect.py, export.py, serve.py, evaluate.py, score.py
```

## Results

Success rates (%) on the RoboLab suites, 24 episodes per task. *Order*: the target objects
are placed in the instructed order; *Strict*: additionally, no other object is placed in the
bin. Atomic tasks report Order only.

<p align="center">
  <img src="assets/results.png" width="100%"/>
</p>
