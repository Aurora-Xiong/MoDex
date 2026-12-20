# MoDex

[![arXiv](https://img.shields.io/badge/arXiv-2610.23888-b31b1b.svg)](https://arxiv.org/abs/2610.23888)
[![HF Paper](https://img.shields.io/badge/🤗-Paper-yellow)](https://huggingface.co/papers/2610.23888)
[![HF Pretrained Policies](https://img.shields.io/badge/🤗-Pretrained%20Policies-yellow)](https://huggingface.co/jingxiong/MoDex)

Code and pretrained state-based policies for **MoDex** (CoRL 2026).

The release provides 10 binary-reward policies covering Shadow, WUJI, Shadow+FR3 and Inspire+FR3.

## Overview

<p align="center">
  <img src="assets/images/introduction.png" width="100%" alt="MoDex overview: proximal and separated layouts, grasping strategies, simulation results, and real-world experiments.">
</p>

**MoDex** is a data-efficient framework for multi-object dexterous grasping.
It learns residual corrections to a reference trajectory, using single-shot
grasping for proximal objects and sequential interactions for separated objects.

## Installation

The installation instructions below have been validated on Ubuntu 22.04.5 LTS with
NVIDIA H20D GPUs (`sm_90`), Python 3.8.20, PyTorch 2.4.1+cu121,
torchvision 0.19.1+cu121, and Isaac Gym Preview 4.

### Requirements

- Linux x86-64 and an NVIDIA GPU with a CUDA-compatible driver.
- Conda and Python 3.8.
- [Isaac Gym Preview 4](https://developer.nvidia.com/isaac-gym/download).

Run the following commands from the MoDex repository root.

### Install

Install the compiler and system libraries (Ubuntu 22.04):

```bash
sudo apt-get update
sudo apt-get install -y --no-install-recommends build-essential libgl1 libglib2.0-0
```

Create the environment and install Python dependencies:

```bash
conda create -n modex --override-channels -c conda-forge python=3.8 -y
conda activate modex
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

Download and extract Isaac Gym Preview 4 outside the repository, then install
its Python package. Replace `/path/to/isaacgym` with the extracted directory:

```bash
python -m pip install --no-deps --no-build-isolation -e /path/to/isaacgym/python
```

Install the pinned IsaacGymEnvs revision and apply the supplied compatibility patch:

```bash
git clone https://github.com/isaac-sim/IsaacGymEnvs.git ../IsaacGymEnvs
git -C ../IsaacGymEnvs checkout aeed298638a1f7b5421b38f5f3cc2d1079b6d9c3
python tools/prepare_isaacgymenvs.py ../IsaacGymEnvs
python -m pip install --no-deps --no-build-isolation -e ../IsaacGymEnvs
```

### Verify

The 10 pretrained checkpoints are included in
`checkpoints/<experiment_id>/model_8000.pt`. Check the environment, list available
experiments, verify the weights, and run a short evaluation:

```bash
export CUDA_VISIBLE_DEVICES=0
python tools/check_environment.py
python reproduce.py list
python reproduce.py verify
python reproduce.py eval --experiment shadow_prox_binary --smoke
```

The smoke evaluation uses 64 environments for one round. Full evaluation and
training commands are provided below.

### Compatibility notes

Isaac Gym requires its native system libraries; consult the setup
instructions bundled with the simulator. Video recording requires a display
or Xvfb and compatible graphics drivers. Training and evaluation
support headless execution.

## Evaluate

```bash
python reproduce.py eval --experiment shadow_prox_binary --setting training
python reproduce.py eval --experiment shadow_prox_binary --setting ood_geom
python reproduce.py eval --experiment shadow_sep020_binary --setting training
```

Available settings: `training`, `ood_combo`, `ood_placement`, `ood_geom`.
Every full evaluation uses ten rounds of 1,024 environments with fixed evaluation settings.
Evaluation uses a strict binary success metric. Results contain the ten rates, mean percentage,
and sample standard deviation across evaluation rounds in percentage points.

## Train

```bash
python reproduce.py train --experiment shadow_prox_binary
python reproduce.py train --experiment shadow_sep020_binary
```

Each command runs 8,000 iterations with 8,000 environments on one GPU. Run different
commands on separate GPUs for multiple experiments. The checked-in full configs
are in `configs/experiments/`; they preserve the original experiment settings.
Logs, effective config,
checkpoints and evaluation JSON are saved beneath `logs/` using unique run names.
`--output` can specify a fresh output directory; existing output directories are
refused.

## Repository structure

- `reproduce.py`: portable train/eval/verification CLI.
- `run_rl_grasp.py`, `tasks/`, `algo/`: simulator and PPO implementation.
- `configs/`: frozen experimental settings, weight manifest and reference results.
- `assets/`: robot models, train/test objects and stable rotations.
- `checkpoints/`: pretrained binary-reward policies.
- `tools/`: environment checks and dependency preparation.
- `licenses/`: third-party license texts.
- `tests/`: lightweight release/configuration checks (`python -m unittest discover -s tests`).

## License

The code is released under the [Apache License 2.0](LICENSE).
Pretrained checkpoints are also released under [Apache License 2.0](checkpoints/LICENSE);
see [`checkpoints/NOTICE`](checkpoints/NOTICE) for details.
Third-party code and assets retain their respective licenses.

## Citation

If you find MoDex useful in your research, please consider citing our paper:

```bibtex
@article{xiong2026modex,
  title   = {MoDex: Towards Universal Multi-Object Dexterous Grasping},
  author  = {Xiong, Jing and Xie, Jiale and Yuan, Haoqi and Xu, Chaoyi and Lu, Zongqing},
  journal = {arXiv preprint arXiv:2610.23888},
  year    = {2026},
  url     = {https://arxiv.org/abs/2610.23888}
}
```
