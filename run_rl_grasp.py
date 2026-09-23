import os
import json
import numpy as np
import hydra
from datetime import datetime
from omegaconf import DictConfig, OmegaConf

import gym
from isaacgym import gymapi
from isaacgym import gymutil
import isaacgymenvs
from isaacgymenvs.utils.utils import set_np_formatting, set_seed
from isaacgymenvs.utils.torch_jit_utils import *
import tasks


def build_runner(cfg, env):
    train_param = cfg.train.params
    is_testing = cfg.test
    ckpt_path = cfg.checkpoint

    if not is_testing:
        time_str = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        run_name = f"{cfg.task_name}_{time_str}"
        if cfg.get("run_name"):
            run_name = cfg.run_name
        log_dir = os.path.join(train_param.log_dir, run_name)
        os.makedirs(log_dir, exist_ok=True)
        with open(os.path.join(log_dir, "config.json"), "w") as f:
            json.dump(OmegaConf.to_container(cfg), f, indent=4)
    else:
        log_dir = None

    assert train_param.name == "ppo_onestep", f"only ppo_onestep supported, got {train_param.name}"

    act_dim = 6
    if env.randomize_grasp_pose:
        act_dim += env.num_active_hand_dofs
    if getattr(env, "use_sequential_grasp", False):
        act_dim = env.num_actions

    from algo import ppo_onestep
    runner = ppo_onestep.PPO(
        vec_env=env,
        actor_critic_class=ppo_onestep.ActorCritic,
        train_param=train_param,
        log_dir=log_dir,
        apply_reset=False,
        action_dim=act_dim,
    )

    if is_testing and ckpt_path != "":
        print(f"Loading model from {ckpt_path}")
        runner.test(ckpt_path)
    elif ckpt_path != "":
        print(f"\nWarning: load pre-trained policy. Loading model from {ckpt_path}\n")
        runner.load(ckpt_path)

    return runner


@hydra.main(version_base="1.3", config_path="./tasks", config_name="config")
def main(cfg: DictConfig) -> None:
    # Resolve data relative to the checkout, independent of the caller's cwd.
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    if cfg.test and not cfg.checkpoint:
        raise ValueError("test=True requires a checkpoint path")
    if cfg.checkpoint and not os.path.isfile(cfg.checkpoint):
        raise FileNotFoundError(cfg.checkpoint)
    set_np_formatting()

    global_rank = int(os.getenv("RANK", "0"))
    cfg.seed = set_seed(
        cfg.seed, torch_deterministic=cfg.torch_deterministic, rank=global_rank
    )

    def create_isaacgym_env(**kwargs):
        envs = isaacgymenvs.make(
            cfg.seed,
            cfg.task_name,
            cfg.task.env.numEnvs,
            cfg.sim_device,
            cfg.rl_device,
            cfg.graphics_device_id,
            cfg.headless,
            cfg.multi_gpu,
            cfg.capture_video,
            cfg.force_render,
            cfg,
            **kwargs,
        )
        return envs

    env = create_isaacgym_env()
    env.reset_idx(torch.arange(env.num_envs))

    runner = build_runner(cfg, env)
    try:
        runner.run()
    finally:
        writer = getattr(runner, "writer", None)
        if writer is not None:
            writer.close()


if __name__ == "__main__":
    main()
