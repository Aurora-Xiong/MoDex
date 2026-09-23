#!/usr/bin/env python3
"""Check the installed simulator, CUDA runtime, dependencies and assets."""
import importlib.metadata as metadata
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
def main():
    print('Python:',sys.version)
    if sys.version_info[:2] != (3,8):raise SystemExit('Isaac Gym Preview 4: use Python 3.8 for this release.')
    import isaacgym  # Must precede torch.
    import torch
    import isaacgymenvs
    sys.path.insert(0,str(ROOT))
    import tasks
    from algo.ppo_onestep.module import ActorCritic
    for name in ['torch','isaacgym','isaacgymenvs','numpy','gym','hydra-core','omegaconf']:
        print(name,metadata.version(name))
    if not torch.cuda.is_available():raise SystemExit('CUDA unavailable')
    print('GPU:',torch.cuda.get_device_name(0),'CUDA:',torch.version.cuda)
    x=torch.ones(16,device='cuda');print('CUDA tensor check:',x.sum().item())
    for name in ['grasp_ref_shadow.pkl','grasp_ref_wuji.pkl','grasp_ref_fr3_shadow.pkl','grasp_ref_inspire.pkl']:
        if not (ROOT/'tasks'/name).is_file():raise SystemExit('Missing reference '+name)
    for name in ['multigrasp_train','multigrasp_test']:
        if not (ROOT/'assets'/name/'objects.yaml').is_file():raise SystemExit('Missing assets '+name)
    print('Imports, CUDA and required asset roots passed. Run reproduce.py eval --smoke next.')
if __name__=='__main__':main()
