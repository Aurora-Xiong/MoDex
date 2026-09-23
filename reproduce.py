#!/usr/bin/env python3
"""Portable training/evaluation entry point for the released suite."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
SETTINGS = {'training': ('training', 'training', 'multigrasp_train'),
            'ood_combo': ('testing', 'training', 'multigrasp_train'),
            'ood_placement': ('training', 'testing', 'multigrasp_train'),
            'ood_geom': ('default', 'default', 'multigrasp_test')}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def manifest():
    return json.loads((ROOT / 'configs/experiments.json').read_text())


def command(a, entry, output):
    args = [sys.executable, '-u', str(ROOT / 'run_rl_grasp.py'),
            '--config-path', str(ROOT / 'configs/experiments'),
            '--config-name', entry['id'],
            'sim_device=cuda:{}'.format(a.device), 'rl_device=cuda:{}'.format(a.device),
            'graphics_device_id={}'.format(a.device), 'headless=True']
    if a.mode == 'train':
        args += ['num_envs={}'.format(64 if a.smoke else 8000),
                 'train.params.max_iterations={}'.format(2 if a.smoke else 8000),
                 'train.params.log_dir={}'.format(output.parent), 'run_name={}'.format(output.name)]
    else:
        combo, rot, objects = SETTINGS[a.setting]
        checkpoint = Path(a.checkpoint).resolve() if a.checkpoint else ROOT / entry['checkpoint']
        args += ['test=True', 'checkpoint={}'.format(checkpoint), 'seed=314159',
                 'num_envs={}'.format(64 if a.smoke else 1024),
                 '+train.params.eval_rounds={}'.format(1 if a.smoke else 10),
                 'task.env.objectCombinations={}'.format(combo),
                 'task.env.stableRotations={}'.format(rot),
                 'task.env.asset.multiObjectList={}/objects.yaml'.format(objects),
                 'task.env.rewardType=binary_reward']
    return args


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['list', 'train', 'eval', 'verify'])
    p.add_argument('--experiment')
    p.add_argument('--setting', choices=list(SETTINGS), default='training')
    p.add_argument('--device', type=int, default=0)
    p.add_argument('--checkpoint', help='Evaluate your own checkpoint; its hash is recorded separately.')
    p.add_argument('--output', type=Path, help='New output directory; existing directories are refused.')
    p.add_argument('--smoke', action='store_true', help='64 environments; 2 training iterations or 1 eval round.')
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    entries = {e['id']: e for e in manifest()['experiments']}
    if a.mode == 'list':
        for e in entries.values():print('{}  {}  {}  {}'.format(e['id'], e['embodiment'], e['layout'], e['reward']))
        return
    if a.mode == 'verify':
        failed = []
        for e in entries.values():
            if not e['checkpoint_released']: continue
            f = ROOT / e['checkpoint']
            ok = f.is_file() and sha256(f) == e['sha256']
            print('{} {}'.format('OK' if ok else 'MISSING/INVALID', e['id']))
            if not ok: failed.append(e['id'])
        if failed: raise SystemExit(1)
        return
    if a.experiment not in entries:p.error('--experiment must be one of the IDs from `python reproduce.py list`')
    if a.checkpoint and a.mode != 'eval':p.error('--checkpoint is only valid for evaluation')
    e = entries[a.experiment]
    suffix = datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    output = (a.output or ROOT / 'logs' / a.mode / (e['id'] + '__' + a.setting + '__' + suffix)).resolve()
    cmd = command(a, e, output)
    print(shlex.join(cmd), flush=True)
    if a.dry_run:return
    checkpoint_hash = None
    if a.mode == 'eval':
        checkpoint = Path(a.checkpoint).resolve() if a.checkpoint else ROOT / e['checkpoint']
        if not checkpoint.is_file():p.error('Checkpoint missing: {}. Restore the bundled file or supply --checkpoint.'.format(checkpoint))
        checkpoint_hash = sha256(checkpoint)
        if not a.checkpoint and checkpoint_hash != e['sha256']:p.error('Released checkpoint SHA256 mismatch')
    output.mkdir(parents=True, exist_ok=False)
    (output / 'command.json').write_text(json.dumps(cmd, indent=2))
    rates = []
    with (output / 'output.log').open('w') as log:
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        try:
            for line in proc.stdout:
                print(line, end='', flush=True);log.write(line);log.flush()
                match = re.search(r'Round (\d+), success rate: ([0-9.eE+-]+)', line)
                if match:rates.append((int(match[1]), float(match[2])))
            code = proc.wait()
        except KeyboardInterrupt:
            proc.terminate();proc.wait();raise
    result = {'experiment': e['id'], 'mode': a.mode, 'smoke': a.smoke, 'exit_code': code,
              'checkpoint_sha256': checkpoint_hash, 'setting': a.setting,
              'eval_seed': 314159 if a.mode == 'eval' else None,
              'train_seed': None if a.checkpoint else json.loads((ROOT / e['config']).read_text())['seed'],
              'config_sha256': sha256(ROOT / e['config']), 'round_rates': [r[1] for r in rates]}
    if a.mode == 'eval':
        expected = 1 if a.smoke else 10
        if [r[0] for r in rates] != list(range(expected)) or any(not 0 <= r[1] <= 1 for r in rates):
            code = code or 2
        result['envs'] = 64 if a.smoke else 1024
        if rates:
            values = [r[1] * 100 for r in rates]
            result['mean_pct'] = statistics.mean(values)
            result['round_sample_std_pp'] = statistics.stdev(values) if len(values)>1 else None
    result['exit_code'] = code
    result['status'] = 'complete' if code == 0 else 'failed'
    (output / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
    print('Result: {}'.format(output / 'result.json'))
    raise SystemExit(code)


if __name__ == '__main__':main()
