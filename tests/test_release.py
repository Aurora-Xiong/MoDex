import importlib.util
import json
from pathlib import Path
import types
import unittest
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('reproduce', ROOT/'reproduce.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
class ReleaseTests(unittest.TestCase):
    def test_release_matrix_and_configs(self):
        entries=m.manifest()['experiments'];self.assertEqual(len(entries),10)
        released=json.loads((ROOT/'configs/checkpoints.json').read_text())['experiments']
        self.assertEqual(len(released),10)
        self.assertTrue(all(e['reward']=='binary' for e in released))
        self.assertEqual({e['id'] for e in released},{e['id'] for e in entries if e['checkpoint_released']})
        results=json.loads((ROOT/'configs/reference_results.json').read_text());self.assertEqual(len(results),40)
        for e in entries:
            cfg=json.loads((ROOT/e['config']).read_text())
            self.assertIsInstance(cfg['seed'],int);self.assertEqual(cfg['num_envs'],8000)
            self.assertEqual(cfg['train']['params']['max_iterations'],8000)
            self.assertNotIn('/mnt/',json.dumps(cfg))
            for setting in m.SETTINGS:
                r=next(r for r in results if r['experiment']==e['id'] and r['setting']==setting)
                self.assertEqual(len(r['round_rates']),10)
                self.assertAlmostEqual(sum(r['round_rates'])/10*100,r['mean_pct'])
                self.assertEqual(r['checkpoint_sha256'],e['sha256'])
    def test_eval_uses_strict_reward_and_separate_seed(self):
        e=next(e for e in m.manifest()['experiments'] if e['id']=='shadow_sep020_binary')
        a=types.SimpleNamespace(mode='eval',device=1,setting='ood_geom',checkpoint=None,smoke=False)
        cmd=m.command(a,e,Path('/tmp/out'))
        for arg in ['seed=314159','num_envs=1024','task.env.rewardType=binary_reward','task.env.asset.multiObjectList=multigrasp_test/objects.yaml','+train.params.eval_rounds=10']:
            self.assertIn(arg,cmd)
    def test_smoke_is_not_formal_training(self):
        e=m.manifest()['experiments'][0]
        a=types.SimpleNamespace(mode='train',device=0,setting='training',checkpoint=None,smoke=True)
        cmd=m.command(a,e,Path('/tmp/out'))
        self.assertIn('num_envs=64',cmd);self.assertIn('train.params.max_iterations=2',cmd)
if __name__=='__main__':unittest.main()
