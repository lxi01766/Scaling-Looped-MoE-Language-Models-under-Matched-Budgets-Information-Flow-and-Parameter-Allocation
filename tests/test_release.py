import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO/'tools'))
import launch
import model_budget
from bind_data import bind


class ReleaseTests(unittest.TestCase):
    def test_all_recipes_pin_the_runtime(self):
        files = sorted((REPO/'configs/recipes').glob('*.json'))
        self.assertEqual(len(files),8)
        for file in files:
            plan, runtime = launch.load_recipe(file)
            self.assertEqual(launch.runtime_digest(runtime),plan['implementation_sha256'])

    def test_four_budgets_and_shared_protocol(self):
        plans = [launch.load_recipe(REPO/'configs/recipes'/(name+'-train.json'))[0]
                 for name in launch.METHODS]
        self.assertEqual([model_budget.parameters(p) for p in plans],
                         [7406078208,7427329280,7429687040,7360665088])
        for p in plans:
            self.assertEqual(p['global_batch_size'],2048)
            self.assertEqual(p['micro_batch_size'],2)
            self.assertEqual(p['expert_parallel_size'],8)
            self.assertEqual(p['train_iters']*2048*4096,200001191936)
            self.assertEqual(p['warmup_iters'],239)
            self.assertEqual(p['lr_decay_style'],'constant')
            self.assertEqual(model_budget.summary(p)['bf16_kv_bytes_per_token'],61440)

    def test_dry_run_has_current_native_arguments_without_creating_output(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for method in launch.METHODS:
                result = subprocess.run([sys.executable,str(REPO/'tools/launch.py'),
                    '--method',method,'--master-addr','127.0.0.1',
                    '--manifest',str(root/'manifest.json'),'--tokenizer',str(root/'tok'),
                    '--sources-root',str(root/'sources'),'--output',str(root/'output'),
                    '--dry-run'],capture_output=True,text=True,check=True)
                command = json.loads(result.stdout)['commands'][0]
                for flag,value in [('--global-batch-size','2048'),('--micro-batch-size','2'),
                    ('--expert-model-parallel-size','8'),('--train-iters','23842'),
                    ('--lr-warmup-iters','239'),('--eval-iters','10')]:
                    self.assertEqual(command[command.index(flag)+1],value)
                self.assertFalse((root/'output').exists())

    def test_binding_checks_completion_and_never_replaces_another_recipe(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = root/'manifest.json'
            data_plan = json.loads((REPO/'configs/data/dolma3_mix_201b.json').read_text())
            counts = {'train':201000000000,'val':100000000,'test':100000000}
            manifest.write_text(json.dumps({'complete':True,'plan':data_plan,'counts':counts,
                'splits':{key:[{'prefix':'worker_000/'+key,'tokens':value}]
                          for key,value in counts.items()}}))
            digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
            marker = root/'manifest.json.COMMITTED'
            marker.write_text(digest)
            result = bind(manifest,root/'bound')
            self.assertEqual(len(result['recipes']),8)
            for file in (root/'bound').glob('*.json'):
                p,_ = launch.load_recipe(file)
                self.assertEqual(p['data_manifest_sha256'],digest)
            marker.write_text('wrong')
            with self.assertRaises(ValueError):
                bind(manifest,root/'bad')
            marker.write_text(digest)
            (root/'bound/baseline-train.json').write_text('{}')
            with self.assertRaises(FileExistsError):
                bind(manifest,root/'bound')

    def test_archived_raw_index_is_exact(self):
        lock = json.loads((REPO/'configs/data/source_index.lock.json').read_text())
        raw = gzip.decompress((REPO/'configs/data/source_index.json.gz').read_bytes())
        self.assertEqual(hashlib.sha256(raw).hexdigest(),lock['raw_sha256'])
        plan = json.loads((REPO/'configs/data/dolma3_mix_201b.json').read_text())
        self.assertEqual(plan['index_sha256'],lock['raw_sha256'])


if __name__ == '__main__':
    unittest.main()
