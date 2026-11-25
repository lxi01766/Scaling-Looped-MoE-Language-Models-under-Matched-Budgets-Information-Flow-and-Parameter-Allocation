import json
import math
from pathlib import Path
import sys
import tempfile
import subprocess
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from evaluation.scoring import ScoringModel
from evaluation.artifacts import ResponseCache,write_committed,read_committed
from evaluation.inventory import inspect_checkpoint
from evaluation.protocol import load_protocol,select_data_lock,validate_result,TASK,DATASET


class Tokenizer:
    eos_token_id=0
    name_or_path='fixture-byte-tokenizer'
    def encode(self,text,add_special_tokens=False):return [ord(x) for x in text]
    def decode(self,ids,skip_special_tokens=False):return ''.join(chr(i) for i in ids)


class KnownModel:
    """A causal next-byte transition model with analytically known probabilities."""
    def __init__(self):self.calls=[]
    def __call__(self,ids,seed):
        self.calls.append((list(ids),seed))
        logits=torch.zeros(len(ids),128)
        for i,x in enumerate(ids):logits[i,(x+1)%128]=2.0
        return logits


def request(*args):return SimpleNamespace(args=args)


class EvaluationTests(unittest.TestCase):
    def test_likelihood_scores_continuation_only_and_handles_empty(self):
        f=KnownModel();lm=ScoringModel(Tokenizer(),f,max_length=16)
        values=lm.loglikelihood([request('ab','cd'),request('ab',''),request('','a')])
        expected=2*(2-math.log(math.exp(2)+127))
        self.assertAlmostEqual(values[0][0],expected,places=5)
        self.assertTrue(values[0][1]);self.assertEqual(values[1],(0.0,True))
        self.assertFalse(values[2][1])
        self.assertEqual(f.calls[0][0],[97,98,99])

    def test_word_continuations_have_consistent_cropped_context_and_noise(self):
        f=KnownModel();lm=ScoringModel(Tokenizer(),f,max_length=5)
        lm.loglikelihood([request('abcdefgh','i'),request('abcdefgh','ijk')])
        self.assertEqual(f.calls[0][0][:3],f.calls[1][0][:3])
        self.assertEqual(f.calls[0][1],f.calls[1][1])
        self.assertTrue(all(len(ids)<=5 for ids,seed in f.calls))

    def test_generation_and_rolling_text_evaluation_are_unavailable(self):
        lm=ScoringModel(Tokenizer(),KnownModel())
        with self.assertRaises(NotImplementedError):lm.generate_until([request('a',{})])
        with self.assertRaises(NotImplementedError):lm.loglikelihood_rolling([request('a')])

    def test_cache_restart_skips_model_calls_and_namespace_prevents_weight_mix(self):
        with tempfile.TemporaryDirectory() as d:
            f=KnownModel();cache=ResponseCache(d,{'checkpoint':'one'},segment_size=1)
            lm=ScoringModel(Tokenizer(),f,cache,max_length=16)
            a=lm.loglikelihood([request('a','b')])
            calls=len(f.calls)
            other=ScoringModel(Tokenizer(),f,ResponseCache(d,{'checkpoint':'one'}),max_length=16)
            self.assertEqual(other.loglikelihood([request('a','b')]),a)
            self.assertEqual(calls,len(f.calls))
            third=ScoringModel(Tokenizer(),f,ResponseCache(d,{'checkpoint':'two'}),max_length=16)
            third.loglikelihood([request('a','b')]);self.assertEqual(calls+1,len(f.calls))

    def test_corrupt_committed_segment_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'x.json';write_committed(p,{'score':0.5})
            p.write_text('{}')
            with self.assertRaises(ValueError):read_committed(p)

    def test_uncommitted_result_is_preserved_and_republished(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'result.json';p.write_text('{"incomplete":true}')
            write_committed(p,{'score':0.5})
            self.assertEqual(read_committed(p),{'score':0.5})
            self.assertEqual(len(list(Path(d).glob('result.json.uncommitted-*'))),1)

    def test_fuse_delayed_readback_retries_without_weakening_checksum(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'result.json';original=Path.read_bytes;reads=[]
            def lag(path):
                if path==p:
                    reads.append(1)
                    if len(reads)<3:return b''
                return original(path)
            with patch.object(Path,'read_bytes',lag),patch('data_tools.commits.time.sleep'):
                write_committed(p,{'score':0.5})
            self.assertGreaterEqual(len(reads),3)
            self.assertEqual(read_committed(p),{'score':0.5})

    def test_final_selector_never_uses_latest_intermediate(self):
        plan={'method':'loop_v3','schema_sha256':'fixture','global_batch_size':2048,
              'sequence_length':4096,'expert_parallel_size':8}
        with tempfile.TemporaryDirectory() as d:
            removed=Path(d)/'retention';removed.mkdir();(removed/'removed-0001000.json').write_text('{}')
            self.assertEqual(inspect_checkpoint(d,plan,23842)['status'],'missing_or_pending')
            self.assertEqual(inspect_checkpoint(d,plan,1000)['status'],'removed')

    def test_only_zero_shot_lambada_test_protocol_is_accepted(self):
        suite=load_protocol()
        self.assertEqual(suite['tasks'],[{'task':TASK,'fewshot':0,'primary_metric':'acc'}])
        self.assertEqual(suite['targets'],[10000,'final'])
        self.assertEqual(suite['split'],'test')
        for key,value in [('tasks',[{'task':'unsupported','fewshot':0,'primary_metric':'acc'}]),
                          ('tasks',[{'task':TASK,'fewshot':5,'primary_metric':'acc'}]),
                          ('split','validation')]:
            with self.subTest(key=key,value=value),tempfile.TemporaryDirectory() as d:
                path=Path(d)/'protocol.json';path.write_text(json.dumps({**suite,key:value}))
                with self.assertRaises(ValueError):load_protocol(path)

    def test_legacy_data_lock_reuses_only_lambada_snapshot(self):
        key=json.dumps([DATASET,'default'],separators=(',',':'))
        value={'repositories':{DATASET:'fixed','unused/repo':'other'},
               'snapshots':{key:{'path':'lambada'},'unused':{'path':'unused'}}}
        selected=select_data_lock(value)
        self.assertEqual(selected['repositories'],{DATASET:'fixed'})
        self.assertEqual(selected['snapshots'],{key:{'path':'lambada'}})
        with self.assertRaises(ValueError):select_data_lock({'repositories':{},'snapshots':{}})

    def test_incomplete_full_results_cannot_be_published_as_complete(self):
        result={'results':{TASK:{'sample_len':2,'perplexity,none':4.0,'acc,none':0.5}}}
        validate_result(result,smoke=True)
        with self.assertRaises(ValueError):validate_result(result,smoke=False)

    def test_lambada_report_ignores_legacy_tasks_and_keeps_smoke_separate(self):
        from tools.lambada_report import collect
        def result(smoke=False):
            return {'openloop':{'method':'baseline','step':10000,'smoke':smoke,
                    'task':{'task':TASK},'checkpoint_sha256':'one',
                    'consumed_training_tokens':83886080000,'dataset_splits':{TASK:'test'}},
                    'results':{TASK:{'sample_len':2 if smoke else 5153,
                        'perplexity,none':4.0,'acc,none':0.5}}}
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            write_committed(root/'full/results.json',result())
            write_committed(root/'smoke/results.json',result(True))
            write_committed(root/'duplicate/results.json',result())
            other=result();other['openloop']['task']={'task':'unused'};other['results']={'unused':{'acc,none':1}}
            write_committed(root/'legacy/results.json',other)
            rows=collect(root)
            self.assertEqual(len(rows),2)
            self.assertEqual({r['mode'] for r in rows},{'full','smoke'})
            self.assertTrue(all(r['perplexity']==4 and r['task']==TASK for r in rows))
            conflict=result();conflict['results'][TASK]['perplexity,none']=5.0
            write_committed(root/'conflict/results.json',conflict)
            with self.assertRaises(ValueError):collect(root)

    def test_launcher_has_no_arbitrary_task_switch_and_dry_run_is_readonly(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            base=[sys.executable,str(REPO/'tools/evaluate_lambada.py'),
                  '--recipe',str(REPO/'configs/recipes/loop_v3-train.json'),
                  '--experiment',str(root/'experiment'),'--step','10000',
                  '--output',str(root/'output'),'--sources-root',str(root/'sources'),
                  '--tokenizer',str(root/'tokenizer'),'--data-lock',str(root/'data.json'),
                  '--dry-run']
            r=subprocess.run(base,capture_output=True,text=True,check=True)
            command=json.loads(r.stdout)['command']
            self.assertNotIn('--eval-tasks',command)
            self.assertTrue(command[command.index('--eval-suite')+1].endswith('lambada.json'))
            self.assertFalse((root/'output').exists())
            self.assertNotEqual(subprocess.run(base+['--tasks','unsupported'],capture_output=True).returncode,0)


if __name__=='__main__':unittest.main()
