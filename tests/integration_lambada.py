"""Official LAMBADA task + Parquet fixture + analytic last-word model, no network."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_evaluation import KnownModel,Tokenizer
from evaluation.model import OpenLoopLM


class HarnessTests(unittest.TestCase):
    def test_prepare_materializes_only_lambada_from_legacy_seed_lock(self):
        import datasets
        from datasets import Dataset,DatasetDict
        from evaluation.data import prepare,pinned_datasets
        from evaluation.artifacts import write_committed,read_committed
        from evaluation.protocol import DEFAULT_PROTOCOL,DATASET,select_data_lock
        local=DatasetDict({'test':Dataset.from_dict({'text':['a b','c de']})})
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);seed=root/'seed.json';output=root/'lambada.json'
            write_committed(seed,{'repositories':{DATASET:'fixed-revision','unused/repo':'unused'}})
            with patch.object(datasets,'load_dataset',return_value=local) as load:
                prepare(DEFAULT_PROTOCOL,output,seed)
            self.assertEqual(load.call_args.kwargs['revision'],'fixed-revision')
            lock=select_data_lock(read_committed(output))
            self.assertEqual(lock['repositories'],{DATASET:'fixed-revision'})
            self.assertEqual(len(lock['snapshots']),1)
            with pinned_datasets(lock['repositories'],snapshots=lock['snapshots'],
                                 base_dir=root,allowed_repositories={DATASET}):
                restored=datasets.load_dataset(DATASET,name='default')
            self.assertEqual(restored['test'][:],local['test'][:])

    def test_official_lambada_task_scores_complete_target_words(self):
        import math
        import torch
        import datasets
        from datasets import Dataset,DatasetDict
        from lm_eval.tasks import TaskManager
        from lm_eval.evaluator import simple_evaluate
        from evaluation.protocol import TASK

        class LastWordModel:
            def __call__(self,ids,seed):
                logits=torch.zeros(len(ids),128)
                for i,token in enumerate(ids):
                    target=32 if token in (ord('a'),ord('c')) else token+1
                    if token==32:target=ids[i-1]+1
                    logits[i,target]=2.0
                return logits

        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'lambada.parquet'
            Dataset.from_list([{'text':'a b'},{'text':'c de'}]).to_parquet(str(path))
            local=DatasetDict({'test':Dataset.from_parquet(str(path),cache_dir=str(Path(d)/'cache'))})
            with patch.object(datasets,'load_dataset',return_value=local) as load:
                task=TaskManager().load_task_or_group(TASK)[TASK]
            loaded_path=load.call_args.args[0] if load.call_args.args else load.call_args.kwargs['path']
            self.assertEqual(loaded_path,'EleutherAI/lambada_openai')
            self.assertEqual(task.config.test_split,'test')
            result=simple_evaluate(OpenLoopLM(Tokenizer(),LastWordModel(),max_length=16),
                tasks=[task],num_fewshot=0,bootstrap_iters=0,log_samples=True)
            metrics=result['results'][TASK]
            self.assertEqual(metrics['sample_len'],2)
            self.assertEqual(metrics['acc,none'],1.0)
            # The two last words have2/3 byte tokens. The official PPL averages
            # whole-word log probabilities per example, not per byte token.
            expected=math.exp(2.5*(math.log(math.exp(2)+127)-2))
            self.assertAlmostEqual(metrics['perplexity,none'],expected,places=3)
            self.assertEqual(len(result['samples'][TASK]),2)

    def test_portable_snapshot_roundtrip_and_checksum_failure(self):
        from datasets import Dataset,DatasetDict
        import datasets
        from evaluation.data import pinned_datasets
        original=DatasetDict({'test':Dataset.from_dict({'text':['one','two'],'label':[0,1]})})
        with tempfile.TemporaryDirectory() as d:
            snapshots={};revisions={'fixture/repo':'fixed-revision'}
            with patch.object(datasets,'load_dataset',return_value=original):
                with pinned_datasets(revisions,materialize=snapshots,base_dir=Path(d)):
                    datasets.load_dataset('fixture/repo',name='default')
            with pinned_datasets(revisions,snapshots=snapshots,base_dir=Path(d)):
                restored=datasets.load_dataset('fixture/repo',name='default')
            self.assertEqual(restored['test'][:],original['test'][:])
            with pinned_datasets(revisions,snapshots=snapshots,base_dir=Path(d),
                                 allowed_repositories={'other/repo'}):
                with self.assertRaises(ValueError):datasets.load_dataset('fixture/repo',name='default')
            entry=next(iter(snapshots.values()))
            relative=entry['path'];entry['path']='../outside'
            with pinned_datasets(revisions,snapshots=snapshots,base_dir=Path(d)):
                with self.assertRaises(ValueError):datasets.load_dataset('fixture/repo',name='default')
            entry['path']=relative
            arrow=next(p for p in (Path(d)/entry['path']).rglob('*.arrow'))
            with arrow.open('ab') as f:f.write(b'corrupt')
            with pinned_datasets(revisions,snapshots=snapshots,base_dir=Path(d)):
                with self.assertRaises(ValueError):datasets.load_dataset('fixture/repo',name='default')


if __name__=='__main__':unittest.main()
