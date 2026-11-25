import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import uuid
import importlib
from evaluation.protocol import load_protocol, select_data_lock, validate_result, DATASET


def report_result(result):
    validate_result(result, smoke=result['openloop']['smoke'])
    target=os.environ.get('OPENLOOP_EVAL_REPORTER')
    if target:
        module,function=target.rsplit(':',1)
        getattr(importlib.import_module(module),function)(result)


def main():
    p=argparse.ArgumentParser(add_help=False)
    p.add_argument('--eval-recipe',required=True,type=Path)
    p.add_argument('--eval-checkpoint',required=True,type=Path)
    p.add_argument('--eval-output',required=True,type=Path)
    p.add_argument('--eval-suite',required=True,type=Path)
    p.add_argument('--eval-data-lock',required=True,type=Path)
    p.add_argument('--eval-smoke',action='store_true')
    own,remaining=p.parse_known_args();sys.argv=[sys.argv[0]]+remaining
    from evaluation.native import NativeEngine
    from evaluation.artifacts import ResponseCache,write_committed,read_committed,digest
    plan=json.loads(own.eval_recipe.read_text());suite=load_protocol(own.eval_suite)
    data_lock=select_data_lock(read_committed(own.eval_data_lock))
    engine=NativeEngine(plan,own.eval_checkpoint,os.environ['PUBLIC_MINDSPEED_LLM_ROOT'])
    if engine.rank!=0:
        engine.serve();engine.finish();return
    try:
        from lm_eval import evaluator
        from lm_eval.tasks import TaskManager
        from transformers import AutoTokenizer
        from megatron.training import get_args
        from evaluation.model import OpenLoopLM
        tokenizer=AutoTokenizer.from_pretrained(get_args().tokenizer_name_or_path,local_files_only=True)
        checkpoint_hash=hashlib.sha256((own.eval_checkpoint/'PUBLIC.COMPLETED.json').read_bytes()).hexdigest()
        from evaluation.data import pinned_datasets
        namespace={'checkpoint_sha256':checkpoint_hash,'suite':suite,'smoke':own.eval_smoke,
                   'harness_commit':'d6de81643928d653435c431bae19945d41d32520',
                   'data_lock':data_lock,
                   'adapter_sha256':hashlib.sha256(b''.join(
                       Path(__file__).with_name(n).read_bytes() for n in ['model.py','scoring.py','native.py','artifacts.py'])).hexdigest(),
                   'tokenizer_sha256':hashlib.sha256((Path(get_args().tokenizer_name_or_path)/'tokenizer.json').read_bytes()).hexdigest(),
                   'backend':'native-ep8-full-prefix-v1','response_seed':suite['seed']}
        run_root=own.eval_output/digest(namespace)
        if own.eval_smoke:
            from evaluation.smoke_native import check_engine
            check_engine(engine,tokenizer,own.eval_checkpoint,run_root/'native-probe')
        manager=TaskManager()
        for task in suite['tasks']:
            directory=run_root/task['task'];result_path=directory/'results.json'
            completed=[p for p in directory.glob('results*.json')
                       if p.with_name(p.name+'.COMMITTED').exists()]
            if completed:
                for p in completed:report_result(read_committed(p))
                continue
            cache=ResponseCache(directory/'responses',namespace)
            lm=OpenLoopLM(tokenizer,engine.forward,cache,max_length=suite['context_length'],
                seed=suite['seed'])
            with pinned_datasets(dict(data_lock['repositories']),snapshots=data_lock.get('snapshots'),
                                 base_dir=own.eval_data_lock.parent,allowed_repositories={DATASET}):
                result=evaluator.simple_evaluate(model=lm,tasks=[task['task']],num_fewshot=task['fewshot'],task_manager=manager,
                    limit=suite['smoke_limit'] if own.eval_smoke else None,
                    bootstrap_iters=0 if own.eval_smoke else 1000,log_samples=True,
                    random_seed=suite['seed'],numpy_random_seed=suite['seed'],
                    torch_random_seed=suite['seed'],fewshot_random_seed=suite['seed'])
            validate_result(result, smoke=own.eval_smoke)
            cache.flush()
            engine.check_frozen()
            result['openloop']={**namespace,'method':plan['method'],
                'step':int(own.eval_checkpoint.name.split('_')[-1]),'task':task,
                'consumed_training_tokens':int(own.eval_checkpoint.name.split('_')[-1])*plan['global_batch_size']*plan['sequence_length'],
                'context_truncations':lm.truncations,'dataset_splits':{
                    k:v.get('test_split') or v.get('validation_split') for k,v in result.get('configs',{}).items()},
                'full_benchmark':not own.eval_smoke}
            # Normalize NumPy scalars without permitting arbitrary objects in results.
            normalized=json.loads(json.dumps(result,default=lambda x:x.item() if hasattr(x,'item') else str(x)))
            if result_path.exists():result_path=directory/('results-retry-'+uuid.uuid4().hex+'.json')
            write_committed(result_path,normalized)
            report_result(normalized)
            print('[EVAL_TASK_COMPLETE] '+json.dumps({'method':plan['method'],'task':task['task'],
                  'smoke':own.eval_smoke,'metrics':result['results']}),flush=True)
    finally:
        target=os.environ.get('OPENLOOP_EVAL_FINISHER')
        try:
            if target:
                module,function=target.rsplit(':',1)
                getattr(importlib.import_module(module),function)()
        finally:engine.finish()


if __name__=='__main__':main()
