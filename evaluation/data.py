"""Prepare only the pinned LAMBADA data; all models use the same snapshot."""
import contextlib
import hashlib
import json
from pathlib import Path
from evaluation.artifacts import digest
from evaluation.protocol import load_protocol, DATASET, DEFAULT_PROTOCOL


@contextlib.contextmanager
def pinned_datasets(lock, resolve=False, snapshots=None, base_dir=None, materialize=None,
                    allowed_repositories=None):
    import datasets
    from huggingface_hub import HfApi
    original=datasets.load_dataset
    def load(path,*args,**kwargs):
        if allowed_repositories is not None and path not in allowed_repositories:
            raise ValueError('Only the pinned LAMBADA dataset may be loaded')
        name=kwargs.get('name',args[0] if args else None)
        key=json.dumps([path,name],separators=(',',':'))
        if snapshots is not None:
            if kwargs.get('data_files') or kwargs.get('data_dir'):
                raise ValueError('This suite snapshot does not support alternate data_files/data_dir')
            if key not in snapshots:raise ValueError('Unprepared benchmark config: '+key)
            entry=snapshots[key]
            relative_directory=Path(entry['path'])
            if relative_directory.is_absolute() or '..' in relative_directory.parts:
                raise ValueError('Dataset directory escapes snapshot')
            directory=Path(base_dir)/relative_directory
            for relative,receipt in entry['files'].items():
                if Path(relative).is_absolute() or '..' in Path(relative).parts:raise ValueError('Dataset path escapes snapshot')
                raw=(directory/relative).read_bytes()
                if len(raw)!=receipt['bytes'] or hashlib.sha256(raw).hexdigest()!=receipt['sha256']:
                    raise ValueError('Benchmark snapshot file checksum differs')
            result=datasets.load_from_disk(str(directory))
            split=kwargs.get('split')
            return result[split] if split else result
        if path not in lock:
            if not resolve:raise ValueError('Unpinned benchmark dataset: '+str(path))
            lock[path]=HfApi().dataset_info(path).sha
        requested=kwargs.get('revision')
        if requested and requested not in ('main',lock[path]):
            raise ValueError('Benchmark requested a conflicting data revision')
        kwargs['revision']=lock[path]
        result=original(path,*args,**kwargs)
        if materialize is not None:
            directory=Path(base_dir)/'lambada-datasets'/digest([path,name])
            fingerprints={k:v._fingerprint for k,v in result.items()}
            if not directory.exists():
                directory.parent.mkdir(parents=True,exist_ok=True)
                result.save_to_disk(str(directory))
            restored=datasets.load_from_disk(str(directory))
            if set(restored)!=set(result):
                raise ValueError('Materialized dataset splits differ')
            for split in result:
                if result[split]._indices is not None:
                    raise ValueError('Indexed dataset views need explicit materialization')
                if not result[split].data.table.equals(restored[split].data.table,check_metadata=False):
                    raise ValueError('Materialized dataset values/order differ')
            materialize[key]={'path':str(directory.relative_to(base_dir)),
                              'source_fingerprints':fingerprints,'repository':path,'config':name,
                              'files':{str(p.relative_to(directory)):{'bytes':p.stat().st_size,
                                       'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
                                       for p in directory.rglob('*') if p.is_file()}}
        return result
    datasets.load_dataset=load
    try:yield
    finally:datasets.load_dataset=original


def prepare(suite_path, output, seed_lock=None):
    suite=load_protocol(suite_path)
    from lm_eval.tasks import TaskManager
    from evaluation.artifacts import write_committed
    output=Path(output)
    from evaluation.artifacts import read_committed
    previous=dict(read_committed(seed_lock)['repositories']) if seed_lock else {}
    lock={DATASET:previous[DATASET]} if DATASET in previous else {}
    fingerprints={};snapshots={}
    with pinned_datasets(lock,resolve=True,materialize=snapshots,base_dir=output.parent,
                         allowed_repositories={DATASET}):
        manager=TaskManager()
        for entry in suite['tasks']:
            tasks=manager.load_task_or_group(entry['task'])
            def inspect(tree):
                for key,task in tree.items():
                    if isinstance(task,dict):inspect(task)
                    elif hasattr(task,'dataset'):
                        fingerprints[str(key)]={split:getattr(ds,'_fingerprint',None)
                                                for split,ds in task.dataset.items()}
            inspect(tasks)
            print('[EVAL_DATA_PREPARED] '+entry['task'],flush=True)
    write_committed(output,{'repositories':lock,'dataset_fingerprints':fingerprints,
                            'snapshots':snapshots})


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--suite',default=DEFAULT_PROTOCOL);p.add_argument('--output',required=True)
    p.add_argument('--seed-lock')
    a=p.parse_args();prepare(a.suite,a.output,a.seed_lock)
