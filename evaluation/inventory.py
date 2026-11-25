"""Read-only inventory. A final checkpoint is train_iters, never latest-so-far."""
import argparse
import hashlib
import json
from pathlib import Path

from evaluation.artifacts import read_committed


def inspect_checkpoint(experiment, plan, step):
    experiment = Path(experiment)
    directory = experiment/'checkpoints'/('iter_%07d' % step)
    result = {'method':plan['method'], 'step':step, 'experiment':str(experiment),
              'checkpoint':str(directory), 'schema_sha256':plan['schema_sha256'],
              'consumed_tokens':step*plan['global_batch_size']*plan['sequence_length']}
    if not (directory/'PUBLIC.COMPLETED.json.COMMITTED').exists():
        removed = experiment/'retention'/('removed-%07d.json' % step)
        result['status'] = 'removed' if removed.exists() else 'missing_or_pending'
        return result
    metadata = read_committed(directory/'PUBLIC.COMPLETED.json')
    if (metadata['iteration'] != step or metadata['schema_sha256'] != plan['schema_sha256']
            or not metadata.get('complete') or not metadata.get('files_fully_published')):
        raise ValueError('Checkpoint identity/completion mismatch')
    if metadata['consumed_tokens']!=result['consumed_tokens']:
        raise ValueError('Checkpoint token budget does not match the recipe')
    files = {}
    if metadata['world_size']!=plan.get('world_size',metadata['world_size']):
        raise ValueError('Checkpoint training world size differs')
    for node in range(metadata['world_size']//16):
        receipt=directory/('PUBLIC.FILES.node%02d.json'%node)
        for item in read_committed(receipt)['files']:
            name = item['path']
            if Path(name).is_absolute() or '..' in Path(name).parts:
                raise ValueError('Checkpoint file escapes its directory')
            if name in files and files[name] != item:
                raise ValueError('Conflicting checkpoint receipts')
            files[name] = item
    records = [files[n] for n in sorted(files)]
    if hashlib.sha256(json.dumps(records,sort_keys=True).encode()).hexdigest() != metadata['file_manifest_sha256']:
        raise ValueError('Checkpoint file inventory differs from completion marker')
    models = [v for k,v in files.items() if k.endswith('/model_optim_rng.pt')]
    if len(models) != plan['expert_parallel_size']:
        raise ValueError('Checkpoint lacks expected EP model shards')
    for item in models:
        if (directory/item['path']).stat().st_size != item['bytes']:
            raise ValueError('Checkpoint model shard has incorrect size')
    result.update(status='complete', checkpoint_sha256=hashlib.sha256(
        (directory/'PUBLIC.COMPLETED.json').read_bytes()).hexdigest(), models=models,
        source_world_size=metadata['world_size'])
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--experiments',type=Path,required=True,
                   help='JSON list of {experiment, recipe}; recipe must match the deployed schema')
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();rows=[]
    for entry in json.loads(args.experiments.read_text()):
        plan=json.loads(Path(entry['recipe']).read_text())
        for step in (10000,plan['train_iters']):
            rows.append({**inspect_checkpoint(entry['experiment'],plan,step),
                         'recipe':entry['recipe']})
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(rows,indent=2)+'\n')
    print(json.dumps(rows,indent=2))


if __name__=='__main__':main()
