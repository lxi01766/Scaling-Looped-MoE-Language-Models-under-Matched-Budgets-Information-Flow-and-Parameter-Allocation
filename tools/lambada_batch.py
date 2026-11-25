"""Evaluate LAMBADA for four methods at10k/final on one allocated 16-device node."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from evaluation.inventory import inspect_checkpoint


def main():
    p=argparse.ArgumentParser()
    for name in ['experiments','output','sources-root','tokenizer','data-lock']:
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--allow-pending',action='store_true')
    args=p.parse_args();pending=[]
    for entry in json.loads(args.experiments.read_text()):
        recipe=Path(entry['recipe']);plan=json.loads(recipe.read_text())
        for step in (10000,plan['train_iters']):
            record=inspect_checkpoint(entry['experiment'],plan,step)
            if record['status']!='complete':
                pending.append(record)
                print('[EVAL_CHECKPOINT_PENDING] '+json.dumps(record),flush=True)
                continue
            command=[sys.executable,str(REPO/'tools/evaluate_lambada.py'),'--recipe',str(recipe),
                '--experiment',entry['experiment'],'--step',str(step),
                '--output',str(args.output/plan['method']/('step%d'%step)),
                '--sources-root',str(args.sources_root),'--tokenizer',str(args.tokenizer),
                '--data-lock',str(args.data_lock)]
            if args.smoke:command+=['--smoke']
            subprocess.run(command,check=True)
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'pending-checkpoints.json').write_text(json.dumps(pending,indent=2)+'\n')
    if pending and not args.allow_pending:raise RuntimeError('Requested final checkpoints are not yet complete')


if __name__=='__main__':main()
