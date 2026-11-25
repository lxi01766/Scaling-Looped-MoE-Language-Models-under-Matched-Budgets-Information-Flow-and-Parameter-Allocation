"""Export completed LAMBADA PPL/accuracy with explicit protocol identities."""
import argparse
import csv
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from evaluation.artifacts import read_committed,digest
from evaluation.protocol import TASK,validate_result


def collect(root):
    seen={};rows=[]
    for p in sorted(Path(root).rglob('results*.json')):
        if not p.with_name(p.name+'.COMMITTED').exists():continue
        result=read_committed(p);meta=result['openloop']
        if meta['task']['task']!=TASK:continue
        validate_result(result,smoke=meta['smoke'])
        protocol_id=digest({k:meta.get(k) for k in ('suite','data_lock','adapter_sha256',
                           'tokenizer_sha256','harness_commit','backend')})
        identity=(meta['checkpoint_sha256'],protocol_id,meta['smoke'])
        if identity in seen:
            if seen[identity]!=result['results']:raise ValueError('Conflicting complete task metrics')
            continue
        seen[identity]=result['results']
        metrics=result['results'][TASK]
        rows.append({'method':meta['method'],'step':meta['step'],
            'training_tokens':meta['consumed_training_tokens'],
            'mode':'smoke' if meta['smoke'] else 'full','task':TASK,
            'data_split':meta['dataset_splits'].get(TASK,''),'sample_len':metrics['sample_len'],
            'perplexity':metrics['perplexity,none'],
            'perplexity_stderr':metrics.get('perplexity_stderr,none'),
            'accuracy':metrics['acc,none'],'accuracy_stderr':metrics.get('acc_stderr,none'),
            'checkpoint_sha256':meta['checkpoint_sha256'],'protocol_sha256':protocol_id,'result':str(p)})
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();rows=collect(a.root)
    if not rows:raise ValueError('No complete LAMBADA results')
    Path(a.output).parent.mkdir(parents=True,exist_ok=True)
    with Path(a.output).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print('Exported%d LAMBADA rows; smoke/full and protocol identities preserved'%len(rows))


if __name__=='__main__':main()
