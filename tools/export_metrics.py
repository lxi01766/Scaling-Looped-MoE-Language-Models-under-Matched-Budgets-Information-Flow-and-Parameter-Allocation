#!/usr/bin/env python3
"""Export committed raw training metrics, choosing the latest exact duplicate step."""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def records(root, phase='formal'):
    latest = {}
    for path in sorted((root/'metrics/raw').glob('*/*.jsonl')):
        marker = path.with_name(path.name+'.COMMITTED')
        if not marker.is_file():
            continue
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != marker.read_text().strip():
            raise ValueError('Corrupt committed metric segment: '+str(path))
        for line in raw.decode().splitlines():
            row = json.loads(line)
            if phase != 'all' and row['phase'] != phase:
                continue
            step = int(row['step'])
            if step not in latest or row['wall_time_unix'] >= latest[step]['wall_time_unix']:
                latest[step] = row
    return [latest[step] for step in sorted(latest)]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--phase',choices=('formal','test','all'),default='formal')
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    rows = records(args.run,args.phase)
    fields = ['step','consumed_tokens','lm_loss','grad_norm','learning_rate',
        'step_seconds','last_sample_id','last_block_id','wall_time_unix','phase','attempt']
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({'points':len(rows),'output':str(args.output)}))
