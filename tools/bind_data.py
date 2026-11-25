#!/usr/bin/env python3
"""Bind all eight recipes to one newly prepared, committed public-data snapshot.

Commit timestamps and shard UUIDs can change a manifest hash without changing
its token stream. A new snapshot still receives a new explicit recipe identity.
"""
import argparse
import hashlib
import json
from pathlib import Path
from data_identity import validate_snapshot

REPO = Path(__file__).resolve().parents[1]


def bind(manifest, output):
    raw = manifest.read_bytes()
    checksum = hashlib.sha256(raw).hexdigest()
    if manifest.with_name(manifest.name+'.COMMITTED').read_text().strip() != checksum:
        raise ValueError('Manifest lacks its matching completion marker')
    snapshot = json.loads(raw)
    validate_snapshot(snapshot)
    output.mkdir(parents=True,exist_ok=True)
    result = {}
    for source in sorted((REPO/'configs/recipes').glob('*.json')):
        plan = json.loads(source.read_text())
        plan['data_manifest_sha256'] = checksum
        plan.pop('schema_sha256',None)
        plan['schema_sha256'] = hashlib.sha256(json.dumps(plan,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        text = json.dumps(plan,indent=2)+'\n'
        target = output/source.name
        if target.exists() and target.read_text() != text:
            raise FileExistsError('Refusing to replace a different recipe: '+str(target))
        target.write_text(text)
        result[source.name] = plan['schema_sha256']
    return {'data_manifest_sha256':checksum,'recipes':result}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    print(json.dumps(bind(args.manifest,args.output),indent=2))
