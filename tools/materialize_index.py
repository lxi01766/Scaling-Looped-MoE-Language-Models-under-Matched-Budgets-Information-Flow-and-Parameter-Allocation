#!/usr/bin/env python3
"""Expand the frozen public raw-shard inventory and verify its original checksum."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    lock = json.loads((REPO/'configs/data/source_index.lock.json').read_text())
    compressed = (REPO/'configs/data/source_index.json.gz').read_bytes()
    if hashlib.sha256(compressed).hexdigest() != lock['compressed_sha256']:
        raise ValueError('Compressed index checksum mismatch')
    raw = gzip.decompress(compressed)
    if len(raw) != lock['raw_bytes'] or hashlib.sha256(raw).hexdigest() != lock['raw_sha256']:
        raise ValueError('Raw index checksum mismatch')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    if args.output.exists():
        if args.output.read_bytes() != raw:
            raise FileExistsError('Existing index differs')
    else:
        with args.output.open('xb') as stream:
            stream.write(raw)
    print(json.dumps({'sha256':lock['raw_sha256'],'members':len(json.loads(raw))}))


if __name__ == '__main__':
    main()
