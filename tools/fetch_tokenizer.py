#!/usr/bin/env python3
"""Download only the public pinned tokenizer/config/license files, not weights."""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request
import uuid

REPO = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    lock = json.loads((REPO/'configs/data/tokenizer.lock.json').read_text())
    args.output.mkdir(parents=True,exist_ok=True)
    for name, info in lock['files'].items():
        target = args.output/name
        if target.exists():
            if digest(target) != info['sha256']:
                raise ValueError('Existing tokenizer file differs: '+str(target))
            continue
        temporary = target.with_name('.download-'+uuid.uuid4().hex)
        try:
            with urllib.request.urlopen(info['source'],timeout=60) as source, temporary.open('xb') as stream:
                while True:
                    chunk = source.read(1024*1024)
                    if not chunk:
                        break
                    stream.write(chunk)
            if temporary.stat().st_size != info['bytes'] or digest(temporary) != info['sha256']:
                raise ValueError('Tokenizer checksum/size differs: '+name)
            temporary.rename(target)
        finally:
            temporary.unlink(missing_ok=True)
        print(name+' verified')


if __name__ == '__main__':
    main()
