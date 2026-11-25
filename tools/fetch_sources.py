#!/usr/bin/env python3
"""Fetch public upstream checkouts at the exact tested commits."""
import argparse
import json
from pathlib import Path
import subprocess

REPO = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=REPO/'third_party')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    lock = json.loads((REPO/'sources.lock.json').read_text())['repositories']
    commands = []
    for name, source in lock.items():
        target = args.output.resolve()/name
        if not target.exists():
            commands.append(['git','clone','--no-checkout','--filter=blob:none',source['url'],str(target)])
        elif not args.dry_run:
            subprocess.run(['git','-C',str(target),'diff','--exit-code','--quiet','HEAD'],check=True)
        commands += [['git','-C',str(target),'fetch','origin',source['commit']],
                     ['git','-C',str(target),'checkout','--detach',source['commit']]]
    if args.dry_run:
        print(json.dumps(commands,indent=2))
        return
    args.output.mkdir(parents=True,exist_ok=True)
    for command in commands:
        subprocess.run(command,check=True)


if __name__ == '__main__':
    main()
