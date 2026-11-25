"""Check the fixed public snapshot identity and split metadata before allocation."""
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
COUNTS = {'train':201000000000,'val':100000000,'test':100000000}


def validate_snapshot(snapshot, root=None):
    if not snapshot.get('complete') or snapshot.get('counts') != COUNTS:
        raise ValueError('Snapshot does not match the 201B/100M/100M budget')
    expected = json.loads((REPO/'configs/data/dolma3_mix_201b.json').read_text())
    for key in ('dataset','revision','seed','workers','index_sha256','tokenizer_json_sha256','eod_token_id'):
        if snapshot.get('plan',{}).get(key) != expected[key]:
            raise ValueError('Snapshot source/tokenizer policy differs: '+key)
    for split, count in COUNTS.items():
        parts = snapshot.get('splits',{}).get(split,[])
        if not parts or sum(int(p['tokens']) for p in parts) != count:
            raise ValueError('Snapshot split inventory differs: '+split)
        for part in parts:
            prefix = Path(part['prefix'])
            if prefix.is_absolute() or '..' in prefix.parts or int(part['tokens']) <= 0:
                raise ValueError('Invalid relative token-shard prefix')
            if root is not None:
                base = Path(root)/prefix
                if Path(str(base)+'.bin').stat().st_size != int(part['tokens'])*4:
                    raise ValueError('Token shard size differs: '+str(prefix))
                if not Path(str(base)+'.idx').is_file():
                    raise ValueError('Missing token index: '+str(prefix))
