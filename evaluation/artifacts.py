import hashlib
import json
from pathlib import Path
import uuid


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def read_committed(path):
    path = Path(path)
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != path.with_name(path.name+'.COMMITTED').read_text().strip():
        raise ValueError('Uncommitted or corrupt evaluation artifact: '+str(path))
    return json.loads(raw)


def write_committed(path, value):
    from data_tools.commits import immutable_json
    path = Path(path)
    json.dumps(value,allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.with_name(path.name+'.COMMITTED').exists() and read_committed(path) == value:
            return
        if path.with_name(path.name+'.COMMITTED').exists():raise FileExistsError(str(path))
        # Preserve uncommitted predecessors, including reports from interrupted jobs.
        path.rename(path.with_name(path.name+'.uncommitted-'+uuid.uuid4().hex))
    # Reuse the training-proven FUSE fsync + delayed readback + marker protocol.
    immutable_json(path,value)


class ResponseCache:
    """Closed immutable segments; a crash loses at most one uncommitted segment."""
    def __init__(self, root, namespace, segment_size=128):
        self.root = Path(root)/digest(namespace)
        self.values, self.pending = {}, {}
        self.segment_size = segment_size
        for p in sorted(self.root.glob('segment-*.json')):
            if p.with_name(p.name+'.COMMITTED').exists():
                for key, value in read_committed(p).items():
                    if key in self.values and self.values[key] != value:
                        raise ValueError('Conflicting cached model response')
                    self.values[key] = value

    def get(self, key):
        return self.values.get(digest(key))

    def put(self, key, value):
        key = digest(key)
        self.values[key] = value
        self.pending[key] = value
        if len(self.pending) >= self.segment_size:
            self.flush()

    def flush(self):
        if self.pending:
            write_committed(self.root/('segment-'+uuid.uuid4().hex+'.json'), self.pending)
            self.pending = {}
