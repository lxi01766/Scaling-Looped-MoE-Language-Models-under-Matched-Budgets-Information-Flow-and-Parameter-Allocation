"""Immutable, checksummed state commits for local and distributed storage.

The protocol never renames over an existing path. Readers only accept a JSON
record after its separate commit marker exists and its content hash matches.
An interrupted JSON write cannot become a usable checkpoint.
"""
import errno
import hashlib
import json
import os
import time
import uuid
from pathlib import Path


def _sync(stream):
    stream.flush()
    try:
        os.fsync(stream.fileno())
    except OSError as exc:
        # Some FUSE implementations do not implement fsync. Content verification
        # remains mandatory; other I/O errors must propagate.
        if exc.errno not in (errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP):
            raise


def _wait_readback(path, content, timeout=120):
    expected = hashlib.sha256(content).hexdigest()
    deadline = time.monotonic()+timeout
    attempt, observed, error = 0, None, None
    while True:
        try:
            raw = path.read_bytes()
            observed = (len(raw), hashlib.sha256(raw).hexdigest())
            if observed == (len(content), expected):
                return
            error = None
        except FileNotFoundError as exc:
            error = repr(exc)
        remaining = deadline-time.monotonic()
        if remaining <= 0:
            raise IOError("New state file was not durably readable: %s; expected=%s; observed=%s; error=%s"
                          % (path, (len(content), expected), observed, error))
        attempt += 1
        time.sleep(min(0.5*attempt, 5, remaining))


def _write_new(path, content):
    with path.open("xb") as stream:
        stream.write(content)
        _sync(stream)
    _wait_readback(path, content)


class Journal:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.version = 0

    def read(self):
        candidates = sorted(self.directory.glob("*.commit"), reverse=True)
        if not candidates:
            return None
        marker = candidates[0]
        version, checksum, _ = marker.stem.split("-", 2)
        if len([x for x in candidates if x.name.startswith(version+"-")]) != 1:
            raise RuntimeError("Concurrent writers committed the same state generation")
        path = marker.with_suffix(".json")
        content = path.read_bytes()
        if hashlib.sha256(content).hexdigest() != checksum:
            raise ValueError("Committed state checksum mismatch: "+str(path))
        value = json.loads(content)
        if value["journal_version"] != int(version):
            raise ValueError("Committed state generation mismatch")
        self.version = int(version)
        return value["value"]

    def write(self, value):
        version = self.version+1
        content = (json.dumps({"journal_version": version, "value": value},
                              sort_keys=True, ensure_ascii=False)+"\n").encode()
        checksum = hashlib.sha256(content).hexdigest()
        name = "%012d-%s-%s" % (version, checksum, uuid.uuid4().hex)
        path = self.directory/(name+".json")
        # New names eliminate destination-overwrite and negative-name-cache
        # assumptions that do not hold on every distributed filesystem.
        _write_new(path, content)
        _write_new(self.directory/(name+".commit"), (checksum+"\n").encode())
        self.version = version
        return str(path)


def immutable_json(path, value):
    """Create a final artifact once; accept an identical artifact on resume."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    content = (json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2)+"\n").encode()
    checksum = hashlib.sha256(content).hexdigest()
    marker = path.with_name(path.name+".COMMITTED")
    if path.exists():
        if hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
            if marker.exists():
                raise FileExistsError("Refusing to replace a different committed artifact: "+str(path))
            # Preserve an interrupted, never-committed final write under a new
            # name. No committed dataset files are removed or overwritten.
            path.rename(path.with_name(path.name+".uncommitted-"+uuid.uuid4().hex))
            _write_new(path, content)
    else:
        _write_new(path, content)
    _wait_readback(path, content)
    if not marker.exists():
        _write_new(marker, (checksum+"\n").encode())
    else:
        _wait_readback(marker, (checksum+"\n").encode())
    return checksum
