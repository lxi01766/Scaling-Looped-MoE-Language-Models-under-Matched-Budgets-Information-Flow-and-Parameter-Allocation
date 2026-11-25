"""Publish closed native artifacts as immutable files on shared storage."""
import hashlib
import json
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from data_tools.commits import immutable_json, _write_new, _wait_readback


def copy_closed_file(source, destination):
    source, destination = Path(source), Path(destination)
    if source.is_symlink():
        raise ValueError('artifact source must be a regular file')
    content = source.read_bytes()
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        _write_new(destination, content)
    except FileExistsError:
        # Identical files from more than one native rank may share a name.
        _wait_readback(destination, content)
    return {'bytes':len(content), 'sha256':hashlib.sha256(content).hexdigest()}


def publish_events(local_directory, persistent_directory, published):
    local_directory, persistent_directory = Path(local_directory), Path(persistent_directory)
    for path in sorted(local_directory.rglob('events.out.tfevents.*')):
        relative = str(path.relative_to(local_directory))
        if relative not in published:
            destination = persistent_directory/relative
            if destination.exists():
                content = path.read_bytes()
                _wait_readback(destination, content)
                published[relative] = hashlib.sha256(content).hexdigest()
                continue
            temporary = destination.with_name('.pending-event-'+uuid.uuid4().hex)
            receipt = copy_closed_file(path, temporary)
            # Fresh destination only:hide in-progress copies from standard event readers.
            temporary.rename(destination)
            _wait_readback(destination,path.read_bytes())
            published[relative] = receipt['sha256']


def prepare_checkpoint_directory(directory):
    directory = Path(directory)
    if directory.exists():
        if (directory/'PUBLIC.COMPLETED.json.COMMITTED').exists():
            raise FileExistsError('refusing to replace a committed checkpoint: '+str(directory))
        directory.rename(directory.with_name(directory.name+'.uncommitted-'+uuid.uuid4().hex))
    directory.mkdir(parents=True)


def publish_checkpoint_node(local_directory, persistent_directory, node_index):
    local_directory, persistent_directory = Path(local_directory), Path(persistent_directory)
    if not local_directory.is_dir():
        raise ValueError('native checkpoint directory was not created')
    paths = [path for path in sorted(local_directory.rglob('*')) if path.is_file()]
    def publish(path):
        relative = str(path.relative_to(local_directory))
        if relative.startswith('PUBLIC.'):
            raise ValueError('unexpected native artifact name')
        receipt = copy_closed_file(path,persistent_directory/relative)
        return dict(path=relative,**receipt)
    # Four bounded I/O workers;native tensor files are already closed and immutable.
    with ThreadPoolExecutor(max_workers=4) as pool:
        files = list(pool.map(publish,paths))
    immutable_json(persistent_directory/('PUBLIC.FILES.node%02d.json'%node_index),
        {'node_index':node_index,'files':files})


def checkpoint_file_manifest(directory, expected_nodes, checkpoint_format="torch_dist", expected_expert_shards=16):
    directory = Path(directory)
    combined = {}
    for node in range(expected_nodes):
        path = directory/('PUBLIC.FILES.node%02d.json'%node)
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=path.with_name(path.name+'.COMMITTED').read_text().strip():
            raise ValueError('checkpoint file receipt is not committed')
        receipt = json.loads(raw)
        if receipt['node_index']!=node:
            raise ValueError('checkpoint node receipt has the wrong index')
        for item in receipt['files']:
            relative = Path(item['path'])
            if relative.is_absolute() or '..' in relative.parts:
                raise ValueError('checkpoint receipt path escapes its directory')
            if item['path'] in combined and combined[item['path']]!=item:
                raise ValueError('different native ranks published conflicting checkpoint files')
            combined[item['path']] = item
    if checkpoint_format=='torch_dist':
        if 'common.pt' not in combined or '.metadata' not in combined:
            raise ValueError('native torch_dist common state or metadata is missing')
    elif checkpoint_format=='torch':
        models=[name for name in combined if Path(name).name=='model_optim_rng.pt']
        optimizers=[name for name in combined if Path(name).name=='distrib_optim.pt']
        if len(models)!=expected_expert_shards or len(optimizers)!=expected_expert_shards or {str(Path(x).parent) for x in models}!={str(Path(x).parent) for x in optimizers}:
            raise ValueError('native torch checkpoint missing expert/model or distributed Adam shards: %d models,%d optimizers'%(len(models),len(optimizers)))
    else:
        raise ValueError('unsupported checkpoint backend')
    records = [combined[name] for name in sorted(combined)]
    return {'checkpoint_format':checkpoint_format,'files_fully_published':True,'file_count':len(records),
        'file_bytes':sum(x['bytes'] for x in records),
        'file_manifest_sha256':hashlib.sha256(json.dumps(records,sort_keys=True).encode()).hexdigest()}

class DigestWriter:
    """Sequential file-like sink accepted by native torch.save,without local staging."""
    def __init__(self, stream):
        self.stream, self.bytes, self.digest = stream, 0, hashlib.sha256()

    def write(self, content):
        view = memoryview(content).cast('B')
        written = self.stream.write(view)
        if written != view.nbytes:
            raise IOError('short checkpoint write')
        self.digest.update(view)
        self.bytes += written
        return written

    def flush(self):
        self.stream.flush()

    def tell(self):
        return self.bytes


def wait_file_digest(path, size, digest, timeout=120):
    import errno
    import time
    deadline = time.monotonic()+timeout
    observed = None
    while True:
        try:
            checksum, count = hashlib.sha256(), 0
            with Path(path).open('rb') as stream:
                for block in iter(lambda:stream.read(8*1024*1024),b''):
                    count += len(block);checksum.update(block)
            observed = (count,checksum.hexdigest())
            if observed == (size,digest):
                return
        except OSError as error:
            if error.errno not in (errno.ENOENT,errno.EBUSY,errno.EAGAIN):
                raise
            observed = str(error)
        if time.monotonic()>=deadline:
            raise IOError('checkpoint readback mismatch: %s expected=%s observed=%s'%(path,(size,digest),observed))
        time.sleep(.5)


def stream_native_file(save_function, obj, path, *args, **kwargs):
    from data_tools.commits import _sync
    path = Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('xb') as stream:
        writer = DigestWriter(stream)
        result = save_function(obj,writer,*args,**kwargs)
        _sync(stream)
        size,digest = writer.bytes,writer.digest.hexdigest()
    wait_file_digest(path,size,digest)
    return result,{'bytes':size,'sha256':digest}


def publish_checkpoint_rank(directory, rank, files):
    if files:
        immutable_json(Path(directory)/('PUBLIC.PARTS.rank%03d.json'%rank),{'rank':rank,'files':files})


def publish_checkpoint_node_parts(directory, node_index, local_world_size=16):
    directory = Path(directory);files=[]
    for rank in range(node_index*local_world_size,(node_index+1)*local_world_size):
        path = directory/('PUBLIC.PARTS.rank%03d.json'%rank)
        if not path.exists():
            continue
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=path.with_name(path.name+'.COMMITTED').read_text().strip():
            raise ValueError('native rank file receipt is incomplete')
        receipt = json.loads(raw)
        if receipt['rank']!=rank:
            raise ValueError('native rank file receipt index mismatch')
        files.extend(receipt['files'])
    immutable_json(directory/('PUBLIC.FILES.node%02d.json'%node_index),{'node_index':node_index,'files':files})
