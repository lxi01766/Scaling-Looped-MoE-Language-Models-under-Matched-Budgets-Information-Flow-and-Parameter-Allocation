"""Read the shared sample order from committed int32 token shards."""

import hashlib
import json
import os
import tempfile
import uuid
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from data_tools.commits import immutable_json, _write_new


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for data in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(data)
    return digest.hexdigest()


def load_snapshot(manifest_path, checksum):
    path = Path(manifest_path)
    if path.with_name(path.name + ".COMMITTED").read_text().strip() != checksum:
        raise ValueError("Data completion marker does not match the plan")
    if file_sha256(path) != checksum:
        raise ValueError("Data manifest content hash does not match")
    result = json.loads(path.read_text())
    if not result["complete"] or result["counts"] != {"train": 201000000000, "val": 100000000, "test": 100000000}:
        raise ValueError("Public data snapshot does not reach the confirmed token quota")
    return result


def prepare_order(root, checksum, sequence_length, seed, total_tokens):
    """Publish one immutable order; verify independently generated node-local copies."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    blocks = (int(total_tokens)-1)//sequence_length
    if blocks >= 2**32:
        raise ValueError('uint32 index capacity is insufficient')
    name = 'order-%s-s%d-seed%d' % (checksum[:16], sequence_length, seed)
    metadata_path = root/(name+'.json')
    local_root = Path(os.environ.get('PUBLIC_LOCAL_INDEX_DIR', tempfile.gettempdir()+'/public-token-order'))/name
    local = local_root/'order.npy'
    leader = int(os.environ.get('LOCAL_RANK', '0')) == 0
    if leader:
        local_root.mkdir(parents=True, exist_ok=True)
        order = np.arange(blocks, dtype=np.uint32)
        np.random.default_rng(seed).shuffle(order)
        temporary = local_root/('order-'+uuid.uuid4().hex+'.npy')
        np.save(temporary, order, allow_pickle=False)
        # Atomic replacement is only used on the node-local filesystem.
        os.replace(temporary, local)
        digest = file_sha256(local)
        if torch.distributed.get_rank() == 0:
            commit = metadata_path.with_name(metadata_path.name+'.COMMITTED')
            if not commit.exists():
                destination = root/('order-'+uuid.uuid4().hex+'.npy')
                # Explicit buffered writes + fsync/close + verified readback, never sendfile.
                print('[PUBLIC_DATA_INDEX_PUBLISH] '+json.dumps({'status':'writing','blocks':blocks,'sha256':digest}),flush=True)
                _write_new(destination, local.read_bytes())
                metadata = {'manifest_sha256': checksum, 'sequence_length': sequence_length,
                    'seed': seed, 'blocks': blocks, 'file': destination.name,
                    'sha256': digest, 'numpy_version': np.__version__,
                    'algorithm': 'numpy.default_rng(seed).shuffle(uint32_arange)'}
                immutable_json(metadata_path, metadata)
                print('[PUBLIC_DATA_INDEX_PUBLISH] '+json.dumps({'status':'committed','blocks':blocks,'sha256':digest}),flush=True)
    torch.distributed.barrier()
    raw = metadata_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != metadata_path.with_name(metadata_path.name+'.COMMITTED').read_text().strip():
        raise ValueError('Shared sample index lacks a valid commit')
    metadata = json.loads(raw)
    if (metadata['manifest_sha256'], metadata['sequence_length'], metadata['seed'], metadata['blocks']) != (checksum, sequence_length, seed, blocks):
        raise ValueError('Shared sample index configuration does not match')
    if leader and file_sha256(local) != metadata['sha256']:
        raise ValueError('Index rebuilt on this node differs from the frozen global permutation')
    torch.distributed.barrier()
    return local


class FrozenTokenDataset(Dataset):
    """Map raw sample ids to fixed contiguous token windows; the consumed position is managed by the Megatron sampler."""

    def __init__(self, snapshot_root, parts, samples, sequence_length, seed,
                 order_path=None, fixed_eval_blocks=None):
        self.root = Path(snapshot_root)
        self.parts = list(parts)
        self.sequence_length = sequence_length
        self.samples = int(samples)
        lengths = np.asarray([int(x["tokens"]) for x in self.parts], dtype=np.int64)
        self.ends = np.cumsum(lengths, dtype=np.int64)
        self.total_tokens = int(self.ends[-1])
        self.blocks = (self.total_tokens-1)//sequence_length
        if self.blocks < 1:
            raise ValueError("Data split has no complete sequence")
        self.fixed_eval_blocks = fixed_eval_blocks
        if order_path is not None:
            self.order = np.load(order_path, mmap_mode="r", allow_pickle=False)
            if self.order.shape != (self.blocks,) or self.order.dtype != np.uint32:
                raise ValueError("Training sample permutation does not match the data length")
            if self.samples > self.blocks:
                raise ValueError("Formal training requests exceed the fixed token inventory")
        else:
            self.order = np.arange(self.blocks, dtype=np.uint32)
            np.random.default_rng(seed).shuffle(self.order)
        self._opened = OrderedDict()

    def __len__(self):
        return self.samples

    def _read(self, offset, size):
        arrays = []
        while size:
            number = int(np.searchsorted(self.ends, offset, side="right"))
            if number >= len(self.parts):
                raise IndexError("Token window exceeds the committed data")
            start = 0 if number == 0 else int(self.ends[number-1])
            if number not in self._opened:
                part = self.parts[number]
                path = Path(str(self.root/part["prefix"])+".bin")
                if path.stat().st_size != int(part["tokens"])*4:
                    raise ValueError("Committed token file length does not match the manifest")
                self._opened[number] = np.memmap(path, mode="r", dtype="<i4")
            self._opened.move_to_end(number)
            take = min(size, int(self.ends[number])-offset)
            arrays.append(np.array(self._opened[number][offset-start:offset-start+take], dtype=np.int64, copy=True))
            offset += take
            size -= take
            while len(self._opened) > 16:
                _, old = self._opened.popitem(last=False)
                old._mmap.close()
        return np.concatenate(arrays)

    def __getitem__(self, index):
        index = int(index)
        if index < 0 or index >= self.samples:
            raise IndexError(index)
        slot = index
        if self.fixed_eval_blocks is not None:
            slot %= min(self.blocks, self.fixed_eval_blocks)
        elif slot >= self.blocks:
            slot %= self.blocks
        block = int(self.order[slot])
        stream = self._read(block*self.sequence_length, self.sequence_length+1)
        return {"tokens": torch.from_numpy(stream[:-1].copy()),
                "labels": torch.from_numpy(stream[1:].copy()),
                "loss_mask": torch.ones(self.sequence_length, dtype=torch.float32),
                "position_ids": torch.arange(self.sequence_length, dtype=torch.int64),
                "public_sample_id": index, "public_block_id": block}


def build_datasets(plan, manifest_path, cache_root, requested_samples):
    snapshot = load_snapshot(manifest_path, plan["data_manifest_sha256"])
    sequence_length, seed = plan["sequence_length"], plan["seed"]
    order = prepare_order(cache_root, plan["data_manifest_sha256"], sequence_length,
                          seed, snapshot["counts"]["train"])
    root = Path(manifest_path).parent
    train = FrozenTokenDataset(root, snapshot["splits"]["train"], requested_samples[0], sequence_length, seed, order_path=order)
    valid = FrozenTokenDataset(root, snapshot["splits"]["val"], max(1, requested_samples[1]), sequence_length, seed+1,
                               fixed_eval_blocks=plan["eval_iters"]*plan["global_batch_size"])
    test = FrozenTokenDataset(root, snapshot["splits"]["test"], max(1, requested_samples[2]), sequence_length, seed+2,
                              fixed_eval_blocks=plan["eval_iters"]*plan["global_batch_size"])
    return train, valid, test
