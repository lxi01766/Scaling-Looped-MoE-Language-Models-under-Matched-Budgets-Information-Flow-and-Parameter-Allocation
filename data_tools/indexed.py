"""Write Megatron mmap indexed datasets without importing a GPU training runtime.

Format compatibility: NVIDIA/Megatron-LM core_v0.12.1, indexed_dataset.py.
Every document is one sequence. Qwen token IDs are stored as int32 (dtype 4).
"""
import os
import struct
from pathlib import Path

import numpy as np


def sha256_file(path):
    import hashlib
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_documents(prefix, documents):
    prefix = Path(prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    for suffix in [".bin", ".idx"]:
        if Path(str(prefix)+suffix).exists():
            raise FileExistsError(str(prefix)+suffix)
    lengths = []
    with open(str(prefix)+".bin.partial", "wb") as output:
        for tokens in documents:
            array = np.asarray(tokens, dtype="<i4")
            if array.ndim != 1 or not len(array) or len(array) >= 2**31:
                raise ValueError("Each document must be a nonempty int32-sized sequence")
            if int(array.min()) < 0:
                raise ValueError("Negative token ID")
            lengths.append(len(array))
            output.write(array.tobytes())
        output.flush()
    if not lengths:
        raise ValueError("No documents supplied")
    lengths = np.asarray(lengths, dtype="<i4")
    pointers = np.zeros(len(lengths), dtype="<i8")
    pointers[1:] = np.cumsum(lengths[:-1], dtype=np.int64) * 4
    boundaries = np.arange(len(lengths)+1, dtype="<i8")
    with open(str(prefix)+".idx.partial", "wb") as output:
        output.write(b"MMIDIDX\x00\x00")
        output.write(struct.pack("<Q", 1))
        output.write(struct.pack("<B", 4))
        output.write(struct.pack("<QQ", len(lengths), len(boundaries)))
        output.write(lengths.tobytes())
        output.write(pointers.tobytes())
        output.write(boundaries.tobytes())
    os.replace(str(prefix)+".bin.partial", str(prefix)+".bin")
    os.replace(str(prefix)+".idx.partial", str(prefix)+".idx")
    return {"prefix": str(prefix), "tokens": int(lengths.sum(dtype=np.int64)),
            "documents": len(lengths), "dtype": "int32",
            "bin_bytes": Path(str(prefix)+".bin").stat().st_size,
            "bin_sha256": sha256_file(str(prefix)+".bin"),
            "idx_sha256": sha256_file(str(prefix)+".idx")}


def read_index(prefix):
    with open(str(prefix)+".idx", "rb") as stream:
        if stream.read(9) != b"MMIDIDX\x00\x00":
            raise ValueError("Invalid Megatron index header")
        version, = struct.unpack("<Q", stream.read(8))
        code, = struct.unpack("<B", stream.read(1))
        count, boundaries = struct.unpack("<QQ", stream.read(16))
        if (version, code) != (1, 4):
            raise ValueError("Expected mmap v1 int32 tokens")
        lengths = np.frombuffer(stream.read(count*4), dtype="<i4").copy()
        pointers = np.frombuffer(stream.read(count*8), dtype="<i8").copy()
        docs = np.frombuffer(stream.read(boundaries*8), dtype="<i8").copy()
        if stream.read(1):
            raise ValueError("Unexpected index tail")
    if not np.array_equal(docs, np.arange(count+1)):
        raise ValueError("Expected exactly one sequence per document")
    if Path(str(prefix)+".bin").stat().st_size != int(lengths.sum(dtype=np.int64))*4:
        raise ValueError("Token byte count does not match index")
    return lengths, pointers, docs
