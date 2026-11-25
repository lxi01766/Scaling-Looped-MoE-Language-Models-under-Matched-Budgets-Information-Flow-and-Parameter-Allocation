"""Bounded, validated reads of uncompressed ZIP members over HTTP Range.

The archive provider is a runtime argument, so public processing code contains
no organization-specific URL. ZIP members remain the original compressed data
files; the enclosing archive is never downloaded in full.
"""
import hashlib
import io
import os
import struct
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path


def fetch_range(url, start, length, etag=None, timeout=90):
    if length < 1:
        return b""
    headers = {"Range": "bytes=%d-%d" % (start, start+length-1),
               "Accept-Encoding": "identity", "User-Agent": "public-data-snapshot/0.2"}
    if etag:
        headers["If-Match"] = etag
    request = urllib.request.Request(url, headers=headers)
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                expected = "bytes %d-%d/" % (start, start+length-1)
                if response.status != 206 or not (response.headers.get("Content-Range") or "").startswith(expected):
                    raise IOError("Server did not honor the bounded byte range")
                if etag and response.headers.get("ETag") != etag:
                    raise ValueError("Source archive ETag changed")
                body = response.read(length+1)
            if len(body) != length:
                raise IOError("Short or overlong byte range response")
            return body
        except urllib.error.HTTPError as exc:
            if exc.code in {401, 403, 404, 412, 416}:
                raise
            if attempt == 3:
                raise
        except (urllib.error.URLError, TimeoutError, OSError):
            if attempt == 3:
                raise
        time.sleep(attempt+1)
    raise AssertionError("unreachable")


def member_data_offset(provider, member):
    if member["compression"] != 0:
        raise ValueError("This pipeline requires ZIP_STORED enclosing members")
    raw = fetch_range(provider["url"], member["offset"], 30, provider.get("etag"))
    fields = struct.unpack("<4s5H3I2H", raw)
    if fields[0] != b"PK\x03\x04" or fields[3] != 0:
        raise ValueError("ZIP local header does not match the index")
    name_size, extra_size = fields[-2:]
    raw_name = fetch_range(provider["url"], member["offset"]+30, name_size, provider.get("etag"))
    encoding = "utf-8" if fields[2] & 0x800 else "cp437"
    if raw_name.decode(encoding) != member["name"]:
        raise ValueError("ZIP member filename differs from frozen index")
    return member["offset"]+30+name_size+extra_size


def materialize_member(provider, member, destination, block_bytes=8*1024*1024):
    """Download a selected original shard, then verify ZIP CRC32 before use."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    start = member_data_offset(provider, member)
    size = member["bytes"]
    checksum, digest = 0, hashlib.sha256()
    with destination.open("wb") as stream:
        for position in range(0, size, block_bytes):
            chunk = fetch_range(provider["url"], start+position, min(block_bytes, size-position), provider.get("etag"))
            checksum = zlib.crc32(chunk, checksum)
            digest.update(chunk)
            stream.write(chunk)
    if checksum != member["crc32"] or destination.stat().st_size != size:
        raise ValueError("Source member CRC32/length verification failed")
    return {"member": member["name"], "bytes": size, "crc32": checksum,
            "sha256": digest.hexdigest(), "archive_etag": provider.get("etag")}


def verified_local_member(root, member):
    path = Path(root)/member["name"]
    if not path.is_file() or path.stat().st_size != member["bytes"]:
        raise ValueError("Local raw shard length differs from index")
    checksum, digest = 0, hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8*1024*1024), b""):
            checksum = zlib.crc32(chunk, checksum)
            digest.update(chunk)
    if checksum != member["crc32"]:
        raise ValueError("Local raw shard CRC32 differs from index")
    return path, {"member": member["name"], "bytes": member["bytes"],
                  "crc32": checksum, "sha256": digest.hexdigest()}
