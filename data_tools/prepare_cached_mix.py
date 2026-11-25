"""Prepare an exact-budget, reproducible public-text snapshot from cached shards.

No training framework or organization-specific network dependency is imported.
An HTTPS ZIP provider or a local copy of the public raw shards can be supplied.
Dolma 3's published text is consumed as-is; metadata/schema variations are not
passed through the Hugging Face Arrow dataset loader.
"""
import argparse
import collections
import hashlib
import io
import json
import os
import sqlite3
import tempfile
import time
import uuid
from pathlib import Path

import numpy as np

from commits import Journal, immutable_json
from indexed import write_documents, read_index, sha256_file
from range_archive import materialize_member, verified_local_member


def split_of(digest):
    bucket = int.from_bytes(digest[:8], "big") % 1000
    return "val" if bucket == 0 else "test" if bucket == 1 else "train"


def source_group(name):
    # The frozen public path is stable even where per-document source is null,
    # a URL, or a differently named alias. Keep both broad and full path labels.
    return name.split("/")[1].split("-")[0]


def per_worker_quotas(plan, worker):
    total = plan["workers"]
    return {key: amount//total + (worker < amount % total) for key, amount in plan["budgets"].items()}


def ordered_members(index, seed, worker, workers):
    members = [x for x in index if x["name"].endswith(".jsonl.zst")]
    members.sort(key=lambda x: hashlib.sha256((str(seed)+"\n"+x["name"]).encode()).digest())
    return members[worker::workers]


def text_batches(path, skip_rows, batch_size):
    import zstandard
    batch = []
    last_row = skip_rows
    with path.open("rb") as compressed, zstandard.ZstdDecompressor().stream_reader(compressed) as reader:
        with io.TextIOWrapper(reader, encoding="utf-8") as stream:
            for row, line in enumerate(stream, 1):
                if row <= skip_rows:
                    continue
                record = json.loads(line)
                text = record.get("text")
                if not isinstance(text, str):
                    raise ValueError("A raw record has no string text field")
                batch.append((row, text))
                last_row = row
                if len(batch) >= batch_size:
                    yield batch
                    batch = []
            if batch:
                yield batch


def prepare_worker(plan, index, tokenizer_root, output_root, worker, provider=None,
                   local_root=None, public_hub=False, hub_cache=None):
    from tokenizers import Tokenizer
    if not 0 <= worker < plan["workers"]:
        raise ValueError("Worker index outside frozen plan")
    tokenizer_file = Path(tokenizer_root)/"tokenizer.json"
    if sha256_file(tokenizer_file) != plan["tokenizer_json_sha256"]:
        raise ValueError("Tokenizer differs from frozen plan")
    tokenizer = Tokenizer.from_file(str(tokenizer_file))
    eos = tokenizer.token_to_id(plan["eod_token"])
    if eos != plan["eod_token_id"]:
        raise ValueError("Unexpected EOD ID")
    root = Path(output_root)
    directory = root/("worker_%03d" % worker)
    directory.mkdir(parents=True, exist_ok=True)
    journal = Journal(directory/"state_commits")
    fingerprint = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    state = journal.read()
    if state is None:
        state = {"plan_sha256": fingerprint, "worker": worker, "complete": False,
                 "cursor": {"member": 0, "row": 0}, "counts": {k: 0 for k in plan["budgets"]},
                 "source_tokens": {}, "chunks": [], "source_receipts": [],
                 "duplicates_skipped": 0, "empty_skipped": 0}
    if state["plan_sha256"] != fingerprint or state["worker"] != worker:
        raise ValueError("Resume plan or worker assignment differs")
    if state["complete"]:
        return state
    quotas = per_worker_quotas(plan, worker)
    members = ordered_members(index, plan["seed"], worker, plan["workers"])
    scratch = Path(tempfile.mkdtemp(prefix="public-snapshot-%03d-" % worker))
    database = sqlite3.connect(str(scratch/"seen.sqlite"))
    database.execute("PRAGMA journal_mode=OFF")
    database.execute("PRAGMA synchronous=OFF")
    database.execute("CREATE TABLE seen (digest BLOB PRIMARY KEY) WITHOUT ROWID")
    # Only committed hashes enter a restarted worker's deduplication state.
    for chunk in state["chunks"]:
        with (root/chunk["hashes"]).open("rb") as stream:
            while True:
                raw = stream.read(32*10000)
                if not raw:
                    break
                if len(raw) % 32:
                    raise ValueError("Committed hash stream is truncated")
                database.executemany("INSERT OR IGNORE INTO seen VALUES (?)", [(raw[i:i+32],) for i in range(0,len(raw),32)])
        for info in chunk["parts"].values():
            read_index(root/info["prefix"])
    database.commit()
    buffers = {k: [] for k in quotas}
    pending = {k: 0 for k in quotas}
    pending_sources = collections.Counter()
    pending_hashes = []
    cursor = dict(state["cursor"])

    def full():
        return all(state["counts"][key]+pending[key] == quotas[key] for key in quotas)

    def flush():
        if pending_hashes:
            identifier = "%06d-%s" % (len(state["chunks"]), uuid.uuid4().hex[:12])
            parts = {}
            for split, docs in buffers.items():
                if not docs:
                    continue
                prefix = directory/(split+"_"+identifier)
                info = write_documents(prefix, docs)
                info["prefix"] = str(prefix.relative_to(root))
                parts[split] = info
                state["counts"][split] += info["tokens"]
            hashes = directory/("hashes_"+identifier+".bin")
            with hashes.open("xb") as stream:
                stream.write(b"".join(pending_hashes))
            state["chunks"].append({"parts": parts, "hashes": str(hashes.relative_to(root)),
                                    "cursor": dict(cursor)})
            for key, count in pending_sources.items():
                state["source_tokens"][key] = state["source_tokens"].get(key, 0)+count
        state["cursor"] = dict(cursor)
        state["updated_unix"] = time.time()
        journal.write(state)
        database.commit()
        for key in buffers:
            buffers[key].clear()
            pending[key] = 0
        pending_hashes.clear()
        pending_sources.clear()
        print(json.dumps({"worker": worker, "counts": state["counts"], "cursor": cursor,
                          "complete": state["complete"]}), flush=True)

    try:
        for ordinal, member in enumerate(members):
            if ordinal < state["cursor"]["member"]:
                continue
            if full():
                break
            local = scratch/"source.jsonl.zst"
            if public_hub:
                from huggingface_hub import hf_hub_download
                cache = Path(hub_cache) if hub_cache else root/'.source-cache'
                hf_hub_download(repo_id=plan['dataset'], repo_type='dataset',
                    revision=plan['revision'], filename=member['name'], local_dir=str(cache))
                local, receipt = verified_local_member(cache, member)
            elif local_root:
                local, receipt = verified_local_member(local_root, member)
            else:
                receipt = materialize_member(provider, member, local)
            receipt["ordinal"] = ordinal
            state["source_receipts"].append(receipt)
            skip = state["cursor"]["row"] if ordinal == state["cursor"]["member"] else 0
            group = source_group(member["name"])
            for batch in text_batches(local, skip, plan["tokenizer_batch_size"]):
                selected = []
                for row, text in batch:
                    digest = hashlib.sha256(text.encode("utf-8")).digest()
                    split = split_of(digest)
                    if not text.strip():
                        state["empty_skipped"] += 1
                        continue
                    if state["counts"][split]+pending[split] == quotas[split]:
                        continue
                    if not database.execute("INSERT OR IGNORE INTO seen VALUES (?)", (digest,)).rowcount:
                        state["duplicates_skipped"] += 1
                        continue
                    selected.append((row, text, digest, split))
                encoded = tokenizer.encode_batch([x[1] for x in selected], add_special_tokens=False) if selected else []
                for (row, text, digest, split), encoding in zip(selected, encoded):
                    remaining = quotas[split]-state["counts"][split]-pending[split]
                    if remaining < 1:
                        continue
                    tokens = encoding.ids[:remaining-1]+[eos]
                    buffers[split].append(tokens)
                    pending[split] += len(tokens)
                    pending_sources[split+"/"+group] += len(tokens)
                    pending_hashes.append(digest)
                cursor = {"member": ordinal, "row": batch[-1][0]}
                if max(pending.values()) >= plan["shard_tokens"] or full():
                    flush()
                if full():
                    break
            if not full():
                cursor = {"member": ordinal+1, "row": 0}
            flush()
            if not local_root and not public_hub:
                local.unlink()
            if full():
                break
        if not full():
            raise ValueError("Assigned raw shard inventory exhausted before token quotas")
        state["complete"] = True
        flush()
        return state
    except Exception as exc:
        try:
            errors = Journal(directory/"error_events")
            errors.read()
            errors.write({"error": repr(exc), "last_in_memory_cursor": state["cursor"],
                          "time": time.time()})
        except Exception as status_error:
            print(json.dumps({"worker": worker, "original_error": repr(exc),
                              "additional_status_error": repr(status_error)}), flush=True)
        raise
    finally:
        database.close()


def finalize(plan, output_root):
    root = Path(output_root)
    states = []
    fingerprint = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    for worker in range(plan["workers"]):
        state = Journal(root/("worker_%03d" % worker)/"state_commits").read()
        if not state or not state["complete"]:
            raise RuntimeError("Worker %d has not committed completion" % worker)
        if state["plan_sha256"] != fingerprint or state["worker"] != worker:
            raise ValueError("Finalization cannot mix plans or worker assignments")
        states.append(state)
    counts = {key: sum(s["counts"][key] for s in states) for key in plan["budgets"]}
    if counts != plan["budgets"]:
        raise ValueError("Final token counts differ from the plan")
    parts = {key: [] for key in counts}
    sources = collections.Counter()
    for state in states:
        sources.update(state["source_tokens"])
        for chunk in state["chunks"]:
            for split, part in chunk["parts"].items():
                read_index(root/part["prefix"])
                parts[split].append(part)
    result = {"complete": True, "plan": plan, "counts": counts, "splits": parts,
              "source_tokens": dict(sources), "workers": states}
    checksum = immutable_json(root/"manifest.json", result)
    return result, checksum


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", required=True)
    parser.add_argument("--index", required=True)
    parser.add_argument("--provider", help="Optional HTTPS ZIP mirror URL, ETag and length metadata")
    parser.add_argument("--local-root", help="Alternative: public raw files already downloaded locally")
    parser.add_argument("--public-hub", action="store_true", help="Download original shards on demand from the pinned public dataset")
    parser.add_argument("--hub-cache", help="Public raw-file cache directory; downloaded files are retained")
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--finalize", action="store_true")
    args = parser.parse_args()
    plan = json.loads(Path(args.plan).read_text())
    if sha256_file(args.index) != plan["index_sha256"]:
        raise ValueError("Raw shard index differs from the frozen plan")
    index = json.loads(Path(args.index).read_text())
    if args.finalize:
        result, checksum = finalize(plan, args.output)
        print(json.dumps({"complete": True, "counts": result["counts"], "manifest_sha256": checksum}), flush=True)
        return
    if sum((bool(args.provider), bool(args.local_root), args.public_hub)) != 1:
        raise ValueError("Select exactly one of --public-hub, --provider or --local-root")
    provider = json.loads(Path(args.provider).read_text()) if args.provider else None
    prepare_worker(plan, index, args.tokenizer, args.output, args.worker, provider,
                   args.local_root, args.public_hub, args.hub_cache)


if __name__ == "__main__":
    main()
