"""Inspect committed snapshot counts on any mounted output filesystem."""
import argparse
import hashlib
import json
from pathlib import Path

from commits import Journal


def status(root, workers):
    root = Path(root)
    output = {"complete": False, "committed_tokens": {"train": 0, "val": 0, "test": 0}, "workers": []}
    for worker in range(workers):
        directory = root/("worker_%03d" % worker)
        state = Journal(directory/"state_commits").read()
        event = Journal(directory/"runtime_events").read()
        entry = {"worker": worker, "runtime": event, "counts": state["counts"] if state else None,
                 "complete": bool(state and state["complete"])}
        if state:
            entry["cursor"] = state["cursor"]
            for split, count in state["counts"].items():
                output["committed_tokens"][split] += count
        output["workers"].append(entry)
    manifest, marker = root/"manifest.json", root/"manifest.json.COMMITTED"
    if manifest.exists() and marker.exists():
        raw = manifest.read_bytes()
        expected = marker.read_text().strip()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError("Final snapshot commit checksum mismatch")
        result = json.loads(raw)
        if not result["complete"] or result["counts"] != output["committed_tokens"]:
            raise ValueError("Final manifest does not agree with committed worker counters")
        output.update(complete=True, manifest_sha256=expected)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--workers", type=int, default=4)
    arguments = parser.parse_args()
    print(json.dumps(status(arguments.output, arguments.workers), indent=2))
