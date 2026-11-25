import hashlib
import json
import os
import struct
import sys
import tempfile
import unittest
import zipfile
import shutil
import types
from pathlib import Path
from unittest.mock import patch

import numpy as np
import zstandard

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"data_tools"))
from commits import Journal, _wait_readback
from indexed import sha256_file
from range_archive import materialize_member
from prepare_cached_mix import prepare_worker, finalize


class CachedSnapshotTests(unittest.TestCase):
    def test_public_hub_route_preserves_local_mirror_token_stream(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            plan, files, tokenizer = self.fixture(root)
            plan.update(dataset='public-fixture',revision='frozen-fixture')
            for worker in range(2):
                prepare_worker(plan,files,tokenizer,root/'mirror-output',worker,local_root=root/'raw')
            calls = []
            def download(**kwargs):
                calls.append(kwargs)
                target = Path(kwargs['local_dir'])/kwargs['filename']
                target.parent.mkdir(parents=True,exist_ok=True)
                shutil.copy2(root/'raw'/kwargs['filename'],target)
                return str(target)
            with patch.dict(sys.modules,{'huggingface_hub':types.SimpleNamespace(hf_hub_download=download)}):
                for worker in range(2):
                    prepare_worker(plan,files,tokenizer,root/'hub-output',worker,
                        public_hub=True,hub_cache=root/'hub-cache')
            first,_ = finalize(plan,root/'mirror-output')
            second,_ = finalize(plan,root/'hub-output')
            for split in plan['budgets']:
                arrays = []
                for snapshot,directory in ((first,root/'mirror-output'),(second,root/'hub-output')):
                    arrays.append(np.concatenate([np.fromfile(str(directory/p['prefix'])+'.bin',dtype='<i4')
                        for p in snapshot['splits'][split]]))
                np.testing.assert_array_equal(*arrays)
            self.assertTrue(calls)
            self.assertTrue(all(x['repo_type']=='dataset' and x['revision']=='frozen-fixture' for x in calls))
    def test_delayed_fuse_visibility_is_retried_without_committing_bad_bytes(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/"state.json"
            expected = b"a complete immutable state"
            clock = [0.0]
            def sleep(seconds):
                clock[0] += seconds
            # The old six-attempt/4.2-second check would fail this case.
            responses = [b"truncated"]*8+[expected]
            with patch.object(Path, "read_bytes", side_effect=responses), \
                 patch("commits.time.monotonic", side_effect=lambda: clock[0]), \
                 patch("commits.time.sleep", side_effect=sleep):
                _wait_readback(path, expected)
            self.assertGreater(clock[0], 4.2)
            self.assertFalse(list(Path(temporary).glob("*.commit")))

    def test_permanent_bad_readback_never_publishes_a_marker(self):
        with tempfile.TemporaryDirectory() as temporary:
            clock = [0.0]
            def sleep(seconds):
                clock[0] += seconds
            with patch.object(Path, "read_bytes", return_value=b"bad"), \
                 patch("commits.time.monotonic", side_effect=lambda: clock[0]), \
                 patch("commits.time.sleep", side_effect=sleep):
                with self.assertRaisesRegex(OSError, "expected=.*observed="):
                    Journal(temporary).write({"tokens": 123})
            self.assertFalse(list(Path(temporary).glob("*.commit")))

    def test_journal_never_replaces_existing_paths(self):
        with tempfile.TemporaryDirectory() as temporary, patch("os.replace", side_effect=OSError("unsupported")):
            journal = Journal(temporary)
            journal.write({"step": 1})
            journal.write({"step": 2})
            self.assertEqual(Journal(temporary).read(), {"step": 2})
            # A truncated, uncommitted newer JSON must not shadow a good state.
            Path(temporary, "999999999999-partial.json").write_text("{")
            self.assertEqual(Journal(temporary).read(), {"step": 2})

    def test_committed_corruption_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            journal = Journal(temporary)
            path = journal.write({"tokens": 123})
            Path(path).write_text("{}")
            with self.assertRaises(ValueError):
                Journal(temporary).read()

    def test_concurrent_state_generation_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            first, second = Journal(temporary), Journal(temporary)
            first.write({"worker": "first"})
            second.write({"worker": "second"})
            with self.assertRaises(RuntimeError):
                Journal(temporary).read()

    def test_archive_member_crc_is_checked(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/"source.zip"
            content = zstandard.ZstdCompressor().compress(b'{"text":"hello"}\n')
            name = "data/test/shard.jsonl.zst"
            with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as archive:
                archive.writestr(name, content)
            with zipfile.ZipFile(path) as archive:
                item = archive.getinfo(name)
            record = {"name": name, "offset": item.header_offset, "compression": 0,
                      "bytes": item.file_size, "crc32": item.CRC}
            raw = path.read_bytes()
            with patch("range_archive.fetch_range", side_effect=lambda url, start, length, etag: raw[start:start+length]):
                result = materialize_member({"url": "not-used"}, record, Path(temporary)/"download.zst")
                self.assertEqual(result["sha256"], hashlib.sha256(content).hexdigest())
                with self.assertRaises(ValueError):
                    materialize_member({"url": "not-used"}, dict(record, crc32=0), Path(temporary)/"bad.zst")

    def fixture(self, root, workers=2):
        files = []
        compressor = zstandard.ZstdCompressor()
        for shard in range(4):
            name = "data/test-%04d/shard.jsonl.zst" % shard
            path = root/"raw"/name
            path.parent.mkdir(parents=True)
            data = b"".join((json.dumps({"text": "A reproducible public training fixture, shard %d example %d." % (shard, row)})+"\n").encode()
                              for row in range(8000))
            compressed = compressor.compress(data)
            path.write_bytes(compressed)
            import zlib
            files.append({"name": name, "bytes": len(compressed), "crc32": zlib.crc32(compressed), "compression": 0, "offset": 0})
        tokenizer = Path(os.environ["TEST_TOKENIZER_ROOT"]) if os.environ.get("TEST_TOKENIZER_ROOT") else root/"tokenizer"
        eod_id = 151643 if os.environ.get("TEST_TOKENIZER_ROOT") else 1
        if not tokenizer.exists():
            from tokenizers import Tokenizer, models, pre_tokenizers
            tokenizer.mkdir()
            tiny = Tokenizer(models.WordLevel({"[UNK]":0,"<|endoftext|>":1},unk_token="[UNK]"))
            tiny.pre_tokenizer = pre_tokenizers.Whitespace()
            tiny.save(str(tokenizer/"tokenizer.json"))
        plan = {"workers": workers, "seed": 1234, "tokenizer_json_sha256": sha256_file(tokenizer/"tokenizer.json"),
                "eod_token": "<|endoftext|>", "eod_token_id": eod_id,
                "budgets": {"train": 2000, "val": 80, "test": 80}, "shard_tokens": 200,
                "tokenizer_batch_size": 16}
        return plan, files, tokenizer

    def test_full_snapshot_and_exact_resume_after_failure(self):
        import prepare_cached_mix as module
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            plan, files, tokenizer = self.fixture(root)
            baseline = root/"baseline"
            for worker in range(2):
                prepare_worker(plan, files, tokenizer, baseline, worker, local_root=root/"raw")
            first, checksum = finalize(plan, baseline)
            self.assertEqual(first["counts"], plan["budgets"])
            self.assertEqual(checksum, finalize(plan, baseline)[1])
            interrupted = root/"interrupted"
            original = module.write_documents
            calls = [0]
            def fail_once(*args, **kwargs):
                calls[0] += 1
                if calls[0] == 3:
                    raise OSError("simulated interrupted storage")
                return original(*args, **kwargs)
            with patch.object(module, "write_documents", fail_once):
                with self.assertRaises(OSError):
                    prepare_worker(plan, files, tokenizer, interrupted, 0, local_root=root/"raw")
            with self.assertRaises(RuntimeError):
                finalize(plan, interrupted)
            for worker in range(2):
                prepare_worker(plan, files, tokenizer, interrupted, worker, local_root=root/"raw")
            resumed, _ = finalize(plan, interrupted)
            for split in plan["budgets"]:
                def tokens(snapshot, directory):
                    return np.concatenate([np.fromfile(str(directory/part["prefix"])+".bin", dtype="<i4")
                                           for part in snapshot["splits"][split]])
                np.testing.assert_array_equal(tokens(first, baseline), tokens(resumed, interrupted))
            self.assertTrue((interrupted/"manifest.json.COMMITTED").exists())
            with self.assertRaises(ValueError):
                finalize(dict(plan, seed=999), interrupted)


if __name__ == "__main__":
    unittest.main()
