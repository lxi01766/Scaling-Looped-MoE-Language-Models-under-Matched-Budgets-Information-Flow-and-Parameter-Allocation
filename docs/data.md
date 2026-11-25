# Public Data Preparation

The source is [allenai/dolma3_mix-6T](https://huggingface.co/datasets/allenai/dolma3_mix-6T/tree/689a3ea2d8217e64d73a5058913fa43ad15e81aa); the pinned revision and the Qwen3 tokenizer lock are in `configs/data`. The int32 output for 201B train + 100M val + 100M test tokens is about 804.8 GB, plus space for the raw cache and temporary processing files.

```bash
python3 -m pip install -r requirements-data.txt
python3 tools/fetch_tokenizer.py --output /shared/openloop/tokenizer
python3 tools/materialize_index.py --output /shared/openloop/source-index.json
```

Run workers 0, 1, 2, and 3 on CPU machines, all writing to the same output directory:

```bash
python3 data_tools/prepare_cached_mix.py \
  --plan configs/data/dolma3_mix_201b.json --index /shared/openloop/source-index.json \
  --public-hub --hub-cache /shared/openloop/raw-cache \
  --tokenizer /shared/openloop/tokenizer --output /shared/openloop/dolma3 --worker 0
```

Hub mode downloads raw shards on demand at the pinned dataset revision and still checks size and CRC; it does not depend on internal services or ZIP offsets. If you already have a public raw mirror, use `--local-root`; for your own ZIP cache, use `--provider` to supply URLs/ETags, with the configuration kept by the operator. The download cache is kept by default.

After all four workers finish, finalize the snapshot and bind it into the recipes:

```bash
python3 data_tools/prepare_cached_mix.py \
  --plan configs/data/dolma3_mix_201b.json --index /shared/openloop/source-index.json \
  --tokenizer /shared/openloop/tokenizer --output /shared/openloop/dolma3 --finalize
python3 data_tools/snapshot_status.py --output /shared/openloop/dolma3 --workers 4
python3 tools/bind_data.py --manifest /shared/openloop/dolma3/manifest.json \
  --output /shared/openloop/bound-recipes
```

Data is ready only when a complete manifest and a matching `COMMITTED` marker are present. All four methods use the same set of bound recipes.

## Determinism Scope

- Raw shard names are sorted by SHA with seed 20261105 and split into 4 disjoint inventories.
- The first 8 bytes of the SHA of the raw UTF-8 text, mod 1000, assign the split: 0 → val, 1 → test, everything else → train. Identical texts always land in the same split.
- Text is used exactly as published; deletion spans in the metadata are not re-applied. Whitespace-only documents are dropped; other short documents are kept.
- Exact deduplication of selected documents is local to each worker; no additional global exact or fuzzy deduplication is guaranteed.
- All counts include EOD. The last selected document may be truncated to fit the remaining quota and keeps its EOD.
- Resumption uses only fully committed state and hashes; orphaned uncommitted files do not count toward the budget.
- The actual per-source token composition is recorded; it is not claimed to exactly match the publisher's full-collection proportions.

The compressed inventory keeps the original public shard names, sizes, CRCs, and optional ZIP offsets; its decompressed SHA-256 is `8504d723e6d0116f80f6befdafe97f69f0c90b06c8b66cc4da982419009f1a2e`.

New chunk UUIDs and timestamps change the manifest's byte hash. The binding tool explicitly creates a new recipe identity and never silently treats a new snapshot as the one used for the original runs. The manifest of the original runs has SHA-256 `99d8a574ca46d7d7cb15eb03e9a06ae7d8371a237a74a07edfe3a49748680f6f`; resuming those runs requires keeping that manifest.
