# Versions and Reproducibility

There is a single `runtime/` directory. Its implementation SHA-256 is `1e7ddd2de8e54eb1456f834ffea71fb648e6bafe350336f704a61b8ee9c42a6e`, pinned by `implementation_sha256` in every recipe under `configs/recipes`, and the launcher verifies it before starting. The recipes put all four methods on this version. The launcher only organizes paths, checks, and `torchrun`; numerical arguments are taken from the actual training scripts.

Each training run starts from scratch in its own fresh `--output` directory. Native torch checkpoints are tied to their exact recipe schema and expert-parallel layout (EP8), and standalone evaluation verifies the matching schema before scoring. The full JSONL and TensorBoard records are the reference for a run's trajectory.

```bash
python3 tools/launch.py --method parcae_t2 --mode train --master-addr 127.0.0.1 \
  --manifest /path/manifest.json --tokenizer /path/tokenizer \
  --sources-root /path/sources --output /path/run --dry-run
```

`--dry-run` starts no accelerators and creates no output. `--verify-only` additionally checks the real inputs and the upstream Git commits or archive file SHAs, then exits. For a new data snapshot, run `bind_data` first. After changing a numerical recipe, explicitly create a new schema and keep the original experiment configuration.

This first release fixes hidden size 1536, sequence length 4096, seed 42, a constant 3e-4 learning rate, and native torch checkpoints. The launcher explicitly rejects recipes that disagree with these numerical constants, so editing the JSON alone cannot silently diverge from the real command. Extending the model or training rules requires updating argument construction, runtime checks, and the recipe identity together.
