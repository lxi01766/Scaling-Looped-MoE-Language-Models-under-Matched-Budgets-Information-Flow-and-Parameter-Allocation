# Code Layout and Entry Points

## Repository Contents

| Path | Purpose |
| --- | --- |
| `runtime/training/recurrent.py` | Native recurrent graphs for Baseline, Ours, Parcae, and SMELT: shared Core, input injection, cross-stage residual, and method-specific parameter handling |
| `runtime/training/train.py` | Registers this project's adaptations, then enters the pinned native Megatron/MindSpeed pretraining loop |
| `runtime/training/dataset.py` | Shared Dolma token stream, packing, global sample permutation, and val/test reading |
| `runtime/training/instrumentation.py` | Loss-free bias updates, training records, state fingerprints, native checkpoint saving, validation RNG protection, and checkpoint retention |
| `runtime/training/storage.py` | Full SHA read-back after native files are closed, per-rank/per-node manifests, and commit markers |
| `runtime/training/optimizer_compat.py` | Native Adam shard-indexing compatibility fix for mixed BF16/FP32 groups |
| `configs/recipes` | Train/test recipes for the four methods |
| `data_tools`, `tools/bind_data.py` | Public Dolma preparation, resumable production, manifest verification, and recipe binding |
| `evaluation`, `configs/eval/lambada.json` | Read-only LAMBADA scoring, model/data verification, caching, and result storage |
| `tests` | Regression tests for data, recurrence, logging, checkpoint storage, and LAMBADA behavior; not capability evaluations on other benchmarks |

Git holds code, configs, and public source locks. Raw training stdout, TensorBoard events, full metric shards, model weights, and data stay in their respective run/data directories and are not part of the repository.

## Training Call Chain

```text
tools/launch.sh
  -> tools/launch.py: validate recipe/schema, inputs, and parallel layout
  -> check that the runtime/ digest matches the recipe's implementation_sha256
  -> torchrun, 8 nodes × 16 processes
  -> training/train.py
  -> native Megatron/MindSpeed training, optimizer, validation, and checkpointing
```

The default setup uses 128 devices with micro-batch 2, global batch 2048, dense DP 128, expert DP 16, EP 8, and 8 gradient-accumulation steps, i.e. 8,388,608 training tokens per step. 23,842 steps give about 200B tokens; the learning rate warms up for 239 steps and then stays constant at 3e-4. Validation and checkpointing run every 250 steps with `eval_iters` 10. See [Architecture](architecture.md) for the four model structures and budgets.

The model forward pass and optimizer come from the pinned `runtime/`; the launch wrapper only handles paths and validation. Each run uses a fresh output directory; different data or numerical settings should use a newly bound recipe.

## Portable Training Launch

Prepare identical source code, manifest, tokenizer, and output paths on every machine, and set each machine's own `NODE_RANK` (0..7).

```bash
export NODE_RANK=0
export MASTER_ADDR=10.0.0.1
export MASTER_PORT=29500

bash tools/launch.sh --method loop_v3 --mode train \
  --recipe /shared/openloop/bound-recipes/loop_v3-train.json \
  --manifest /shared/openloop/dolma3/manifest.json \
  --tokenizer /shared/openloop/tokenizer \
  --sources-root /shared/openloop/sources \
  --output /shared/openloop/runs/loop-v3-200b
```

Swap `--method` and the matching recipe to run the other three methods. `--dry-run` only prints the command; `--verify-only` checks the real inputs and exits. `--mode test` runs a 40-step smoke check using the test recipe in a separate directory and must not be mixed with the formal 200B curves.

## LAMBADA Launch

```text
python -m evaluation.data: prepare only the pinned LAMBADA snapshot
  -> tools/evaluate_lambada.py: single node, 16 devices, read-only access to the chosen 10k/final checkpoint
  -> evaluation/run.py: only 0-shot lambada_openai/test is allowed
  -> native model forward, target-word log-likelihood, official PPL/accuracy
  -> immutable JSON / per-sample / response cache
  -> tools/lambada_report.py: CSV
```

`tools/lambada_batch.py` runs the 10k and final checkpoints of all four methods in sequence. LAMBADA uses the official 5,153-example test split; the training "validation" set is unrelated to this test split. See [Evaluation](evaluation.md) for data and scoring details and [Logging](logging.md) for log files and how to read them.
