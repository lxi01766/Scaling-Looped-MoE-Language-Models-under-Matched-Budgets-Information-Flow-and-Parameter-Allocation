# LAMBADA and Training Validation

The repository keeps two evaluation paths: the Dolma validation loss/PPL computed during training, and a standalone LAMBADA-OpenAI evaluation. The former multi-task suite, arbitrary task selection, multiple-choice reports, and long-form generation scoring have been removed.

## The Two PPL Definitions

| Path | Data and scope | Output |
| --- | --- | --- |
| Training validation | Separate Dolma 3 Mix val split; fixed set of about 83.89M effective tokens | Token-averaged cross-entropy and PPL = exp(loss) |
| Standalone LAMBADA | EleutherAI/lambada_openai, `default` config, test split, 5,153 examples, 0-shot | Target-word PPL, accuracy, their standard errors, per-sample records |

The final LAMBADA word may span several tokens: its token log-probabilities are summed first, and the result is then aggregated across examples. This uses a different statistical unit from the token-averaged PPL over running text, so each metric should only be compared under its own protocol. A full LAMBADA result must cover all 5,153 examples; a smoke run uses only 2 and is never an official score.

LAMBADA uses the previously pinned official lm-evaluation-harness commit only for the task definition, tokenization boundaries, and statistics; the public entry point accepts only the single-task protocol defined in `configs/eval/lambada.json`. The model still runs through the native Megatron/MindSpeed forward pass, which supports all four architectures; a generic HF Qwen3 forward cannot replace the recurrent graph.

0-shot means no examples are added to the prompt; it does not mean the pretraining text has been audited for overlap with the benchmark. This repository makes no benchmark-level decontamination claim.

## Preparing LAMBADA Data Only

```bash
python -m pip install -r requirements-eval.txt
export HF_HOME=/local/lambada-hf-cache
python -m evaluation.data --output /shared/lambada/data-lock.json
```

The preparer resolves only the LAMBADA repository revision, saves an Arrow snapshot, and verifies content, order, byte counts, and SHA. Copy the lock file, `.COMMITTED`, and `lambada-datasets/` together to the evaluation node. From then on you can run offline with `HF_HUB_OFFLINE=1` and `HF_DATASETS_OFFLINE=1`.

An existing multi-task data-lock from earlier runs can also be reused: the runner selects only the LAMBADA repository and snapshot and loads nothing else. The data directory name follows the relative path recorded in the lock, so older snapshots need not be renamed. Corpora and model weights are not stored in Git.

## Evaluating a Single Checkpoint

```bash
python tools/evaluate_lambada.py \
  --recipe /shared/openloop/bound-recipes/loop_v3-train.json \
  --experiment /shared/runs/loop_v3/formal --step 10000 \
  --sources-root /shared/sources --tokenizer /shared/tokenizer \
  --output /shared/lambada/loop-step10000 \
  --data-lock /shared/lambada/data-lock.json --smoke
```

Drop `--smoke` to run all 5,153 examples. The only allowed targets are step 10000 and the final step defined by the recipe (23842). The final checkpoint must be fully committed; an intermediate "latest" checkpoint is never used in its place. Always pass the data-bound recipe that the checkpoint was trained with.

- `--dry-run`: print the command without touching accelerators or creating output.
- `--native-smoke`: only verify loading of the real weights, repeated/causal-prefix forward passes, and an 8-token diagnostic; needs no LAMBADA data and produces no capability score.
- `--smoke`: real model forward on 2 LAMBADA examples, explicitly labeled as smoke.

Evaluation runs on a single node with 16 accelerators, EP 8, and TP/PP/CP/ETP all 1. It reads the 8 native model shards and requires matching full SHAs, strict model keys, parameter samples, and FP32 router-bias fingerprints. Only the number of data-parallel replicas is reduced; Adam state is not loaded, no training DDP is created, and parameters/biases are never updated. Full prefixes are recomputed; no KV-cache optimization is enabled.

## 10k/Final Checkpoints for All Four Methods and Result Export

```bash
python tools/lambada_batch.py --experiments configs/eval/experiments.example.json \
  --output /shared/lambada/results --sources-root /shared/sources \
  --tokenizer /shared/tokenizer --data-lock /shared/lambada/data-lock.json \
  --allow-pending
python tools/lambada_report.py --root /shared/lambada/results --output outputs/lambada.csv
```

First replace the experiment/recipe paths in the example file with your real paths. Final checkpoints that do not exist yet are recorded in `pending-checkpoints.json`; `--allow-pending` lets the available checkpoints run first. The report exports LAMBADA only, with columns for method, step, training tokens, PPL, accuracy, standard errors, sample count, split, smoke/full, checkpoint, and protocol identity. Results of other tasks found in older directories are skipped.

Results and the response cache use closed files, full SHAs, and commit markers. A restart reuses committed responses/results and recomputes uncommitted fragments. Different weights, data, tokenizer, protocol, adapter, and smoke/full runs are isolated from each other. The streamlined protocol and adapter have new identities, so the current entry point creates a fresh cache namespace and never reuses one from the earlier multi-task harness. The frozen code package of a job that is already running is not hot-updated from the local repository.

## Reported Results

The PPL numbers in [`results/`](../results/README.md) come from the completed runs of the four methods. The recipes in `configs/recipes` and the code in `runtime/` are the cleaned public release of that code; the public wrapper has not been rerun end-to-end to regenerate the table.

## Tests

```bash
python -m unittest discover -s tests -v
python tests/integration_lambada.py
```

The integration check uses the pinned official LAMBADA template, real Parquet/Arrow data, and an analytic probability model to test target-word scoring and the rejection of corrupted snapshots; it does not run on accelerators. See [Training](training.md) and [Logging](logging.md) for the training validation flow, logs, and resumption.
