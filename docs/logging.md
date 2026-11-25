# Logs, Metrics, and Checkpoint Files

## Output Directory

For a training run with `--output /shared/run`:

```text
/shared/run/
  configs/runtime_plan.json           effective numerical recipe and schema
  environment/node*.json              Python/package versions, upstream commits, node identity
  metrics/raw/formal-*/steps-*.jsonl   per-step records of formal training
  metrics/raw/test-*/...              records of the 40-step smoke check
  metrics/tensorboard/                 events published after being closed and verified
  checkpoints/iter_XXXXXXX/            native model, Adam, scheduler, and RNG state
  retention/removed-*.json             deletion receipts from the normal retention policy
```

Persistent files use `.COMMITTED` as the completion marker, and their SHA is verified on read. Uncommitted files are ignored by metric export and evaluation. TensorBoard events are first written locally on the node; during formal training the writer is closed every 10 steps and published as a new file, avoiding continuous appends on the shared filesystem.

## Log Sources

| Source | Main fields / purpose |
| --- | --- |
| `PUBLIC_METRICS` lines in stdout | step, tokens, lm_loss, grad_norm, LR, step_seconds, sample/window IDs, bias fingerprint/update count |
| `metrics/raw/*.jsonl` | Persistent copy of the same training records, with phase, attempt, and wall_time_unix; used to export and align trajectories |
| TensorBoard | Native training and validation CE/PPL, throughput/memory, and MoE statistics; the writer is the last global rank (rank 127 with 128 devices) |

## Exporting Training Loss

```bash
python3 tools/export_metrics.py --run /shared/run --output outputs/train.csv
```

By default only the `formal` phase is exported; for duplicate entries of the same step, the one with the latest `wall_time_unix` wins. `test` or `all` must be selected explicitly so that smoke-test steps are not counted toward the 200B budget. The exporter rejects corrupted committed shards and never overwrites an existing CSV.

## Validation vs. Test

Dolma validation runs every 250 steps on 10 global batches: 20,480 sequences of 4096 tokens, about 83.89M effective tokens. LM loss is the cross-entropy averaged over effective tokens and PPL = exp(loss); the native implementation guards this as exp(min(20, loss)). During eval/no_grad the model and biases are not updated, and the training RNG is protected.

At the end of training, upstream evaluates both the validation set and the test set, but the runtime may write both under the same `lm loss validation` tag. If the final step shows duplicate values, tell them apart using the stdout records marked `on validation set` and `on test set`; do not take the last point at that step as the validation value. The runtime keeps this upstream behavior, so keep track of the split when building PPL tables.

## LAMBADA Logs and CSV

The standalone evaluation uses its own `--output`. Full results are stored under a directory named by the protocol hash and include `lambada_openai/results*.json` with a commit marker, the immutable `responses/` cache, and per-sample outputs.

- `EVAL_MODEL_LOADED`: checkpoint, parameters, and router biases verified; `optimizer_loaded=false`.
- `EVAL_REQUEST_PROGRESS`: progress of target-word likelihood requests.
- `EVAL_TASK_COMPLETE`: the full task result is committed, including PPL, accuracy, standard errors, and `sample_len`.

```bash
python3 tools/lambada_report.py --root /shared/lambada/results --output outputs/lambada.csv
```

Smoke/full, checkpoint, and protocol identity are kept separate; full 5,153-example results are never merged with 2-example smoke runs. This PPL scores the final target word only, so its absolute value should not be compared directly with the token-averaged Dolma PPL.

Git stores the logging and export code. Actual stdout, events, and full JSONL stay in the run directory; private jobs, queues, images, and personal paths are never written into public configs.
