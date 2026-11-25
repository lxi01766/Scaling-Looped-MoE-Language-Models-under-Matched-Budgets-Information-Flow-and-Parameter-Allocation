# Training Details

Shared recipe: 128 devices, micro-batch 2, global batch 2048, EP 8, TP = PP = CP = ETP = 1, dense DP 128, expert DP 16, 8 accumulation steps, seed 42, sequence length 4096. Each step consumes 8,388,608 tokens, so 23,842 steps give 200,001,191,936 tokens. The learning rate warms up for 239 steps and then stays constant at 3e-4. AdamW uses betas 0.9/0.95, eps 1e-8, weight decay 0.1, and gradient clipping 1. Matrices are BF16; main weights, Adam state, and accumulated gradients are FP32.

## Loss-Free Load Balancing

Each physical router has a persistent FP32 bias initialized to 0. Top-8 experts are selected from the FP32 sigmoid score plus bias, and the selected experts are weighted by the renormalized original scores without the bias. Auxiliary and z-loss balancing are 0, and dispatch is dropless. A shared Core merges the real counts from both passes, and each physical router's bias is updated once after every successful optimizer update with gamma 1e-3; skipped steps do not update the bias.

The on-device counters are non-persistent INT32 and are checked both after the BF16 wrapper and at the reduction entry. In the current setup, the worst case per expert is 8,388,608 per logical visit and 16,777,216 for both passes combined, below the INT32 limit; recompute this if you change the batch, sequence length, number of iterations, or grouping.

## Data and Validation

The data consist of a 201B-token training inventory, a 100M-token val split, and a 100M-token test split, assigned by text SHA. Packing is continuous with EOD tokens, without resetting attention or positions at document boundaries, without masking the EOD loss, and without a chat template; labels are shifted right by one.

Training uses a fixed global uint32 permutation with seed 42, whose SHA is verified after it is rebuilt on each node. Val uses seed 43 and test uses seed 44. Every 250 steps, 10 global batches are evaluated: 20,480 sequences and 83,886,080 loss tokens. Indexing modulo the split size makes every evaluation reuse the same fixed subset.

Eval/no_grad never updates parameters or biases. Val loss is the total cross-entropy summed across DP ranks divided by the number of effective tokens; PPL keeps the upstream exp(min(20, loss)). Python/NumPy, CPU/device, and model-parallel RNG states are restored around each evaluation. Changing the global batch size changes the size of the validation subset; strict comparisons should use the same global batch size and `eval_iters`, or re-evaluate the same subset. Evaluation on the full 100M split and per-source statistics are not wired in automatically.

## Metrics

Immutable JSONL records store phase, attempt, step, tokens, loss, grad, LR, sample/window IDs, and bias/load information. Native TensorBoard writes events locally on the node; the writer is closed and a new verified file is published every step in test mode and every 10 steps in formal training, avoiding appends on the shared filesystem. The writer is the last global rank.

Export the formal curves with `python3 tools/export_metrics.py --run /path/run --output outputs/train.csv`. Only fully committed shards are read, and for exact duplicate steps the latest timestamp wins. Smoke-test curves must be selected explicitly with `--phase test` and are never counted toward the formal training budget. See [Logging](logging.md) for details.

## Complete Checkpoints

Checkpoints use the native torch format and contain the model, FP32 main weights and Adam state, scheduler, RNG, consumed samples, and the configuration identity. A sequential file-like `torch.save` writes directly to persistent storage while computing byte counts and SHA, and the file is fully read back and verified after closing; there is no need to stage the ~100 GB state locally.

Each step has its own directory, and fully committed directories are never overwritten; an incomplete directory is moved aside to an `uncommitted` location before retrying. Once the per-rank file manifests, the 8 node manifests, and the 128 rank state fingerprints are all present, `PUBLIC.COMPLETED.json` and `COMMITTED` are published so standalone evaluation only reads verified checkpoints.

Checkpoints are saved every 250 steps, keeping the latest 3, a milestone every 10,000 steps, and the final one. Each experiment uses its own output directory.

## Native Adam Compatibility

Megatron Core 0.12.1 first builds the index from the grad buffer and then moves the native FP32 shards within each group ahead of the BF16 master. For Ours and Parcae, the final index is rebuilt after model construction, checking object identity, groups, coverage, and ranges. `corrected_entries=0` is valid when a rank has no mixed shards to reorder.
