# Scaling Looped MoE Language Models under Matched Budgets: Information Flow and Parameter Allocation

<p align="center">
  <img src="assets/main_results.png" alt="Main results and comparison with existing looped models" width="95%">
</p>

## About this Codebase

This repository is the open-source training and evaluation codebase for the **public-data comparison of looped MoE language models** in our paper (**Section 5.3, Figure 1b, Table 3, and Appendix B**). It provides end-to-end recipes to train and evaluate four budget-matched Qwen3-style GQA-MoE configurations from scratch on the same **200B-token Dolma 3 Mix** stream:

| Paper name | Description | `--method` |
| --- | --- | --- |
| Baseline | Non-recurrent 15-block reference | `baseline` |
| **Ours** | Gated fusion + cross-stage residual + expert-pool expansion | `loop_v3` |
| Parcae | Parcae-style recurrence adapted to the common backbone | `parcae_t2` |
| SMELT | SMELT-style recurrence adapted to the common backbone | `smelt_b` |

The repository includes public data preparation, distributed training, and Dolma validation / LAMBADA evaluation, built on pinned public versions of **Megatron-LM, MindSpeed, and MindSpeed-LLM**.

[Architecture](docs/architecture.md) · [Training details](docs/training.md) · [Evaluation details](docs/evaluation.md)

## Installation

Reported runs used the following software stack (also pinned in [sources.lock.json](sources.lock.json)):

| Component | Version |
|---|---|
| Python | 3.11 |
| CANN toolkit (with NNAL/ATB) | 9.1 |
| PyTorch | 2.7.1 |
| NumPy | 1.26.0 |
| Megatron-LM, MindSpeed, MindSpeed-LLM | commits in `sources.lock.json` |

With a matching runtime prepared, fetch the pinned upstream sources and install the Python dependencies from the repository root:

```bash
python3 tools/fetch_sources.py
bash tools/install_env.sh
```

Upstream commits are pinned in [sources.lock.json](sources.lock.json). Prepare the same sources and environment on every node. The supplied training launcher supports **8 nodes × 16 devices (128 devices)** with **EP = 8** and **TP = PP = CP = expert TP = 1**. Independent evaluation uses one 16-device node. Other layouts have not been validated in this release.

## Usage

### Training

#### Preparing Data

We use [Dolma 3 Mix](https://huggingface.co/datasets/allenai/dolma3_mix-6T/tree/689a3ea2d8217e64d73a5058913fa43ad15e81aa) with the pinned [Qwen3 Base tokenizer](configs/data/tokenizer.lock.json). Only tokenizer artifacts are downloaded from Qwen; model weights are initialized from scratch.

```bash
python3 -m pip install -r requirements-data.txt
python3 tools/fetch_tokenizer.py --output /shared/openloop/tokenizer
python3 tools/materialize_index.py --output /shared/openloop/source-index.json
```

Follow [data preparation](docs/data.md) to run preprocessing workers `0`–`3` and finalize their manifest. The plan prepares **201B training tokens** including reserve capacity, plus separate **100M-token validation and test inventories**. Int32 outputs occupy approximately **805 GB**, before raw-cache and temporary storage. Text hashes determine document splits; the manifest records the selected sources and actual token counts.

Once preprocessing is complete, bind all four configurations to the same snapshot:

```bash
python3 tools/bind_data.py --manifest /shared/openloop/dolma3/manifest.json \
  --output /shared/openloop/bound-recipes
```

#### Launching Training

Use shared paths on all eight nodes. Set `NODE_RANK` to the current node's rank (`0`–`7`) and `MASTER_ADDR` to the address of node 0:

```bash
export NODE_RANK=0
export MASTER_ADDR=10.0.0.1
export MASTER_PORT=29500

# Optional 40-step smoke check on every node.
bash tools/launch.sh --method loop_v3 --mode test \
  --recipe /shared/openloop/bound-recipes/loop_v3-test.json \
  --manifest /shared/openloop/dolma3/manifest.json \
  --tokenizer /shared/openloop/tokenizer --sources-root "$PWD/third_party" \
  --output /shared/openloop/runs/loop-v3-test

# Train for 200B tokens in a separate output directory.
bash tools/launch.sh --method loop_v3 --mode train \
  --recipe /shared/openloop/bound-recipes/loop_v3-train.json \
  --manifest /shared/openloop/dolma3/manifest.json \
  --tokenizer /shared/openloop/tokenizer --sources-root "$PWD/third_party" \
  --output /shared/openloop/runs/loop-v3-200b
```

Choose `baseline`, `loop_v3`, `parcae_t2`, or `smelt_b` with its matching recipe. Test mode runs a 40-step smoke check. Use `--dry-run` to inspect the launch command or `--verify-only` to check input and source identities before training.

The common training recipe is:

| Setting | Value |
| --- | --- |
| Budget | 23,842 steps; 200,001,191,936 tokens |
| Sequence length | 4,096 |
| Global / micro batch size | 2,048 / 2 sequences; 8 accumulation steps |
| Optimizer | AdamW; betas (0.9, 0.95), epsilon 1e-8 |
| Model learning rate | 239 warmup steps to 3e-4, then constant |
| Weight decay / gradient clipping | 0.1 / 1.0 |
| Precision | BF16 model computation; FP32 main weights, optimizer states, and gradient accumulation |
| Initialization | Normal std 0.02; residual output std scaled by physical depth |
| MoE balancing | Auxiliary-loss-free expert-bias updates, rate 1e-3 |
| Validation / saving | Every 250 steps; 10 validation iterations |
| Seed | 42 |

The expert-bias update rate is separate from the model learning rate. Method-specific initialization and weight-decay groups are described in [architecture](docs/architecture.md) and [training](docs/training.md).

#### Logging and Checkpoints

Training writes JSONL and TensorBoard records for loss, validation PPL, gradients, learning rate, throughput, and routing statistics, and saves checkpoints every 250 steps (retaining the latest three, every 10,000-step milestone, and the final checkpoint for evaluation). See [logging and metric export](docs/logging.md) for file locations and CSV export, and [version identity](docs/reproducibility.md) for matching recipes, data, and checkpoints.

### Evaluation

The standalone evaluation path supports **LAMBADA-OpenAI**, with **5,153 test examples and zero-shot scoring**. Dolma validation runs as part of training.

Install evaluation dependencies in the evaluation environment and prepare the dataset:

```bash
python3 -m pip install -r requirements-eval.txt
python3 -m evaluation.data --output /shared/openloop/lambada/data-lock.json
```

Evaluate a local checkpoint on one 16-device node:

```bash
python3 tools/evaluate_lambada.py \
  --recipe /shared/openloop/bound-recipes/loop_v3-train.json \
  --experiment /shared/openloop/runs/loop-v3-200b --step 10000 \
  --sources-root "$PWD/third_party" --tokenizer /shared/openloop/tokenizer \
  --data-lock /shared/openloop/lambada/data-lock.json \
  --output /shared/openloop/evaluation/loop-v3-step10000 --smoke
```

Remove `--smoke` to score all 5,153 examples. Use `--step 23842` and a separate output directory for the final checkpoint. Evaluation is read-only and retains the model's recurrent forward graph. Always pass the bound recipe that the checkpoint was trained with.

For all four models at both checkpoints, follow [batch evaluation and report export](docs/evaluation.md).

## Model Configurations

All configurations use hidden size **1,536**, head dimension **128**, pre-RMSNorm, Q/K normalization, RoPE, SwiGLU experts, and **Top-8 routing** at each block visit. The vocabulary has **151,936** entries; input embeddings and the output head are untied. Every block uses MoE, with no shared experts and zero attention/hidden dropout.

Layouts follow `Prelude + Core × passes + Coda`. Shared weights are stored once and reused on each Core pass.

| Model | Layout | Physical blocks / visits | Experts per block | Expert width | Q / KV heads |
| --- | --- | ---: | ---: | ---: | ---: |
| Baseline | 15 independent blocks | 15 / 15 | 128 | 768 | 16 / 8 |
| Ours | 2 + 4 × 2 + 5 | 11 / 15 | 176 | 768 | 16 / 8 |
| Parcae | 2 + 4 × 2 + 5 | 11 / 15 | 176 | 768 | 16 / 8 |
| SMELT | 4 + 8 × 2 + 4 | 16 / 24 | 192 | 480 | 10 / 5 |

Parcae uses a random initial state, coupled feedback, input injection, and an output projection, with two passes and full backpropagation. It has no cross-stage residual connection. SMELT repeats the middle eight blocks twice and scales Core attention/MoE residual updates by `1/2`; its head dimension stays at 128. These are adaptations to our common backbone rather than the original papers' full training configurations; see [architecture](docs/architecture.md).

### Parameters and Compute

| Model | Total parameters | Approx. active scale (B) | Forward GFLOPs / token |
| --- | ---: | ---: | ---: |
| Baseline | 7,406,078,208 | 0.80 | 1.856827392 |
| Ours | 7,427,329,280 | 0.81 | 1.863757824 |
| Parcae | 7,429,687,040 | 0.81 | 1.873195008 |
| SMELT | 7,360,665,088 | 0.81 | 1.865084928 |

Total parameters include embeddings and the output head, counting shared weights once. Active scales count each unrolled visit to shared weights, include the output head, and exclude the input embedding. FLOPs are analytical forward estimates at sequence length 4,096, with multiply-add counted as two FLOPs; they exclude elementwise operations, communication, optimizer work, and recomputation. The configurations have closely matched parameter and compute budgets.

Recalculate the budgets with:

```bash
python3 tools/model_budget.py
```

## Results

This table corresponds to Table 3 of the paper. All models use the same processed data snapshot, tokenizer, training-token order, and training budget. Lower PPL is better; bold marks the lowest value in each column.

| Model | Dolma Val PPL @ 83.89B | Dolma Val PPL @ 200B | LAMBADA PPL @ 83.89B | LAMBADA PPL @ 200B |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 9.3692 | 8.4948 | 8.8334 | 6.7623 |
| Ours | **9.1839** | **8.3109** | **8.0987** | **6.2286** |
| Parcae | 9.2175 | 8.3596 | 8.2774 | 6.6870 |
| SMELT | 9.2050 | 8.3567 | 8.3895 | 6.4837 |

The columns correspond to steps **10,000** (83,886,080,000 tokens) and **23,842** (200,001,191,936 tokens). Dolma validation PPL is `exp(validation loss)` on a fixed 83,886,080-token held-out subset. LAMBADA PPL scores the conditional probability of the complete final word, including all its subtokens. Compare models within the same column; the two datasets use different PPL aggregation units.

[Full-precision CSV](results/ppl.csv) · [Scoring protocol](results/protocol.json) · [Result notes](results/README.md)

The table records the completed runs of the four methods. `configs/recipes` and `runtime/` are the cleaned public release of that code; the public launch wrapper has not been rerun end-to-end to regenerate the table, so start with the 40-step training smoke check and the evaluation smoke check in a new environment. Results are single-run measurements without a benchmark-level decontamination claim.

## References

Our training backend builds on [Megatron-LM](https://github.com/NVIDIA/Megatron-LM), [MindSpeed](https://github.com/Ascend/MindSpeed), and [MindSpeed-LLM](https://github.com/Ascend/MindSpeed-LLM). Evaluation uses the pinned task definition from [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness).

The recurrent comparisons draw on [Parcae](https://github.com/sandyresearch/parcae) and [SMELT](https://arxiv.org/abs/2609.01343v3). Routing uses [auxiliary-loss-free load balancing](https://arxiv.org/abs/2408.15664). See [third-party attribution](docs/third_party.md) for source versions and artifact terms.

## Citation

```bibtex
@article{bai2026looped,
  title  = {Scaling Looped MoE Language Models under Matched Budgets: Information Flow and Parameter Allocation},
  author = {Bai, Shipeng and Qin, Jiayu and Liu, Hong and Wang, Xili and Tan, Jianchao and Li, Jiacheng and Zhang, He and Lu, Yifan and Zhang, Jiaqi and Zhang, Kefeng and Xie, Yuchen and Cai, Xunliang},
  year   = {2026}
}
```

## License

Original code is licensed under [Apache-2.0](LICENSE). Retain [NOTICE](NOTICE) and the licenses of upstream dependencies. Datasets and tokenizer artifacts are fetched separately under their respective terms. This repository does not distribute training corpora, model weights, or device-runtime binaries.
