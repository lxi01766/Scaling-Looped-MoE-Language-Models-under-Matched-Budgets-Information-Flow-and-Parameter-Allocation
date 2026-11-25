# Sources and Attribution

Upstream source code is not bundled with this repository. `fetch_sources` retrieves it according to `sources.lock.json`, and each project keeps its own license:

- [Megatron-LM](https://github.com/NVIDIA/Megatron-LM/tree/a845aa7e12b3a117e24c2352b9e3e60bad2e3a17)
- [MindSpeed](https://github.com/Ascend/MindSpeed/tree/275e9a56751f05793181f6f5b96d6f411ae94fda)
- [MindSpeed-LLM](https://github.com/Ascend/MindSpeed-LLM/tree/d59b7d38329720fc7fb1e14c388b5da51c07f052)

Using, modifying, or redistributing upstream code requires keeping the corresponding LICENSE/NOTICE files. `runtime/` contains this experiment's adaptation code; the integration tests for the native optimizer and data formats read the pinned upstream functions at run time.

Data: [Ai2 Dolma 3 Mix](https://huggingface.co/datasets/allenai/dolma3_mix-6T/tree/689a3ea2d8217e64d73a5058913fa43ad15e81aa). The publisher's dataset card marks it as ODC-BY; see the card for sources and composition. This repository does not redistribute the corpus.

Tokenizer: [Qwen3-30B-A3B-Base](https://huggingface.co/Qwen/Qwen3-30B-A3B-Base/tree/1b75feb79f60b8dc6c5bc769a898c206a1c6a4f9). The download tool also fetches the LICENSE/README and verifies SHAs; no model weights are included.

Method references: [Parcae](https://arxiv.org/abs/2604.12946v1), [SMELT v3](https://arxiv.org/abs/2609.01343v3), [Auxiliary-Loss-Free Load Balancing](https://arxiv.org/abs/2408.15664). See [Architecture](architecture.md) for how each method is adapted here.
