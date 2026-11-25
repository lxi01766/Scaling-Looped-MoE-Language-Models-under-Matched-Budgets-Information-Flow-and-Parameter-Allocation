# PPL Results and Reporting Protocol

This directory holds the PPL of Baseline, Ours (`loop_v3`), Parcae (`parcae_t2`), and SMELT (`smelt_b`) at step 10,000 (83.89B tokens) and at the final 200B-token checkpoint. Full-precision values are in [ppl.csv](ppl.csv), and the public data and scoring settings are in [protocol.json](protocol.json).

- All four methods share the same fixed Dolma 3 Mix token stream and the Qwen3 tokenizer. Training budgets are counted as optimizer steps × global batch size × sequence length.
- Dolma validation uses 10 global batches: 20,480 sequences of 4096 tokens, 83,886,080 effective tokens in total. The reported value is exp(loss) of the LM loss explicitly marked as the validation set; the test-set loss recorded at the same step is not used.
- LAMBADA follows the official `lambada_openai`/`default`/`test` definition with 5,153 examples, 0-shot, and a 4096-token context. Evaluation keeps the native recurrent graph and frozen router biases, loads no Adam state, and never updates weights. Its PPL aggregates the full conditional log-probability of the final target word, so it measures a different quantity from the token-averaged PPL over Dolma text.
- The numbers come from the completed training runs of the four methods. The recipes in `configs/recipes` and the code in `runtime/` are the cleaned public release of that code; the public launch wrapper has not been rerun end-to-end to reproduce this table.
- No benchmark-level decontamination audit was performed, so there is no guarantee that the large-scale pretraining corpus has zero overlap with benchmark text. Each number comes from a single run; no multi-seed significance analysis is provided.

Git does not contain model weights, training corpora, benchmark text, or private job logs. Follow the [training guide](../docs/training.md) and the [LAMBADA guide](../docs/evaluation.md) to fetch the public dependencies, train, and evaluate your own checkpoints.
