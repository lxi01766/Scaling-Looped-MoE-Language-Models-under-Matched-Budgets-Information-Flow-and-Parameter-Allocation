# Architecture, Parameters, and Compute

All four methods share a pre-RMSNorm decoder backbone: hidden size 1536, RMSNorm epsilon 1e-6, head-wise RMSNorm on Q and K, RoPE applied to the full head dimension with base 1,000,000, dropout 0, and no linear biases. The vocabulary has 151,936 tokens; the input embedding and output head are untied, with 233,373,696 parameters each. Experts are SwiGLU MLPs with Top-8 routing, dropless dispatch, and no shared experts.

## Baseline

Baseline (`baseline`) has 15 independent MoE layers with 128 experts of width 768, 16 query heads and 8 KV heads, and head_dim 128, so the Q projection is 2048 wide and K and V are 1024 wide each. It has 7,406,078,208 total parameters; the active body, excluding the embedding and head, has 569,231,616.

## Ours

Ours (`loop_v3`) uses the layout P2+C4×2+D5: a 2-layer Prelude, a 4-layer Core executed twice, and a 5-layer Coda, giving 11 physical layers and 15 layer visits. Each layer has 176 experts of width 768; attention is identical to Baseline.

```text
p = Prelude(x)
e = RMSNorm_p(p)
s1 = Core(e)
s2 = Core(alpha * RMSNorm_b(s1) + delta * B(e))
y = Coda(p + s2)
alpha = exp(-exp(theta))
delta = softplus(dt_bias)
```

Here `alpha` is the channel-wise state retention coefficient α, `delta` is the input injection scale Δ, and `B` is the input projection B; together they form the gated fusion applied before the second Core pass. `RMSNorm_b` is the boundary normalization on the recurrent state, and `p + s2` is the cross-stage residual connection from the Prelude to the Coda.

B is initialized to the identity. The initial values are `delta0 = -log(sqrt(0.2))`, `theta0 = log(delta0)`, and `dt_bias0 = log(expm1(delta0))`. State retention and input injection are parameterized independently. The method adds d²+4d parameters. The injection parameters receive weight decay under this scheme; normalization parameters are not decayed.

## Parcae

Parcae (`parcae_t2`) adapts the mechanism of [Parcae v1](https://arxiv.org/abs/2604.12946v1) to the common backbone. It uses the same fixed P2+C4×2+D5 layout with 176 experts of width 768, and always runs two iterations with full backpropagation; there is no depth sampling.

```text
p = Prelude(x)
e = RMSNorm_p(p)
s0 ~ TruncNormal(0, 0.02; -0.06, 0.06)
for t in (1, 2):
    st = Core(alpha * s[t-1] + delta * B(e))
y = Coda(C_out(s2))
alpha = exp(-delta * exp(A_log))
delta = softplus(dt_bias)
```

B and C_out are initialized to the identity, A_log to 0, and delta0 as above. **There is no cross-stage residual connection from the Prelude to the Coda, and no additional normalization between iterations**; the ordinary residuals inside each layer are kept. B, C_out, A_log, and dt_bias receive no weight decay. The method adds 2d²+3d parameters. B(e) is computed separately in each iteration rather than cached and reused.

## SMELT

SMELT (`smelt_b`) is a budget-matched adaptation of the mechanism in [SMELT v3](https://arxiv.org/abs/2609.01343v3). It uses P4+C8×2+D4, giving 16 physical layers and 24 layer visits. Each layer has 192 experts of width 480 and 10 query / 5 KV heads; **head_dim stays 128**, so Q is 1280 wide and K/V are 640 wide, while the residual hidden size remains 1536.

```text
p = Prelude(x)
s1 = Core(p)
s2 = Core(s1)
y = Coda(s2)
```

Inside the Core, the attention and MoE sublayers each compute `residual + 0.5 × update`; the residual itself keeps coefficient 1. There is no additional external averaging and no input injection.

## Accounting Scope

`tools/model_budget.py` recomputes total parameters from tensor shapes and checks them against the expected values recorded in the recipes. FLOPs count a multiply-add as 2 FLOPs and include causal attention, the output head, routers, and injection matrices; shared layers are counted once per visit. Training cost uses 3× the forward pass as a proxy and excludes elementwise operations, communication, activation recomputation, and optimizer overhead.

KV cache is allocated per logical layer visit. In BF16, all four methods need `logical_visits × 2 × KV_heads × 128 × 2 = 61,440` bytes per token, i.e. 240 MiB for a 4096-token sequence. This is a capacity estimate only; cached inference and downstream serving backends are not implemented.

Weights are initialized with std 0.02, and residual output projections use std `0.02 / sqrt(2U)`, where U is the number of physical layers. The 0.5 sublayer factor in SMELT is a separate runtime scaling, not part of initialization.
