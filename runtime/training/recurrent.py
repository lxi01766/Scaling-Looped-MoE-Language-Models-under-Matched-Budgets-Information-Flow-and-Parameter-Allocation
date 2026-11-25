"""Build the shared Core on public Megatron blocks, keeping native MoE and checkpoint interfaces."""

import math
from functools import partial

import torch
from torch import nn
from torch.nn import functional as F

from megatron.core.transformer.transformer_block import TransformerBlock
from megatron.core.utils import WrappedTensor, make_viewless_tensor


class BoundaryNorm(nn.Module):
    """RMSNorm of the residual stream computed in FP32; input and output dtypes are preserved."""

    def __init__(self, width, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, value):
        normalized = value.float() * torch.rsqrt(value.float().square().mean(-1, keepdim=True) + self.eps)
        return (normalized * self.weight.float()).to(value.dtype)


class StateInjection(nn.Module):
    """Gated fusion of the fixed input and recurrent state, with decoupled (ours) or Parcae-coupled coefficients."""

    def __init__(self, width, method):
        super().__init__()
        self.method = method
        delta = -math.log(math.sqrt(0.2))
        self.dt_bias = nn.Parameter(torch.full((width,), math.log(math.expm1(delta))))
        self.B = nn.Parameter(torch.eye(width))
        if method == "loop_v3":
            self.theta = nn.Parameter(torch.full((width,), math.log(delta)))
        else:
            self.A_log = nn.Parameter(torch.zeros(width))
        for parameter in self.parameters():
            parameter.loop_no_weight_decay = method == "parcae_t2"

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        # Keep control vectors in full precision after BF16 wrapping; large matrices use normal mixed precision
        for name in ("dt_bias", "theta", "A_log"):
            parameter = self._parameters.get(name)
            if parameter is not None:
                parameter.data = parameter.data.float()
        return self

    def forward(self, state, embedded):
        delta = F.softplus(self.dt_bias.float())
        if self.method == "loop_v3":
            alpha = torch.exp(-torch.exp(self.theta.float()))
        else:
            alpha = torch.exp(-delta * torch.exp(self.A_log.float()))
        projected = F.linear(embedded.float(), self.B.float())
        return (alpha * state.float() + delta * projected).to(state.dtype)


def scaled_bda(training, fused, scale):
    """Scale only the sublayer update; the residual itself keeps coefficient one."""
    from megatron.core.fusions.fused_bias_dropout import get_bias_dropout_add
    original = get_bias_dropout_add(training, fused)

    def apply(output_with_bias, residual, probability):
        output, bias = output_with_bias
        return original((output * scale, None if bias is None else bias * scale), residual, probability)

    return apply


class RecurrentBlock(TransformerBlock):
    """Run the same physical layers for a fixed two passes; this release requires TP=PP=CP=1."""

    def configure(self, plan):
        self.loop_plan = dict(plan)
        self.method = plan["method"]
        self.prelude = plan["prelude"]
        self.core_depth = plan["core"]
        self.coda_depth = plan["coda"]
        if self.config.tensor_model_parallel_size != 1 or self.config.pipeline_model_parallel_size != 1 or self.config.context_parallel_size != 1:
            raise ValueError("This release requires TP=PP=CP=1; EP and DP use the native Megatron implementation")
        if len(self.layers) != self.prelude + self.core_depth + self.coda_depth:
            raise ValueError("Physical layer count does not match the confirmed architecture")
        width = self.config.hidden_size
        if self.method in ("loop_v3", "parcae_t2"):
            self.prelude_output_norm = BoundaryNorm(width, self.config.layernorm_epsilon)
            self.state_injection = StateInjection(width, self.method)
        if self.method == "loop_v3":
            self.boundary_norm = BoundaryNorm(width, self.config.layernorm_epsilon)
        if self.method == "parcae_t2":
            self.state_projection = nn.Linear(width, width, bias=False)
            nn.init.eye_(self.state_projection.weight)
        if self.method == "smelt_b":
            for layer in self.layers[self.prelude:self.prelude + self.core_depth]:
                layer.self_attn_bda = partial(scaled_bda, scale=0.5)
                layer.mlp_bda = partial(scaled_bda, scale=0.5)
        self.visit_hook = None

    def forward(self, hidden_states, attention_mask, context=None, context_mask=None,
                rotary_pos_emb=None, rotary_pos_cos=None, rotary_pos_sin=None,
                attention_bias=None, inference_context=None, packed_seq_params=None,
                sequence_len_offset=None, *, inference_params=None):
        if inference_context is None:
            inference_context = inference_params
        if isinstance(hidden_states, WrappedTensor):
            hidden_states = hidden_states.unwrap()
        if self.config.fp8 or self.config.recompute_granularity == "full" or self.config.cpu_offloading:
            raise ValueError("FP8, full-layer recomputation and CPU offload are disabled to keep the verified execution semantics")
        if not self.pre_process:
            hidden_states = self.input_tensor
        value = make_viewless_tensor(inp=hidden_states, requires_grad=True, keep_graph=True)
        logical = 0

        def stack(start, end, x, visit):
            nonlocal logical, context
            for physical in range(start, end):
                layer = self.layers[physical]
                if self.visit_hook is not None:
                    self.visit_hook(physical, visit, logical)
                # Inference caches are keyed by logical visit; parameters and checkpoint layer ids stay physical
                attention = layer.self_attention
                original_number = attention.layer_number
                attention.layer_number = logical + 1
                try:
                    x, context = layer(hidden_states=x, attention_mask=attention_mask,
                        context=context, context_mask=context_mask, rotary_pos_emb=rotary_pos_emb,
                        rotary_pos_cos=rotary_pos_cos, rotary_pos_sin=rotary_pos_sin,
                        attention_bias=attention_bias, inference_context=inference_context,
                        packed_seq_params=packed_seq_params, sequence_len_offset=sequence_len_offset)
                finally:
                    attention.layer_number = original_number
                logical += 1
            return x

        p = stack(0, self.prelude, value, 0)
        end = self.prelude + self.core_depth
        if self.method == "loop_v3":
            embedded = self.prelude_output_norm(p)
            state = stack(self.prelude, end, embedded, 1)
            state = self.state_injection(self.boundary_norm(state), embedded)
            state = stack(self.prelude, end, state, 2)
            value = p + state
        elif self.method == "parcae_t2":
            embedded = self.prelude_output_norm(p)
            state = torch.empty_like(embedded)
            nn.init.trunc_normal_(state, mean=0.0, std=0.02, a=-0.06, b=0.06)
            for visit in (1, 2):
                state = stack(self.prelude, end, self.state_injection(state, embedded), visit)
            value = self.state_projection(state)
        elif self.method == "smelt_b":
            value = stack(self.prelude, end, p, 1)
            value = stack(self.prelude, end, value, 2)
        else:
            raise ValueError(self.method)
        value = stack(end, len(self.layers), value, 0)
        if logical != self.loop_plan["executed_layers"]:
            raise RuntimeError("Actual number of logical layer visits does not match the plan")
        if self.final_layernorm is not None:
            value = self.final_layernorm(value)
        return make_viewless_tensor(inp=value, requires_grad=True, keep_graph=True)


def install_recurrence(model, plan):
    if plan["method"] == "baseline":
        return model
    model.decoder.__class__ = RecurrentBlock
    model.decoder.configure(plan)
    return model


def no_weight_decay(name, parameter):
    """Method-specific weight-decay rule for injection parameters; all others use the regular Megatron grouping."""
    if "state_injection" in name:
        return bool(getattr(parameter, "loop_no_weight_decay", False))
    if "state_projection" in name:
        return True
    return name.endswith(".bias") or len(parameter.shape) == 1
