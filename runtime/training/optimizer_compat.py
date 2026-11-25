"""Keep native distributed-Adam checkpoint lookup aligned with final parameter groups.

Megatron-Core 0.12.1 builds its lookup in grad-buffer order, then moves native
FP32 parameters ahead of BF16 master shards inside each optimizer group. A
mixed group therefore needs its lookup rebuilt after the native constructor.
The native shards, Adam update, dtype, parameter groups and checkpoint format
are retained.
"""

import functools
import json


def repair_parameter_lookup(optimizer):
    if getattr(optimizer, 'is_stub_optimizer', False):
        return 0
    if optimizer.ddp_config.use_custom_fsdp:
        raise ValueError('parameter lookup adapter requires native distributed optimizer')
    precision_aware = optimizer.config.use_precision_aware_optimizer
    half_shards = (optimizer.shard_float16_groups if precision_aware
                   else optimizer.shard_fp32_from_float16_groups)
    group_count = len(optimizer.optimizer.param_groups)
    arrays = (optimizer.model_fp32_groups, optimizer.model_float16_groups,
              optimizer.shard_fp32_groups, half_shards)
    if any(len(groups) != group_count for groups in arrays):
        raise ValueError('native optimizer/model group count mismatch')
    previous = optimizer.model_param_group_index_map
    rebuilt = {}
    for group_index, group in enumerate(optimizer.optimizer.param_groups):
        models = [*optimizer.model_fp32_groups[group_index],
                  *optimizer.model_float16_groups[group_index]]
        shards = [*optimizer.shard_fp32_groups[group_index], *half_shards[group_index]]
        if len(models) != len(shards) or len(shards) != len(group['params']):
            raise ValueError('native optimizer/model shard count mismatch')
        for order, (model, shard, actual) in enumerate(zip(models, shards, group['params'])):
            if actual is not shard or model in rebuilt or previous[model][0] != group_index:
                raise ValueError('native shard identity or parameter grouping changed')
            gbuf, dtype, bucket = optimizer.model_param_gbuf_map[model]
            owned = optimizer.gbuf_ranges[gbuf][dtype][bucket]['param_map'][model]['param']
            if shard.numel() != owned.end-owned.start:
                raise ValueError('native parameter shard length differs from its owned range')
            rebuilt[model] = (group_index, order)
    if set(rebuilt) != set(previous):
        raise ValueError('native checkpoint lookup parameter coverage changed')
    changes = sum(previous[model] != position for model, position in rebuilt.items())
    optimizer.model_param_group_index_map = rebuilt
    return changes


def install_parameter_lookup_guard():
    from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer
    if getattr(DistributedOptimizer.__init__, '_public_lookup_guard', False):
        return
    original = DistributedOptimizer.__init__

    @functools.wraps(original)
    def initialize(self, *args, **kwargs):
        original(self, *args, **kwargs)
        changed = repair_parameter_lookup(self)
        import torch.distributed as distributed
        if distributed.get_rank() in (0, distributed.get_world_size()-1):
            print('[PUBLIC_OPTIMIZER_PARAM_ORDER] '+json.dumps({
                'rank': distributed.get_rank(), 'corrected_entries': changed,
                'parameter_identity_and_ranges_verified': True}), flush=True)

    initialize._public_lookup_guard = True
    DistributedOptimizer.__init__ = initialize
