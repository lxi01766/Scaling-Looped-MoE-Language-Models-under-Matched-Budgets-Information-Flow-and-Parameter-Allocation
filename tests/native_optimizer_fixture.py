"""Actual pinned Core builders/get/set plus PyTorch 2.7.1 CPU Adam roundtrip.

Only CUDA dtype labels and the tensor-parallel attribute copier are adapted to
CPU. Native grouping, reordering, checkpoint lookups and state copies are used.
"""
import ast
import os
import copy
import importlib.util
import io
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(os.environ['TEST_MEGATRON_ROOT'])/'megatron/core/optimizer/distrib_optimizer.py'
CANONICAL = ROOT/'runtime/training/optimizer_compat.py'
spec = importlib.util.spec_from_file_location('compat', CANONICAL)
compat = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compat)
tree = ast.parse(SOURCE.read_text())
native = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'DistributedOptimizer')
names = {'_build_model_param_gbuf_map', '_build_optimizer_group_ranges',
         '_build_model_and_main_param_groups', '_get_main_param_and_optimizer_states',
         '_set_main_param_and_optimizer_states'}
native.body = [n for n in native.body if isinstance(n, ast.FunctionDef) and n.name in names]
native.bases = []
nodes = [ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0),
         next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Range'), native]
env = {'torch': torch, 'is_float8tensor': lambda _: False,
       'tensor_parallel': SimpleNamespace(copy_tensor_model_parallel_attributes=lambda *a: None)}
exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])), str(SOURCE), 'exec'), env)
Native, Range = env['DistributedOptimizer'], env['Range']
original_type = torch.Tensor.type


def cuda_label(tensor, *args, **kwargs):
    if args or kwargs:
        return original_type(tensor, *args, **kwargs)
    return 'torch.cuda.BFloat16Tensor' if tensor.dtype == torch.bfloat16 else 'torch.cuda.FloatTensor'


def fixture(mixed=True):
    torch.manual_seed(42)
    weight = torch.nn.Parameter(torch.randn(257, dtype=torch.bfloat16))
    norm = torch.nn.Parameter(torch.ones(11, dtype=torch.bfloat16))
    controls = [torch.nn.Parameter(torch.randn(n)) for n in (24, 16)] if mixed else []
    optimizer = torch.optim.AdamW([{'params': [weight, *controls], 'weight_decay': .1},
                                   {'params': [norm], 'weight_decay': 0}], lr=.0003, betas=(.9, .95))
    buckets = []
    for dtype, models in ((torch.bfloat16, [weight, norm]), (torch.float32, controls)):
        if not models:
            continue
        ranges, offset = {}, 0
        for param in models:
            ranges[param] = {'param': Range(0, param.numel()),
                             'gbuf_local': Range(offset, offset+param.numel())}
            offset += param.numel()
        buckets.append({(dtype, torch.float32): [{'param_map': ranges}]})
    obj = Native()
    obj.optimizer = optimizer
    obj.ddp_config = SimpleNamespace(use_custom_fsdp=False)
    obj.config = SimpleNamespace(use_precision_aware_optimizer=False)
    obj.gbuf_ranges = buckets
    obj.model_param_gbuf_map = Native._build_model_param_gbuf_map(buckets)
    obj.model_param_group_index_map, obj.opt_group_ranges = Native._build_optimizer_group_ranges(optimizer.param_groups, buckets)
    with patch.object(torch.Tensor, 'type', cuda_label):
        arrays = Native._build_model_and_main_param_groups(buckets, obj.model_param_gbuf_map, obj.opt_group_ranges, obj.config)
    (obj.model_float16_groups, obj.model_fp32_groups, obj.shard_float16_groups,
     obj.shard_fp32_groups, obj.shard_fp32_from_float16_groups) = arrays
    optimizer.param_groups = [group['orig_group'] for group in obj.opt_group_ranges]
    optimizer.load_state_dict(optimizer.state_dict())
    obj.models = [weight, *controls, norm]
    return obj


def update(obj, step):
    for group_index, group in enumerate(obj.optimizer.param_groups):
        for order, param in enumerate(group['params']):
            param.grad = torch.sin(torch.arange(param.numel()).float()*.01+step*.13+order+group_index)
    obj.optimizer.step()
    with torch.no_grad():
        for models, masters in zip(obj.model_float16_groups, obj.shard_fp32_from_float16_groups):
            for model, master in zip(models, masters):
                model.copy_(master.to(model.dtype))
