"""Verify real routing, durable metrics and complete checkpoints while reusing the public Megatron training loop."""

import functools
import hashlib
import inspect
import importlib
import json
import math
import os
import random
import shutil
import time
import tempfile
import uuid
from pathlib import Path

import numpy as np
import torch

from data_tools.commits import immutable_json, _write_new
from training.recurrent import no_weight_decay
from training.storage import publish_events, prepare_checkpoint_directory, publish_checkpoint_node, checkpoint_file_manifest, stream_native_file, publish_checkpoint_rank, publish_checkpoint_node_parts


def forward_flops_per_token(plan):
    """Analytical main-operator proxy; counts every shared-layer visit."""
    d, visits = plan['hidden_size'], plan['executed_layers']
    q, kv, head = plan['q_heads'], plan['kv_heads'], plan['head_dim']
    extra = {'baseline':0, 'loop_v3':1, 'parcae_t2':3, 'smelt_b':0}[plan['method']]
    linear = 2*visits*(2*d*(q+kv)*head + d*plan['num_experts'] + 3*d*plan['expert_width']*8)
    return linear + 2*151936*d + 2*visits*q*head*(plan['sequence_length']+1) + 2*extra*d*d


def digest_tensors(tensors):
    digest = hashlib.sha256()
    for tensor in tensors:
        digest.update(tensor.detach().float().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


class RuntimeState:
    """State of one run phase; every metric is recorded per completed optimizer step."""

    def __init__(self, plan, run_root, phase):
        self.plan, self.root, self.phase = plan, Path(run_root), phase
        self.job_identity = ({'job_id': os.environ['OPENLOOP_JOB_ID']}
                             if os.environ.get('OPENLOOP_JOB_ID') else {})
        self.writer_rank = plan["world_size"]-1
        self.attempt = phase+"-"+uuid.uuid4().hex
        self.models, self.routers = [], []
        self.optimizer = None
        self.pending_bias = self.last_counts = self.visit_counts = self.last_visit_counts = None
        self.bias_calls = self.bias_commits = 0
        self.last_bias_call_logged = 0
        self.first_forward_verified = False
        self.last_sample_id = self.last_block_id = None
        self.records = []
        self.published_events = {}
        self.last_time = time.monotonic()

    def is_writer(self):
        return torch.distributed.get_rank() == self.writer_rank

    def register_model(self, model):
        from megatron.core.transformer.moe.router import TopKRouter
        self.models.append(model)
        self.routers = [module for module in model.modules() if isinstance(module, TopKRouter)]
        if len(self.routers) != self.plan["physical_layers"]:
            raise ValueError("Actual router count does not match the plan")
        dense = expert = 0
        for parameter in model.parameters():
            if getattr(parameter, 'allreduce', True):
                dense += parameter.numel()
            else:
                expert += parameter.numel()
        total = dense + expert*self.plan["expert_parallel_size"]
        if total != self.plan["expected_total_parameters"]:
            raise ValueError("Actual parameter count does not match the plan: %d != %d" % (total, self.plan["expected_total_parameters"]))
        for index, router in enumerate(self.routers):
            router._public_physical_id = index
            router._public_logical_id = index
            router.register_forward_pre_hook(self.before_router)
            router.register_forward_hook(self.after_router)
        if self.plan["method"] != "baseline":
            model.decoder.visit_hook = self.set_visit
        model.register_forward_pre_hook(self.verify_first_forward)
        if self.is_writer():
            print('[PUBLIC_MODEL_VERIFIED] '+json.dumps({"method": self.plan["method"],
                "total_parameters": total, "dense_local": dense, "expert_local": expert,
                "expert_parallel": self.plan["expert_parallel_size"]}), flush=True)

    def set_visit(self, physical, visit, logical):
        self.routers[physical]._public_logical_id = logical

    def before_router(self, module, inputs):
        if module.expert_bias.dtype != torch.float32:
            raise TypeError("Expert bias must remain FP32 after BF16 wrapping")
        if module.local_tokens_per_expert.device.type == "npu" and module.local_tokens_per_expert.dtype != torch.int32:
            raise TypeError("Device-side bias counters must be INT32 at the real forward entry")
        if module.training and torch.is_grad_enabled():
            module._public_count_before = module.local_tokens_per_expert.detach().clone()

    def after_router(self, module, inputs, output):
        if module.training and torch.is_grad_enabled():
            delta = module.local_tokens_per_expert-module._public_count_before
            if self.visit_counts is None:
                self.visit_counts = torch.zeros((self.plan["executed_layers"], self.plan["num_experts"]),
                    dtype=torch.int32, device=delta.device)
            self.visit_counts[module._public_logical_id].add_(delta.to(torch.int32))

    def local_parameter_sample_hash(self):
        return digest_tensors([parameter.reshape(-1)[:32] for model in self.models for parameter in model.parameters()])

    def optimizer_sample_hash(self):
        if self.optimizer is None:
            raise RuntimeError('optimizer was not bound before checkpoint/first forward')
        digest = hashlib.sha256()
        def leaves(optimizer):
            if hasattr(optimizer, 'chained_optimizers'):
                for child in optimizer.chained_optimizers:
                    yield from leaves(child)
            else:
                yield optimizer.optimizer
        entries = 0
        for optimizer in leaves(self.optimizer):
            for group in optimizer.param_groups:
                for parameter in group['params']:
                    for key, value in sorted(optimizer.state.get(parameter, {}).items()):
                        digest.update(key.encode())
                        if torch.is_tensor(value):
                            digest.update(str(tuple(value.shape)).encode())
                            digest.update(value.detach().reshape(-1)[:32].float().cpu().contiguous().numpy().tobytes())
                        else:
                            digest.update(json.dumps(value, sort_keys=True).encode())
                        entries += 1
        if entries == 0:
            raise RuntimeError('initialized Adam state was absent at checkpoint save')
        return digest.hexdigest()

    def local_npu_rng_hash(self):
        return hashlib.sha256(torch.npu.get_rng_state().cpu().numpy().tobytes()).hexdigest()

    def bias_hash(self):
        return digest_tensors([r.expert_bias for r in self.routers])

    def verify_first_forward(self, module, inputs):
        if self.first_forward_verified:
            return
        if torch.distributed.get_world_size() != self.plan["world_size"]:
            raise ValueError("Test and formal runs must use the planned 128 devices")
        for router in self.routers:
            self.before_router(router, ())
        self.first_forward_verified = True
        if self.is_writer():
            print('[PUBLIC_FIRST_FORWARD] '+json.dumps({"world_size": self.plan["world_size"],
                "bias_dtype": "float32", "counter_dtype": str(self.routers[0].local_tokens_per_expert.dtype)}), flush=True)

    def commit_bias(self):
        if self.pending_bias is None or self.visit_counts is None:
            raise RuntimeError("No real loss-free load reduction ran in this step")
        with torch.no_grad():
            for router, bias in zip(self.routers, self.pending_bias):
                router.expert_bias.copy_(bias)
        self.pending_bias = None
        self.last_visit_counts = self.visit_counts.clone()
        self.visit_counts.zero_()
        self.bias_commits += 1

    def log_step(self, values):
        from megatron.training import get_args, get_tensorboard_writer
        args = get_args()
        step = int(values["iteration"])
        if values["skipped_iter"]:
            raise FloatingPointError("Test and formal runs refuse silently skipped optimizer updates")
        if self.bias_calls-self.last_bias_call_logged != 1:
            raise RuntimeError("Exactly one bias reduction is required per optimizer step")
        self.last_bias_call_logged = self.bias_calls
        stats = None
        if step % self.plan["router_log_interval"] == 0:
            counts = self.last_visit_counts.clone()
            torch.distributed.all_reduce(counts)
            expected = self.plan["global_batch_size"]*self.plan["sequence_length"]*8
            if not torch.all(counts.sum(dim=-1, dtype=torch.int64) == expected).item():
                raise RuntimeError("Per-visit routing counts are wrong or double-counted by recomputation")
            if self.is_writer():
                rows = counts.cpu().numpy().astype(np.int64)
                mapping = self.plan["physical_for_logical"]
                merged = np.zeros((self.plan["physical_layers"], self.plan["num_experts"]), dtype=np.int64)
                for logical, physical in enumerate(mapping):
                    merged[physical] += rows[logical]
                if not np.array_equal(merged, self.last_counts):
                    raise RuntimeError("Per-visit counts and physical-router bias updates disagree")
                mean = rows.mean(axis=1)
                stats = {"load_cv_max": float((rows.std(axis=1)/mean).max()),
                         "load_max_mean": float((rows.max(axis=1)/mean).max()),
                         "empty_experts": int((rows == 0).sum()),
                         "counts_by_visit": rows.tolist()}
        if not self.is_writer():
            return
        loss = values['loss_dict']['lm loss']
        if isinstance(loss, (tuple, list)):
            loss = loss[0]/loss[1]
        loss = float(loss.item() if torch.is_tensor(loss) else loss)
        gradient = values["grad_norm"]
        gradient = float(gradient.item() if torch.is_tensor(gradient) else gradient)
        if not math.isfinite(loss) or not math.isfinite(gradient):
            raise FloatingPointError("Non-finite loss or gradient norm")
        consumed = int(args.consumed_train_samples)
        if consumed != step*self.plan['global_batch_size']:
            raise RuntimeError("Consumed-data position does not match effective optimizer steps")
        if self.last_sample_id != consumed-1:
            raise RuntimeError("Shared sample order or sampler position is wrong")
        now = time.monotonic()
        record = {"method": self.plan['method'], "phase": self.phase, "attempt": self.attempt,
                  "job_identity": self.job_identity, "experiment_root": str(self.root), "schema_sha256": self.plan["schema_sha256"],
                  "forward_main_operator_flops_per_token": forward_flops_per_token(self.plan),
                  "training_main_operator_flops_per_step_proxy": 3*forward_flops_per_token(self.plan)*self.plan['global_batch_size']*self.plan['sequence_length'],
                  "step": step, "consumed_samples": consumed,
                  "consumed_tokens": consumed*self.plan['sequence_length'],
                  "lm_loss": loss, "grad_norm": gradient, "learning_rate": float(values['learning_rate']),
                  "last_sample_id": self.last_sample_id, "last_block_id": self.last_block_id,
                  "bias_updates_in_process": self.bias_commits,
                  "wall_time_unix": time.time(), "step_seconds": now-self.last_time,
                  "bias_sha256": self.bias_hash(), "aux_loss_coeff": 0.0}
        self.last_time = now
        if stats is not None:
            record.update(stats)
        self.records.append(record)
        writer = get_tensorboard_writer()
        if writer is None:
            raise RuntimeError("TensorBoard writer was not created; refusing to lose metrics")
        writer.add_scalar('lm-loss-training/lm loss', loss, step)
        writer.add_scalar('public/consumed_tokens', record['consumed_tokens'], step)
        writer.add_scalar('public/loss_free_bias_updates', self.bias_commits, step)
        if stats is not None:
            for key in ('load_cv_max', 'load_max_mean', 'empty_experts'):
                writer.add_scalar('moe/'+key, stats[key], step)
        print('[PUBLIC_METRICS] '+json.dumps(record), flush=True)
        if len(self.records) >= self.plan['raw_flush_interval']:
            self.flush_records()
            self.publish_tensorboard()

    def publish_tensorboard(self, final=False):
        from megatron.training import get_args, get_tensorboard_writer
        from megatron.training import global_vars
        from torch.utils.tensorboard import SummaryWriter
        writer = get_tensorboard_writer()
        if writer is None:
            raise RuntimeError("TensorBoard writer is missing")
        writer.flush()
        writer.close()
        args = get_args()
        publish_events(args.tensorboard_dir,self.root/"metrics/tensorboard",self.published_events)
        global_vars._GLOBAL_TENSORBOARD_WRITER = None if final else SummaryWriter(
            log_dir=args.tensorboard_dir,max_queue=args.tensorboard_queue_size)

    def flush_records(self):
        if not self.records:
            return
        directory = self.root/'metrics/raw'/self.attempt
        directory.mkdir(parents=True, exist_ok=True)
        start, end = self.records[0]['step'], self.records[-1]['step']
        path = directory/('steps-%07d-%07d.jsonl' % (start, end))
        content = ''.join(json.dumps(x, sort_keys=True)+'\n' for x in self.records)
        checksum = hashlib.sha256(content.encode()).hexdigest()
        _write_new(path, content.encode())
        _write_new(path.with_name(path.name+'.COMMITTED'), (checksum+'\n').encode())
        self.records.clear()

    def checkpoint_complete(self, iteration, save_directory):
        from megatron.training import get_args
        # Reduce fixed-length INT32 fingerprints across ranks; no Python-object collectives
        local = self.local_parameter_sample_hash()+self.local_npu_rng_hash()+self.optimizer_sample_hash()
        tensor = torch.tensor(list(bytes.fromhex(local)), dtype=torch.int32, device='npu')
        gathered = [torch.empty_like(tensor) for _ in range(self.plan['world_size'])]
        torch.distributed.all_gather(gathered, tensor)
        if self.is_writer():
            self.flush_records()
            fingerprints = []
            for value in gathered:
                raw = bytes(value.cpu().tolist())
                fingerprints.append({'parameters': raw[:32].hex(), 'npu_rng': raw[32:64].hex(), 'optimizer': raw[64:96].hex()})
            directory = Path(save_directory)/('iter_%07d' % iteration)
            if not directory.is_dir():
                raise RuntimeError("Megatron did not create the expected checkpoint directory")
            metadata = {'complete': True, 'iteration': iteration,
                'schema_sha256': self.plan['schema_sha256'],
                'consumed_samples': int(get_args().consumed_train_samples),
                'consumed_tokens': int(get_args().consumed_train_samples)*self.plan['sequence_length'],
                'bias_sha256': self.bias_hash(), 'rank_fingerprints': fingerprints,
                'world_size': self.plan['world_size']}
            metadata.update(checkpoint_file_manifest(directory,self.plan['world_size']//16,
                self.plan['checkpoint_format'],self.plan['expert_parallel_size']))
            checksum = immutable_json(directory/'PUBLIC.COMPLETED.json', metadata)
            print('[PUBLIC_CHECKPOINT_COMPLETE] '+json.dumps({'step': iteration,
                'directory': str(directory), 'marker_sha256': checksum}), flush=True)
        torch.distributed.barrier()
        if self.is_writer() and self.plan['mode'] == 'train':
            self.prune_completed_checkpoints(save_directory)
        torch.distributed.barrier()

    def prune_completed_checkpoints(self, save_directory):
        """Only remove our fully committed checkpoints from this exact experiment root."""
        directory = Path(save_directory)
        if directory.resolve() != (self.root/'checkpoints').resolve():
            raise ValueError('checkpoint retention root does not match this experiment')
        completed = []
        for marker in directory.glob('iter_*/PUBLIC.COMPLETED.json'):
            commit = marker.with_name(marker.name+'.COMMITTED')
            if not commit.is_file():
                continue
            raw = marker.read_bytes()
            if hashlib.sha256(raw).hexdigest() != commit.read_text().strip():
                raise ValueError('committed checkpoint marker hash mismatch')
            metadata = json.loads(raw)
            if metadata['schema_sha256'] != self.plan['schema_sha256']:
                raise ValueError('refusing retention across different experiment schemas')
            iteration = int(metadata['iteration'])
            if marker.parent.name != 'iter_%07d' % iteration or marker.parent.is_symlink():
                raise ValueError('unexpected checkpoint directory')
            completed.append((iteration, marker.parent))
        completed.sort()
        keep = {iteration for iteration, _ in completed[-3:]}
        keep.update(iteration for iteration, _ in completed if iteration % 10000 == 0)
        keep.add(self.plan['train_iters'])
        for iteration, path in completed:
            if iteration not in keep:
                immutable_json(self.root/'retention'/('removed-%07d.json' % iteration),
                    {'iteration': iteration, 'path': str(path), 'schema_sha256': self.plan['schema_sha256']})
                shutil.rmtree(path)


def install_hooks(state):
    """Install narrow hooks after the public training entry is imported; saving and optimizer steps stay in Megatron."""
    from megatron.core.transformer.moe.router import TopKRouter
    from megatron.core.transformer.moe import moe_utils
    import importlib
    finalize = importlib.import_module('megatron.core.distributed.finalize_model_grads')
    npu_finalize = importlib.import_module('mindspeed_llm.core.distributed.finalize_model_grads')
    import megatron.core.optimizer as optimizer_module
    import megatron.training.training as native_training
    import mindspeed_llm.training.training as npu_training

    if state.plan['method'] in ('loop_v3', 'parcae_t2'):
        from training.optimizer_compat import install_parameter_lookup_guard
        install_parameter_lookup_guard()

    def router_apply(module, fn, recurse=True):
        torch.nn.Module._apply(module, fn, recurse=recurse)
        if module.expert_bias is not None:
            module._buffers['expert_bias'] = module.expert_bias.float()
            dtype = torch.int32 if module.local_tokens_per_expert.device.type == 'npu' else torch.float32
            module._buffers['local_tokens_per_expert'] = module.local_tokens_per_expert.to(dtype=dtype)
        return module
    TopKRouter._apply = router_apply

    from megatron.training import global_vars
    original_bias = moe_utils.get_updated_expert_bias
    def checked_bias(tokens_per_expert, expert_bias, expert_bias_update_rate):
        if tokens_per_expert.dtype != torch.int32 or expert_bias.dtype != torch.float32:
            raise TypeError("Device reduction requires INT32 token counts and FP32 expert bias")
        proposed = original_bias(tokens_per_expert, expert_bias, expert_bias_update_rate)
        state.pending_bias = proposed.detach().clone()
        state.bias_calls += 1
        if state.is_writer():
            state.last_counts = tokens_per_expert.cpu().numpy().astype(np.int64)
        # Native finalize clears the counts; the bias is committed only after a successful optimizer update
        return expert_bias
    moe_utils.get_updated_expert_bias = checked_bias
    finalize.get_updated_expert_bias = checked_bias
    npu_finalize.get_updated_expert_bias = checked_bias
    if finalize._update_router_expert_bias.__globals__.get('get_updated_expert_bias') is not checked_bias:
        raise RuntimeError("The real finalize path is not wired to the checked INT32 bias update")

    def training_flops(configuration, batch_size):
        return 3*forward_flops_per_token(state.plan)*batch_size*state.plan['sequence_length']
    npu_training.num_floating_point_operations = native_training.num_floating_point_operations = training_flops

    original_step = npu_training.train_step
    @functools.wraps(original_step)
    def checked_step(*args, **kwargs):
        state.optimizer = inspect.signature(original_step).bind(*args, **kwargs).arguments['optimizer']
        result = original_step(*args, **kwargs)
        if result[1]:
            state.pending_bias = None
            raise FloatingPointError("Optimizer update was skipped; refusing to commit a new bias state")
        state.commit_bias()
        return result
    npu_training.train_step = native_training.train_step = checked_step

    original_groups = optimizer_module._get_param_groups
    @functools.wraps(original_groups)
    def groups(*args, **kwargs):
        bound = inspect.signature(original_groups).bind(*args, **kwargs)
        bound.arguments['no_weight_decay_cond'] = no_weight_decay
        result = original_groups(*bound.args, **bound.kwargs)
        for group in result:
            for parameter in group['params']:
                if hasattr(parameter, 'loop_no_weight_decay'):
                    expected = 0.0 if parameter.loop_no_weight_decay else 1.0
                    if group['wd_mult'] != expected:
                        raise RuntimeError("Wrong weight-decay group for injection parameters")
        return result
    optimizer_module._get_param_groups = groups

    original_log = npu_training.training_log
    @functools.wraps(original_log)
    def log(*args, **kwargs):
        values = inspect.signature(original_log).bind(*args, **kwargs).arguments
        state.log_step(values)
        return original_log(*args, **kwargs)
    npu_training.training_log = log

    # Both periodic saves and the final pretrain save must receive a commit marker.
    # Hook the shared underlying function; save_checkpoint_and_time delegates here.
    import megatron.training.checkpointing as checkpointing
    original_save = npu_training.save_checkpoint
    @functools.wraps(original_save)
    def save(*args, **kwargs):
        from megatron.training import get_args
        configuration = get_args()
        if configuration.async_save:
            raise ValueError('public completion markers require synchronous checkpoints')
        bound = inspect.signature(original_save).bind(*args, **kwargs).arguments
        if bound.get('non_persistent_ckpt', False):
            raise ValueError('non-persistent checkpoints are not supported')
        iteration = int(bound['iteration'])
        persistent_root = Path(configuration.save)
        persistent_directory = persistent_root/('iter_%07d'%iteration)
        rank = torch.distributed.get_rank()
        leader = int(os.environ.get('LOCAL_RANK','0'))==0
        if rank==0:
            prepare_checkpoint_directory(persistent_directory)
        torch.distributed.barrier()
        if state.plan['checkpoint_format']!='torch':
            raise ValueError('this verified streaming path requires the native torch backend')
        tracker = Path(tempfile.gettempdir())/'public-loop-trackers'/hashlib.sha256(str(persistent_root).encode()).hexdigest()[:24]/'latest_checkpointed_iteration.txt'
        tracker.parent.mkdir(parents=True,exist_ok=True)
        native_globals = original_save.__globals__
        original_tracker = native_globals.get('get_checkpoint_tracker_filename')
        if original_tracker is None:
            raise RuntimeError('native tracker function was not found in the active save implementation')
        original_torch_save = torch.save
        files = []
        @functools.wraps(original_torch_save)
        def checkpoint_save(obj, f, *save_args, **save_kwargs):
            if isinstance(f,(str,os.PathLike)):
                path=Path(f)
                try:
                    relative=str(path.relative_to(persistent_directory))
                except ValueError:
                    return original_torch_save(obj,f,*save_args,**save_kwargs)
                result,receipt=stream_native_file(original_torch_save,obj,path,*save_args,**save_kwargs)
                files.append(dict(path=relative,**receipt))
                print('[PUBLIC_CHECKPOINT_FILE] '+json.dumps({'step':iteration,'rank':rank,'path':relative,**receipt}),flush=True)
                return result
            return original_torch_save(obj,f,*save_args,**save_kwargs)
        torch.save = checkpoint_save
        native_globals['get_checkpoint_tracker_filename'] = lambda directory:str(tracker)
        try:
            result = original_save(*args,**kwargs)
        finally:
            torch.save = original_torch_save
            native_globals['get_checkpoint_tracker_filename'] = original_tracker
        publish_checkpoint_rank(persistent_directory,rank,files)
        torch.distributed.barrier()
        if leader:
            publish_checkpoint_node_parts(persistent_directory,rank//16)
        torch.distributed.barrier()
        state.checkpoint_complete(iteration,str(persistent_root))
        return result
    npu_training.save_checkpoint = native_training.save_checkpoint = checkpointing.save_checkpoint = save

    original_eval = npu_training.evaluate_and_print_results
    @functools.wraps(original_eval)
    def evaluate(*args, **kwargs):
        from megatron.core import tensor_parallel
        python_state, numpy_state = random.getstate(), np.random.get_state()
        tracker = tensor_parallel.get_cuda_rng_tracker()
        tracker_state = {name: value.clone() for name, value in tracker.get_states().items()}
        try:
            with torch.random.fork_rng(devices=[torch.npu.current_device()], device_type='npu'):
                return original_eval(*args, **kwargs)
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)
            tracker.set_states(tracker_state)
    npu_training.evaluate_and_print_results = native_training.evaluate_and_print_results = evaluate
