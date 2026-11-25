"""Read-only native EP8 checkpoint inference; no optimizer, DDP, or KV cache."""
import contextlib
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import tempfile

from evaluation.artifacts import read_committed


def install_router_dtype_guard():
    import torch
    from megatron.core.transformer.moe.router import TopKRouter
    def apply(module, fn, recurse=True):
        torch.nn.Module._apply(module,fn,recurse=recurse)
        if module.expert_bias is not None:
            module._buffers['expert_bias']=module.expert_bias.float()
            module._buffers['local_tokens_per_expert']=module.local_tokens_per_expert.to(
                dtype=torch.int32 if module.local_tokens_per_expert.device.type=='npu' else torch.float32)
        return module
    TopKRouter._apply=apply


class NativeEngine:
    def __init__(self, plan, checkpoint, source_root):
        import torch
        import torch_npu
        from mindspeed_llm import megatron_adaptor  # noqa:F401
        from megatron.training.initialize import initialize_megatron
        from megatron.training.training import get_model
        from megatron.training import get_args
        from megatron.core.enums import ModelType
        from megatron.core import parallel_state as ps
        from training.recurrent import install_recurrence
        initialize_megatron()
        install_router_dtype_guard()
        self.torch,self.plan,self.ps=torch,plan,ps
        self.device=torch.device('npu',torch.npu.current_device())
        self.rank=torch.distributed.get_rank()
        if torch.distributed.get_world_size()!=16:
            raise ValueError('First evaluation release is a single 16-device node with EP8')
        if ps.get_expert_model_parallel_world_size()!=plan['expert_parallel_size']:
            raise ValueError('Inference EP must match the native checkpoint; no implicit resharding')
        spec=importlib.util.spec_from_file_location('eval_native_gpt',Path(source_root)/'pretrain_gpt.py')
        upstream=importlib.util.module_from_spec(spec);spec.loader.exec_module(upstream)
        self.model=get_model(lambda pre_process=True,post_process=True:
            install_recurrence(upstream.model_provider(pre_process,post_process),plan),
            ModelType.encoder_or_decoder,wrap_with_ddp=False)[0]
        raw_model=self.model.module
        dense=sum(p.numel() for p in raw_model.parameters() if getattr(p,'allreduce',True))
        expert=sum(p.numel() for p in raw_model.parameters() if not getattr(p,'allreduce',True))
        if dense+expert*plan['expert_parallel_size']!=plan['expected_total_parameters']:
            raise ValueError('Evaluation architecture parameter count differs')
        directory=Path(checkpoint);meta=read_committed(directory/'PUBLIC.COMPLETED.json')
        if meta['schema_sha256']!=plan['schema_sha256']:
            raise ValueError('Checkpoint schema does not match selected deployed recipe')
        receipts={}
        for p in directory.glob('PUBLIC.FILES.node*.json'):
            for item in read_committed(p)['files']:receipts[item['path']]=item
        ep=ps.get_expert_model_parallel_rank()
        name='mp_rank_00_%03d/model_optim_rng.pt'%ep
        item=receipts[name]
        # Each rank stages a closed read-only model file and validates its entire SHA.
        local=Path(tempfile.gettempdir())/('openloop-eval-%s-s%d-ep%d.pt'%(meta['schema_sha256'][:12],meta['iteration'],ep))
        if self.rank<plan['expert_parallel_size']:
            h=hashlib.sha256();count=0
            with (directory/name).open('rb') as source,local.open('wb') as target:
                for block in iter(lambda:source.read(8*1024*1024),b''):
                    h.update(block);count+=len(block);target.write(block)
            if (count,h.hexdigest())!=(item['bytes'],item['sha256']):
                raise ValueError('Staged model shard does not match committed receipt')
        torch.distributed.barrier()
        state=torch.load(local,map_location='cpu',weights_only=False)
        if state['iteration']!=meta['iteration']:raise ValueError('Native model iteration differs')
        architecture=('hidden_size','num_layers','num_attention_heads','num_query_groups',
            'kv_channels','padded_vocab_size','num_experts','moe_ffn_hidden_size',
            'normalization','norm_epsilon','rotary_base','moe_router_topk',
            'moe_router_score_function','norm_topk_prob','qk_layernorm',
            'untie_embeddings_and_output_weights','max_position_embeddings')
        for field in architecture:
            if getattr(state['args'],field,None)!=getattr(get_args(),field,None):
                raise ValueError('Native architecture argument differs: '+field)
        raw_model.load_state_dict(state['model'],strict=True)
        del state
        torch.distributed.barrier()
        if self.rank<plan['expert_parallel_size']:local.unlink()
        self.model.eval();self.model.requires_grad_(False)
        self.routers=[m for m in raw_model.modules() if hasattr(m,'expert_bias') and m.expert_bias is not None]
        self.bias_digest=self._bias_hash()
        for router in self.routers:
            if router.expert_bias.dtype!=torch.float32 or router.local_tokens_per_expert.dtype!=torch.int32:
                raise TypeError('Wrapped inference router requires FP32 bias and device INT32 counters')
        sample=hashlib.sha256()
        for p in raw_model.parameters():
            sample.update(p.detach().reshape(-1)[:32].float().cpu().contiguous().numpy().tobytes())
        # TP=PP=CP=1: source ranks0..EP-1 represent the same eight physical expert shards.
        self.parameter_digest=sample.hexdigest()
        self.raw_model=raw_model
        if self.parameter_digest!=meta['rank_fingerprints'][ep]['parameters']:
            raise ValueError('Loaded parameter fingerprint differs from the training checkpoint')
        if self.bias_digest!=meta['bias_sha256']:raise ValueError('Loaded router bias differs')
        self.bank_seed,self.bank=None,None
        torch.distributed.barrier()
        if self.rank==0:
            print('[EVAL_MODEL_LOADED] '+json.dumps({'method':plan['method'],
                'step':meta['iteration'],'world_size':torch.distributed.get_world_size(),
                'expert_parallel':plan['expert_parallel_size'],'parameters_verified':True,
                'router_bias_verified':True,'optimizer_loaded':False,'kv_cache':False}),flush=True)

    def _bias_hash(self):
        h=hashlib.sha256()
        for m in self.routers:h.update(m.expert_bias.detach().float().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()

    def check_frozen(self):
        h=hashlib.sha256()
        for p in self.raw_model.parameters():
            h.update(p.detach().reshape(-1)[:32].float().cpu().contiguous().numpy().tobytes())
        if h.hexdigest()!=self.parameter_digest or self._bias_hash()!=self.bias_digest:
            raise ValueError('Evaluation modified model parameters or router bias')

    @contextlib.contextmanager
    def _noise(self, seed):
        if self.plan['method']!='parcae_t2':
            yield;return
        torch=self.torch;original=torch.nn.init.trunc_normal_
        if self.bank_seed!=seed:
            with torch.random.fork_rng(devices=[torch.npu.current_device()],device_type='npu'):
                torch.npu.manual_seed_all(seed)
                self.bank=torch.empty((4096,1,self.plan['hidden_size']),device=self.device,dtype=torch.bfloat16)
                original(self.bank,mean=0.0,std=0.02,a=-0.06,b=0.06)
            self.bank_seed=seed
        def fixed(tensor,mean=0.0,std=1.0,a=-2.0,b=2.0,generator=None):
            if tensor.ndim!=3 or tensor.shape[1:]!=self.bank.shape[1:] or (mean,std,a,b)!=(0.0,0.02,-0.06,0.06):
                raise ValueError('Unexpected stochastic initialization during inference')
            with torch.no_grad():tensor.copy_(self.bank[:tensor.shape[0]])
            return tensor
        torch.nn.init.trunc_normal_=fixed
        try:yield
        finally:torch.nn.init.trunc_normal_=original

    def _forward(self, tokens, seed):
        torch=self.torch
        ids=torch.tensor([tokens],dtype=torch.long,device=self.device)
        positions=torch.arange(len(tokens),device=self.device).unsqueeze(0)
        with torch.no_grad(),self._noise(seed):
            result=self.model(ids,positions,None,labels=None)
        return result[0]

    def forward(self, tokens, seed):
        torch=self.torch
        header=torch.tensor([1,len(tokens),seed],dtype=torch.int32,device=self.device)
        torch.distributed.broadcast(header,src=0)
        ids=torch.tensor(tokens,dtype=torch.int32,device=self.device)
        torch.distributed.broadcast(ids,src=0)
        return self._forward(tokens,seed)

    def serve(self):
        torch=self.torch
        while True:
            header=torch.empty(3,dtype=torch.int32,device=self.device)
            torch.distributed.broadcast(header,src=0)
            command,length,seed=header.cpu().tolist()
            if command==0:break
            if command!=1 or not 0<length<=4096:raise ValueError('Invalid inference command')
            tokens=torch.empty(length,dtype=torch.int32,device=self.device)
            torch.distributed.broadcast(tokens,src=0)
            result=self._forward(tokens.cpu().tolist(),seed)
            del result

    def finish(self):
        torch=self.torch
        if self.rank==0:
            torch.distributed.broadcast(torch.zeros(3,dtype=torch.int32,device=self.device),src=0)
        self.check_frozen()
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()
