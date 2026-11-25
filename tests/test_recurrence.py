"""CPU execution-graph tests of the real recurrent block with small fake layers."""
import ast
import math
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

import torch
from torch import nn

REPO = Path(__file__).resolve().parents[1]
source = REPO/'runtime/training/recurrent.py'
tree = ast.parse(source.read_text())
tree.body = [node for node in tree.body if not
    (isinstance(node,ast.ImportFrom) and (node.module or '').startswith('megatron'))]
env = {'TransformerBlock':nn.Module,'WrappedTensor':type('WrappedTensor',(),{}),
       'make_viewless_tensor':lambda inp,**kwargs:inp}
exec(compile(tree,str(source),'exec'),env)


class Layer(nn.Module):
    def __init__(self,physical,log):
        super().__init__()
        self.physical,self.log = physical,log
        self.amount = nn.Parameter(torch.tensor(4. if physical==0 else 0.))
        self.self_attention = types.SimpleNamespace(layer_number=physical+1)

    def forward(self,hidden_states,context=None,**kwargs):
        self.log.append((self.physical,self.self_attention.layer_number))
        return hidden_states+self.amount,context


class Injection(nn.Module):
    def __init__(self,constant=False):
        super().__init__()
        self.constant = constant

    def forward(self,state,embedded):
        return state*0+2 if self.constant else state+embedded


def block(method,constant=False):
    log = []
    sizes = (4,8,4) if method=='smelt_b' else (2,4,5)
    p,c,d = sizes
    model = env['RecurrentBlock']()
    model.config = types.SimpleNamespace(tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,context_parallel_size=1,hidden_size=2,
        layernorm_epsilon=1e-6,fp8=False,recompute_granularity=None,cpu_offloading=False)
    model.layers = nn.ModuleList([Layer(i,log) for i in range(p+c+d)])
    model.final_layernorm = nn.Identity()
    model.pre_process = True
    model.configure({'method':method,'prelude':p,'core':c,'coda':d,'executed_layers':p+2*c+d})
    if method != 'smelt_b':
        model.prelude_output_norm = nn.Identity()
        model.state_injection = Injection(constant)
    if method=='loop_v3':
        model.boundary_norm = nn.Identity()
    if method=='parcae_t2':
        model.state_projection = nn.Identity()
    return model,log,sizes


class RecurrentTests(unittest.TestCase):
    def test_parcae_has_no_prelude_to_coda_long_skip(self):
        model,_,_ = block('parcae_t2',True)
        output = model(torch.ones(3,1,2),None)
        self.assertTrue(torch.equal(output,torch.full_like(output,2.)))

    def test_loop_has_the_confirmed_long_skip(self):
        model,_,_ = block('loop_v3',True)
        output = model(torch.ones(3,1,2),None)
        self.assertTrue(torch.equal(output,torch.full_like(output,7.)))

    def test_two_visits_share_parameters_and_backpropagate_both(self):
        for method in ('loop_v3','parcae_t2','smelt_b'):
            model,log,(p,c,d) = block(method)
            value = torch.ones(3,1,2,requires_grad=True)
            model(value,None).sum().backward()
            self.assertEqual([physical for physical,_ in log],
                list(range(p))+list(range(p,p+c))*2+list(range(p+c,p+c+d)))
            self.assertEqual([logical for _,logical in log],list(range(1,p+2*c+d+1)))
            self.assertEqual([x.self_attention.layer_number for x in model.layers],list(range(1,p+c+d+1)))
            for layer in model.layers[p:p+c]:
                self.assertEqual(layer.amount.grad.item(),2*value.numel())

    def test_injection_initialization_and_mixed_precision_controls(self):
        delta = -math.log(math.sqrt(.2))
        for method in ('loop_v3','parcae_t2'):
            module = env['StateInjection'](2,method).to(dtype=torch.bfloat16)
            self.assertEqual(module.B.dtype,torch.bfloat16)
            self.assertEqual(module.dt_bias.dtype,torch.float32)
            output = module(torch.ones(1,2,dtype=torch.bfloat16),torch.ones(1,2,dtype=torch.bfloat16))
            self.assertAlmostEqual(output.float().mean().item(),math.sqrt(.2)+delta,places=2)
            self.assertTrue(all(getattr(p,'loop_no_weight_decay')==(method=='parcae_t2') for p in module.parameters()))

    def test_smelt_scales_only_attention_and_moe_updates(self):
        names = ['megatron','megatron.core','megatron.core.fusions','megatron.core.fusions.fused_bias_dropout']
        modules = {name:types.ModuleType(name) for name in names}
        modules[names[-1]].get_bias_dropout_add = lambda *args:(lambda pair,residual,p:pair[0]+(0 if pair[1] is None else pair[1])+residual)
        with patch.dict(sys.modules,modules):
            function = env['scaled_bda'](False,False,.5)
            result = function((torch.tensor(4.),torch.tensor(2.)),torch.tensor(10.),0.)
            self.assertEqual(result.item(),13.)
        model,_,(p,c,_) = block('smelt_b')
        for layer in model.layers[p:p+c]:
            self.assertEqual(layer.self_attn_bda.keywords['scale'],.5)
            self.assertEqual(layer.mlp_bda.keywords['scale'],.5)


if __name__ == '__main__':
    unittest.main()
