"""Parameter, expanded forward-FLOP and logical-visit KV accounting for the four recipes."""
import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def parameters(p):
    d,h,m,q,kv,e,u = p['hidden_size'],p['head_dim'],p['expert_width'],p['q_heads'],p['kv_heads'],p['num_experts'],p['physical_layers']
    layer = 2*d*(q+kv)*h + d*e + 3*d*m*e + 2*d + 2*h
    extra = {'baseline':0,'loop_v3':d*d+4*d,'parcae_t2':2*d*d+3*d,'smelt_b':0}[p['method']]
    return 2*151936*d+u*layer+d+extra

def forward_flops_per_token(plan):
    """Analytical main-operator proxy; counts every shared-layer visit."""
    (d, visits) = (plan['hidden_size'], plan['executed_layers'])
    (q, kv, head) = (plan['q_heads'], plan['kv_heads'], plan['head_dim'])
    extra = {'baseline': 0, 'loop_v3': 1, 'parcae_t2': 3, 'smelt_b': 0}[plan['method']]
    linear = 2 * visits * (2 * d * (q + kv) * head + d * plan['num_experts'] + 3 * d * plan['expert_width'] * 8)
    return linear + 2 * 151936 * d + 2 * visits * q * head * (plan['sequence_length'] + 1) + 2 * extra * d * d


def summary(p):
    total = parameters(p)
    if total != p['expected_total_parameters']:
        raise ValueError('Analytical parameter count differs from verified recipe')
    flops = forward_flops_per_token(p)
    return {'method':p['method'],'physical_layers':p['physical_layers'],
        'logical_visits':p['executed_layers'],'parameters':total,
        'forward_main_operator_flops_per_token':flops,
        'training_main_operator_flops_200b_proxy':3*flops*200000000000,
        'bf16_kv_bytes_per_token':p['executed_layers']*2*p['kv_heads']*p['head_dim']*2,
        'scope':'Multiply-add=2 FLOPs;causal attention;untied output head included;shared visits counted;no elementwise/communication/recompute overhead'}


if __name__ == '__main__':
    rows=[summary(json.loads((REPO/'configs/recipes'/(name+'-train.json')).read_text()))
          for name in ('baseline','loop_v3','parcae_t2','smelt_b')]
    print(json.dumps(rows,indent=2))
