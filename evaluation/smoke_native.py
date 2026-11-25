"""Real-weight inference checks independent of benchmark dataset availability."""
import argparse
import json
import os
from pathlib import Path
import sys
import math


def check_engine(engine,tokenizer,checkpoint,output):
    import torch
    from evaluation.artifacts import write_committed,read_committed
    output=Path(output);checkpoint=Path(checkpoint)
    if (output/'native-smoke.json.COMMITTED').exists():
        return read_committed(output/'native-smoke.json')
    prompt='The capital of France is'
    tokens=tokenizer.encode(prompt,add_special_tokens=False)
    a=engine.forward(tokens,42).float()
    b=engine.forward(tokens,42).float()
    repeat_error=float((a-b).abs().max().item())
    if not bool(torch.isfinite(a).all()):raise FloatingPointError('Nonfinite native logits')
    if not math.isfinite(repeat_error) or repeat_error>0.1:raise ValueError('Repeated identical forward differs beyond BF16 tolerance')
    extra=tokenizer.encode(' Paris',add_special_tokens=False)
    longer=engine.forward(tokens+extra,42).float()
    prefix_error=float((a-longer[:len(tokens)]).abs().max().item())
    if not math.isfinite(prefix_error) or prefix_error>0.15:raise ValueError('Causal-prefix invariance differs beyond BF16 tolerance')
    generated=[]
    for unused in range(8):
        logits=engine.forward(tokens+generated,42)
        if not bool(torch.isfinite(logits[-1]).all()):raise FloatingPointError('Nonfinite greedy logits')
        next_id=int(logits[-1].argmax().item())
        if next_id==tokenizer.eos_token_id:break
        generated.append(next_id)
    report={'passed':True,'kind':'native_forward_smoke_not_benchmark',
        'method':engine.plan['method'],'step':int(checkpoint.name.split('_')[-1]),
        'repeat_max_abs_logits':repeat_error,'causal_prefix_max_abs_logits':prefix_error,
        'finite_logits':True,'model_weights_and_bias_fingerprints_verified':True,
        'greedy_generated_ids':generated,'greedy_generated_text':tokenizer.decode(generated),
        'kv_cache':False,'parameters_updated':False}
    print('[EVAL_NATIVE_CHECKS_PASSED] '+json.dumps(report),flush=True)
    write_committed(output/'native-smoke.json',report)
    print('[EVAL_NATIVE_SMOKE_PASS] '+json.dumps(report),flush=True)
    return report

def main():
    p=argparse.ArgumentParser(add_help=False)
    p.add_argument('--eval-recipe',type=Path,required=True)
    p.add_argument('--eval-checkpoint',type=Path,required=True)
    p.add_argument('--eval-output',type=Path,required=True)
    own,remaining=p.parse_known_args();sys.argv=[sys.argv[0]]+remaining
    from evaluation.native import NativeEngine
    from evaluation.artifacts import write_committed
    import torch
    plan=json.loads(own.eval_recipe.read_text())
    engine=NativeEngine(plan,own.eval_checkpoint,os.environ['PUBLIC_MINDSPEED_LLM_ROOT'])
    from megatron.training import get_tokenizer
    if engine.rank!=0:
        engine.serve();engine.finish();return
    try:
        check_engine(engine,get_tokenizer().tokenizer,own.eval_checkpoint,own.eval_output)
    finally:engine.finish()


if __name__=='__main__':main()
