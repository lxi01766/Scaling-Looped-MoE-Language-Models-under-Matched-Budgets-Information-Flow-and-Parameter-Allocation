"""Evaluate LAMBADA on one complete10k/final checkpoint, read-only on 16 devices."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
sys.path.insert(0,str(REPO/'tools'))
from tools.launch import load_recipe,verify_sources
from tools.native_arguments import native_arguments
from evaluation.inventory import inspect_checkpoint
from evaluation.protocol import DEFAULT_PROTOCOL, load_protocol


def command(a,plan,runtime):
    inference=dict(plan,micro_batch_size=1,global_batch_size=16,warmup_iters=0,
                   schedule_total_iters=1,eval_iters=0,eval_interval=0)
    native=native_arguments(inference,a.output/'unused-save',a.output/'unused-tb',1,
                            a.tokenizer,a.output/'indices')
    remove_flags={'--use-distributed-optimizer','--accumulate-allreduce-grads-in-fp32',
                  '--log-validation-ppl-to-tensorboard','--log-memory-to-tensorboard'}
    remove_pairs={'--save','--save-interval','--tensorboard-dir','--tensorboard-log-interval'}
    filtered=[];i=0
    while i<len(native):
        if native[i] in remove_flags:i+=1;continue
        if native[i] in remove_pairs:i+=2;continue
        filtered.append(native[i]);i+=1
    module='evaluation.smoke_native' if a.native_smoke else 'evaluation.run'
    cmd=[sys.executable,'-m','torch.distributed.run','--standalone','--nnodes=1',
         '--nproc-per-node=16','--module',module,'--eval-recipe',str(a.recipe),
         '--eval-checkpoint',str(a.experiment/'checkpoints'/('iter_%07d'%a.step)),
         '--eval-output',str(a.output)]
    if not a.native_smoke:
        cmd+=['--eval-suite',str(a.suite),'--eval-data-lock',str(a.data_lock)]
        if a.smoke:cmd+=['--eval-smoke']
    return cmd+filtered


def main():
    p=argparse.ArgumentParser()
    for name in ['recipe','experiment','output','sources-root','tokenizer']:
        p.add_argument('--'+name,required=True,type=Path)
    p.add_argument('--step',required=True,type=int)
    p.add_argument('--suite',type=Path,default=DEFAULT_PROTOCOL,help='Pinned LAMBADA protocol only')
    p.add_argument('--data-lock',type=Path)
    p.add_argument('--native-smoke',action='store_true')
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--dry-run',action='store_true')
    a=p.parse_args()
    for k in ['recipe','experiment','output','sources_root','tokenizer','suite']:
        setattr(a,k,getattr(a,k).resolve())
    load_protocol(a.suite)
    plan,runtime=load_recipe(a.recipe)
    if a.step not in (10000,plan['train_iters']):p.error('Approved scope is10000 and final only')
    if not a.native_smoke and a.data_lock is None:p.error('Provide the prepared LAMBADA data lock')
    if a.data_lock:a.data_lock=a.data_lock.resolve()
    if a.dry_run:
        print(json.dumps({'command':command(a,plan,runtime),'runtime':str(runtime),
            'source_world_size':plan['world_size'],'inference_world_size':16,
            'checkpoint_read_only':True},indent=2));return
    item=inspect_checkpoint(a.experiment,plan,a.step)
    if item['status']!='complete':raise ValueError('Requested checkpoint is not complete: '+json.dumps(item))
    verify_sources(a.sources_root,plan['source_commits'])
    a.output.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ)
    env['PYTHONPATH']=os.pathsep.join([str(REPO),str(runtime),*[str(a.sources_root/n)
        for n in ['MindSpeed-LLM','MindSpeed','Megatron-LM']],env.get('PYTHONPATH','')])
    env['PUBLIC_MINDSPEED_LLM_ROOT']=str(a.sources_root/'MindSpeed-LLM')
    env['PUBLIC_LOCAL_INDEX_DIR']=str(a.output/'unused-indices')
    env.setdefault('TORCH_EXTENSIONS_DIR','/tmp/openloop-eval-extensions')
    # Keep harness bootstrap statistics on CPU in this process; do not fork an
    # initialized device/collective runtime into a host-wide multiprocessing pool.
    env.setdefault('DISABLE_MULTIPROC','1')
    for k,v in {'MAX_JOBS':'8','OMP_NUM_THREADS':'4','TOKENIZERS_PARALLELISM':'false',
                'HCCL_HOST_SOCKET_PORT_RANGE':'auto','HCCL_NPU_SOCKET_PORT_RANGE':'auto'}.items():env.setdefault(k,v)
    subprocess.run(command(a,plan,runtime),env=env,check=True)


if __name__=='__main__':main()
