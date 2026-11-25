#!/usr/bin/env python3
"""Portable 8x16-device launcher; training math stays in immutable runtime snapshots."""
import argparse
import gzip
import hashlib
import importlib.metadata
import json
import math
import os
import re
from pathlib import Path
import subprocess
import sys
import tempfile
import uuid

from native_arguments import native_arguments
from data_identity import validate_snapshot

REPO = Path(__file__).resolve().parents[1]
METHODS = ('baseline', 'loop_v3', 'parcae_t2', 'smelt_b')


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8*1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def runtime_digest(root):
    digest = hashlib.sha256()
    for path in sorted(root.rglob('*.py')):
        digest.update(str(path.relative_to(root)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def load_recipe(path):
    plan = json.loads(Path(path).read_text())
    content = {k: v for k, v in plan.items() if k != 'schema_sha256'}
    expected = hashlib.sha256(json.dumps(content, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    if plan['schema_sha256'] != expected:
        raise ValueError('Recipe checksum differs; regenerate the bound recipe instead of editing its hash')
    # Native CLI/model constants are intentionally frozen for this release.
    # Reject edits that would otherwise be recorded but not applied numerically.
    fixed = {'hidden_size':1536,'sequence_length':4096,'seed':42,
             'learning_rate':.0003,'lr_decay_style':'constant','checkpoint_format':'torch'}
    for key,value in fixed.items():
        if plan.get(key) != value:
            raise ValueError('This release freezes '+key+'; extend the argument/model adapter explicitly')
    if (plan['world_size'] % plan['expert_parallel_size'] or
            plan['num_experts'] % plan['expert_parallel_size'] or
            plan['global_batch_size'] % (plan['micro_batch_size']*plan['world_size'])):
        raise ValueError('Inconsistent EP, expert count or gradient accumulation')
    visits = 2 if plan.get('core') else 1
    if plan['global_batch_size']*plan['sequence_length']*visits >= 2**31:
        raise ValueError('Worst-case per-expert INT32 counter bound exceeded')
    runtime = REPO/'runtime'
    if runtime_digest(runtime) != plan['implementation_sha256']:
        raise ValueError('runtime/ differs from the implementation pinned by this recipe')
    return plan, runtime


def verify_sources(root, commits):
    """Accept a clean pinned Git checkout or the verified public archive tree."""
    inventory = None
    for name, expected in commits.items():
        directory = root/name
        if (directory/'.git').exists():
            actual = subprocess.check_output(['git', '-C', str(directory), 'rev-parse', 'HEAD'], text=True).strip()
            if actual != expected:
                raise ValueError('Unexpected upstream commit: '+name)
            subprocess.run(['git', '-C', str(directory), 'diff', '--exit-code', '--quiet', 'HEAD'], check=True)
        else:
            if inventory is None:
                inventory = json.loads(gzip.decompress((REPO/'configs/upstream_files.sha256.json.gz').read_bytes()))
            selected = {k[len('code/'):]: v for k, v in inventory.items() if k.startswith('code/'+name+'/')}
            if not selected:
                raise ValueError('No archive source inventory for '+name)
            for relative, digest in selected.items():
                if sha256(root/relative) != digest:
                    raise ValueError('Upstream archive checksum mismatch: '+relative)


def verify_inputs(args, plan):
    if sha256(args.manifest) != plan['data_manifest_sha256']:
        raise ValueError('Manifest differs from recipe; run tools/bind_data.py for a newly prepared snapshot')
    marker = args.manifest.with_name(args.manifest.name+'.COMMITTED')
    if marker.read_text().strip() != plan['data_manifest_sha256']:
        raise ValueError('Dataset manifest is not committed')
    snapshot = json.loads(args.manifest.read_text())
    validate_snapshot(snapshot,args.manifest.parent)
    tokenizer = json.loads((REPO/'configs/data/tokenizer.lock.json').read_text())
    if sha256(args.tokenizer/'tokenizer.json') != tokenizer['files']['tokenizer.json']['sha256']:
        raise ValueError('Tokenizer differs from the pinned Qwen3 tokenizer')
    verify_sources(args.sources_root, plan['source_commits'])


def completed(save, step, plan):
    marker = save/('iter_%07d'%step)/'PUBLIC.COMPLETED.json'
    commit = marker.with_name(marker.name+'.COMMITTED')
    if not marker.is_file() or not commit.is_file():
        return False
    if commit.read_text().strip() != sha256(marker):
        raise ValueError('Checkpoint marker checksum mismatch')
    state = json.loads(marker.read_text())
    if state['schema_sha256'] != plan['schema_sha256'] or state['iteration'] != step:
        raise ValueError('Checkpoint belongs to a different recipe')
    if not state['complete'] or not state['files_fully_published'] or state['world_size'] != 128:
        raise ValueError('Checkpoint is not fully committed')
    return True


def command(args, plan, runtime, phase, save):
    events = Path(tempfile.gettempdir())/'openloop-events'/hashlib.sha256((str(args.output)+'/'+phase).encode()).hexdigest()[:24]
    result = [sys.executable, '-m', 'torch.distributed.run', '--nnodes='+str(args.nnodes),
        '--nproc-per-node='+str(args.nproc_per_node), '--node-rank='+str(args.node_rank),
        '--master-addr='+args.master_addr, '--master-port='+str(args.master_port),
        str(runtime/'training/train.py'), '--public-plan', str(args.recipe),
        '--public-manifest', str(args.manifest), '--public-cache', str(args.cache),
        '--public-run-root', str(args.output), '--public-phase', phase]
    result += native_arguments(plan, save, events, plan['train_iters'], args.tokenizer, args.cache)
    return result


def read_records(root, phase):
    records = {}
    for path in (root/'metrics/raw').glob(phase+'-*/steps-*.jsonl'):
        commit = path.with_name(path.name+'.COMMITTED')
        if commit.is_file() and commit.read_text().strip() == sha256(path):
            for line in path.read_text().splitlines():
                row = json.loads(line)
                old = records.get(row['step'])
                if old is None or row['wall_time_unix'] >= old['wall_time_unix']:
                    records[row['step']] = row
    return records


def verify_test(output, plan, immutable_json):
    records = read_records(output, 'test')
    if set(records) != set(range(1,41)):
        raise ValueError('40-step smoke-test records are incomplete')
    if not all(completed(output/'checkpoints', step, plan) for step in (32,40)):
        raise ValueError('Smoke-test checkpoints were not committed')
    for step in range(1,41):
        row = records[step]
        if not all(math.isfinite(row[key]) for key in ('lm_loss','grad_norm')):
            raise ValueError('Non-finite smoke-test loss or gradient')
    proof = {'passed': True, 'method':plan['method'], 'world_size':128,
        'schema_sha256':plan['schema_sha256'], 'steps':40}
    immutable_json(output/'TEST.PASSED.json', proof)
    print('[OPENLOOP_TEST_PASSED] '+json.dumps(proof), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', choices=METHODS, default='baseline')
    parser.add_argument('--mode', choices=('train','test'), default='train')
    parser.add_argument('--recipe', type=Path)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--tokenizer', type=Path, required=True)
    parser.add_argument('--sources-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cache', type=Path)
    parser.add_argument('--nnodes', type=int, default=int(os.getenv('NNODES', '8')))
    parser.add_argument('--nproc-per-node', type=int, default=16)
    parser.add_argument('--node-rank', type=int, default=int(os.getenv('NODE_RANK','0')))
    parser.add_argument('--master-addr', default=os.getenv('MASTER_ADDR'))
    parser.add_argument('--master-port', type=int, default=int(os.getenv('MASTER_PORT','29500')))
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    args.recipe = (args.recipe or REPO/'configs/recipes'/(args.method+'-'+args.mode+'.json')).resolve()
    args.cache = (args.cache or args.output.parent/'indices').resolve()
    for key in ('manifest','tokenizer','sources_root','output'):
        setattr(args, key, getattr(args, key).resolve())
    plan, runtime = load_recipe(args.recipe)
    if plan['method'] != args.method or plan['mode'] != args.mode:
        parser.error('Method/mode and recipe differ')
    if args.nnodes != 8 or args.nproc_per_node != 16 or plan['world_size'] != 128:
        parser.error('The verified first release supports 8 nodes x16 devices')
    if not 0 <= args.node_rank < 8 or not args.master_addr:
        parser.error('Specify MASTER_ADDR/--master-addr and node rank0..7')
    if not 0 < args.master_port < 65536:
        parser.error('Use a valid rendezvous port')
    phase = 'test' if args.mode == 'test' else 'formal'
    save = args.output/'checkpoints'
    phases = [(phase, save)]
    if args.dry_run:
        print(json.dumps({'runtime':str(runtime), 'schema_sha256':plan['schema_sha256'],
            'input_and_hardware_checks_deferred':True, 'commands':[
                command(args,plan,runtime,*phase) for phase in phases]}, indent=2))
        return
    verify_inputs(args, plan)
    if args.verify_only:
        print(json.dumps({'verified':True,'recipe':str(args.recipe),'runtime':str(runtime)}))
        return
    import torch_npu
    if torch_npu.npu.device_count() != 16:
        raise RuntimeError('Each node must have 16 visible accelerator devices')
    sys.path.insert(0,str(runtime))
    from data_tools.commits import immutable_json
    args.output.mkdir(parents=True,exist_ok=True)
    if args.node_rank == 0:
        immutable_json(args.output/'configs/runtime_plan.json', plan)
    packages = {}
    for name in ('torch','torch-npu','numpy','transformers','tokenizers','tensorboard'):
        packages[name] = importlib.metadata.version(name)
    immutable_json(args.output/'environment'/('node%d-%s.json'%(args.node_rank,uuid.uuid4().hex)),
        {'python':sys.version,'packages':packages,'source_commits':plan['source_commits'],
         'implementation_sha256':plan['implementation_sha256'],'node_rank':args.node_rank})
    env = dict(os.environ)
    env['PUBLIC_MINDSPEED_LLM_ROOT'] = str(args.sources_root/'MindSpeed-LLM')
    env['PYTHONPATH'] = os.pathsep.join([str(runtime), *[str(args.sources_root/n)
        for n in ('MindSpeed-LLM','MindSpeed','Megatron-LM')], env.get('PYTHONPATH','')])
    for key, value in {'HCCL_HOST_SOCKET_PORT_RANGE':'auto','HCCL_NPU_SOCKET_PORT_RANGE':'auto',
        'HCCL_CONNECT_TIMEOUT':'600','HCCL_EXEC_TIMEOUT':'1800','OMP_NUM_THREADS':'4',
        'PYTORCH_NPU_ALLOC_CONF':'expandable_segments:True','TOKENIZERS_PARALLELISM':'false',
        'TORCH_EXTENSIONS_DIR':str(Path(tempfile.gettempdir())/'openloop-extensions'),
        'MAX_JOBS':'8','PYTHONUNBUFFERED':'1'}.items():
        env.setdefault(key,value)
    if any(save.glob('iter_*')):
        raise FileExistsError('Output directory already contains checkpoints; choose a fresh --output directory')
    print('[OPENLOOP_LAUNCH] '+json.dumps({'method':args.method,'phase':phase,
        'node_rank':args.node_rank,'save':str(save)}),flush=True)
    subprocess.run(command(args,plan,runtime,phase,save),env=env,check=True,
                   timeout=3600 if args.mode=='test' else None)
    if args.mode == 'test' and args.node_rank == 0:
        verify_test(args.output,plan,immutable_json)


if __name__ == '__main__':
    main()
