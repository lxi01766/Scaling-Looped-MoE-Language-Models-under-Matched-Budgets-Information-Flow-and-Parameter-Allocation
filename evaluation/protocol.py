"""The only standalone evaluation exposed by this repository is LAMBADA."""
import json
import math
from pathlib import Path

TASK = 'lambada_openai'
DATASET = 'EleutherAI/lambada_openai'
CONFIG = 'default'
SPLIT = 'test'
FULL_SAMPLES = 5153
TASK_ENTRY = {'task': TASK, 'fewshot': 0, 'primary_metric': 'acc'}
DEFAULT_PROTOCOL = Path(__file__).resolve().parents[1]/'configs/eval/lambada.json'


def load_protocol(path=DEFAULT_PROTOCOL):
    protocol = json.loads(Path(path).read_text())
    fixed = {'version': 2, 'targets': [10000, 'final'], 'context_length': 4096,
             'seed': 42, 'smoke_limit': 2, 'split': SPLIT,
             'tasks': [TASK_ENTRY]}
    if protocol != fixed:
        raise ValueError('Only the pinned LAMBADA 0-shot test protocol is supported; '
                         'use configs/eval/lambada.json')
    return protocol


def select_data_lock(lock):
    """Reuse LAMBADA from a legacy multi-task lock without loading other data."""
    repositories = dict(lock['repositories'])
    if DATASET not in repositories:
        raise ValueError('The prepared data lock lacks LAMBADA')
    key = json.dumps([DATASET, CONFIG], separators=(',', ':'))
    snapshots = lock.get('snapshots', {})
    if key not in snapshots:
        raise ValueError('Prepare a materialized LAMBADA snapshot before device evaluation')
    return {'repositories': {DATASET: repositories[DATASET]},
            'snapshots': {key: snapshots[key]}}


def validate_result(result, smoke=False):
    if set(result['results']) != {TASK}:
        raise ValueError('Expected only LAMBADA results')
    metrics = result['results'][TASK]
    expected = 2 if smoke else FULL_SAMPLES
    if metrics.get('sample_len') != expected:
        raise ValueError('LAMBADA sample count differs from the selected smoke/full protocol')
    for name in ('perplexity,none', 'acc,none'):
        if not math.isfinite(float(metrics[name])):
            raise ValueError('Nonfinite LAMBADA metric: '+name)
    if metrics['perplexity,none'] <= 0 or not 0 <= metrics['acc,none'] <= 1:
        raise ValueError('Invalid LAMBADA probability metric')
    if result.get('configs', {}).get(TASK, {}).get('test_split', SPLIT) != SPLIT:
        raise ValueError('LAMBADA must use the pinned test split')
