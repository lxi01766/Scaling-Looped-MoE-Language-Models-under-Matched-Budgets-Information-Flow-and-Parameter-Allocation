"""Train the four fixed architectures with the public MindSpeed-LLM pretrain loop."""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--public-plan', required=True)
    parser.add_argument('--public-manifest', required=True)
    parser.add_argument('--public-cache', required=True)
    parser.add_argument('--public-run-root', required=True)
    parser.add_argument('--public-phase', required=True)
    own, remaining = parser.parse_known_args()
    sys.argv = [sys.argv[0]]+remaining
    plan = json.loads(Path(own.public_plan).read_text())

    # Install the public device adaptor before importing Megatron so CUDA-only code paths are not loaded
    import torch
    import torch_npu
    from mindspeed_llm import megatron_adaptor  # noqa: F401
    from megatron.core.enums import ModelType
    from mindspeed_llm.training.training import pretrain
    from training.recurrent import install_recurrence
    from training.instrumentation import RuntimeState, install_hooks
    from training.dataset import build_datasets

    llm_root = Path(os.environ['PUBLIC_MINDSPEED_LLM_ROOT'])
    specification = importlib.util.spec_from_file_location('public_upstream_pretrain', llm_root/'pretrain_gpt.py')
    upstream = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(upstream)

    state = RuntimeState(plan, own.public_run_root, own.public_phase)
    install_hooks(state)

    def model_provider(pre_process=True, post_process=True):
        model = upstream.model_provider(pre_process=pre_process, post_process=post_process)
        model = install_recurrence(model, plan)
        state.register_model(model)
        return model

    def dataset_provider(requested_samples):
        return build_datasets(plan, own.public_manifest, own.public_cache, requested_samples)
    dataset_provider.is_distributed = True

    class TrackedIterator:
        def __init__(self, iterator):
            self.iterator = iterator

        def __iter__(self):
            return self

        def __next__(self):
            batch = next(self.iterator)
            state.last_sample_id = int(batch['public_sample_id'][-1])
            state.last_block_id = int(batch['public_block_id'][-1])
            return batch

    def forward_step(data_iterator, model):
        return upstream.forward_step(TrackedIterator(data_iterator), model)

    print('[PUBLIC_RUNTIME] '+json.dumps({'torch': torch.__version__, 'torch_npu': torch_npu.__version__,
        'python': sys.version.split()[0], 'method': plan['method'],
        'schema_sha256': plan['schema_sha256'], 'rank': os.environ.get('RANK'),
        'source_root': str(llm_root)}), flush=True)
    pretrain(dataset_provider, model_provider, ModelType.encoder_or_decoder, forward_step)
    if state.is_writer():
        state.flush_records()
        state.publish_tensorboard(final=True)
        print('[PUBLIC_TRAIN_RETURNED] '+json.dumps({'method': plan['method'],
            'phase': own.public_phase, 'first_forward_verified': state.first_forward_verified,
            'bias_updates_in_process': state.bias_commits}), flush=True)


if __name__ == '__main__':
    main()
