import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO/'runtime'))
from training.storage import (stream_native_file, prepare_checkpoint_directory,
    publish_checkpoint_rank, publish_checkpoint_node_parts, checkpoint_file_manifest)


class CheckpointStorageTests(unittest.TestCase):
    def test_real_torch_roundtrip_keeps_master_adam_rng_and_views(self):
        torch.manual_seed(42)
        master = torch.randn(64,17)
        state = {'model':master.to(torch.bfloat16),'master':master,'view':master[:,2:5],
            'exp_avg':torch.randn_like(master),'exp_avg_sq':torch.rand_like(master),
            'step':32,'rng':torch.get_rng_state()}
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'native.pt'
            _,receipt = stream_native_file(torch.save,state,path)
            restored = torch.load(path,weights_only=True)
            for key in ('model','master','view','exp_avg','exp_avg_sq','rng'):
                self.assertTrue(torch.equal(state[key],restored[key]))
            self.assertEqual(restored['master'].untyped_storage().data_ptr(),restored['view'].untyped_storage().data_ptr())
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),receipt['sha256'])
            self.assertEqual(path.stat().st_size,receipt['bytes'])
            with self.assertRaises(FileExistsError):
                stream_native_file(torch.save,state,path)

    def test_eight_expert_pairs_and_eight_node_manifests(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for ep in range(8):
                records = []
                for name in ('model_optim_rng.pt','distrib_optim.pt'):
                    relative = 'mp_rank_00_%03d/%s'%(ep,name)
                    _,r = stream_native_file(torch.save,{'tensor':torch.ones(8)},root/relative)
                    records.append(dict(path=relative,**r))
                publish_checkpoint_rank(root,ep,records)
            for node in range(8):
                publish_checkpoint_node_parts(root,node)
            result = checkpoint_file_manifest(root,8,'torch',8)
            self.assertEqual(result['file_count'],16)
            self.assertTrue(result['files_fully_published'])
            with self.assertRaises(ValueError):
                checkpoint_file_manifest(root,8,'torch',16)

    def test_completed_step_is_never_replaced(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)/'iter_0000250'
            prepare_checkpoint_directory(root)
            (root/'PUBLIC.COMPLETED.json.COMMITTED').write_text('a completed marker')
            with self.assertRaises(FileExistsError):
                prepare_checkpoint_directory(root)


if __name__ == '__main__':
    unittest.main()
