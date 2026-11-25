import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from export_metrics import records


class MetricExportTests(unittest.TestCase):
    def test_latest_duplicate_and_phase_selection(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name,phase,stamp,loss in [('a','formal',10.,8.),('b','formal',9.,9.),('c','test',11.,7.)]:
                path = root/'metrics/raw'/name/'steps.jsonl'
                path.parent.mkdir(parents=True)
                raw = (json.dumps({'step':40,'phase':phase,'wall_time_unix':stamp,'lm_loss':loss})+'\n').encode()
                path.write_bytes(raw)
                path.with_name(path.name+'.COMMITTED').write_text(hashlib.sha256(raw).hexdigest())
            self.assertEqual(records(root)[0]['lm_loss'],8.)
            self.assertEqual(records(root,'all')[0]['lm_loss'],7.)
            (root/'metrics/raw/a/steps.jsonl').write_text('{}')
            with self.assertRaises(ValueError):
                records(root)
