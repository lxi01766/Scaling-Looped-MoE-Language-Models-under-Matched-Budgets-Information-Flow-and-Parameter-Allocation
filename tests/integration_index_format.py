"""Compare generated bin/idx bytes to the pinned native Core builder, on CPU."""
import ast
from enum import Enum
import os
from pathlib import Path
import shutil
import struct
import sys
import tempfile

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO/'data_tools'))
from indexed import write_documents

source = Path(os.environ['TEST_MEGATRON_ROOT'])/'megatron/core/datasets/indexed_dataset.py'
tree = ast.parse(source.read_text())
selected = [n for n in tree.body if
    isinstance(n,ast.ClassDef) and n.name in {'DType','_IndexWriter','IndexedDatasetBuilder'} or
    isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='_INDEX_HEADER' for t in n.targets)]
code = 'from __future__ import annotations\n'+'\n'.join(ast.unparse(n) for n in selected)
env = {'numpy':np,'Enum':Enum,'struct':struct,'shutil':shutil,'os':os}
exec(compile(code,str(source),'exec'),env)
documents = [[151643,19,29],[65536,151935],[3]]
with tempfile.TemporaryDirectory() as temporary:
    ours,native = Path(temporary)/'ours',Path(temporary)/'native'
    write_documents(ours,documents)
    builder = env['IndexedDatasetBuilder'](str(native)+'.bin',dtype=np.int32)
    for document in documents:
        builder.add_document(document,[len(document)])
    builder.finalize(str(native)+'.idx')
    for suffix in ('.bin','.idx'):
        assert Path(str(ours)+suffix).read_bytes()==Path(str(native)+suffix).read_bytes()
print('PASS int32 token IDs above65535 and native Megatron bin/idx byte compatibility')
