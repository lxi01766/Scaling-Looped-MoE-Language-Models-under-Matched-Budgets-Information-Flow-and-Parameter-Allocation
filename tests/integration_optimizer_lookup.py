"""Pinned upstream AST + real CPU Adam mixed-dtype index regression."""
from native_optimizer_fixture import *

old = fixture()
update(old, 1)
wrong = old._get_main_param_and_optimizer_states(old.models[0])
assert wrong['param'].numel() == 24
try:
    torch.empty(257).copy_(wrong['param'])
except RuntimeError:
    pass
else:
    raise AssertionError('original mixed-dtype checkpoint failure not reproduced')
assert compat.repair_parameter_lookup(old) == 3
assert old._get_main_param_and_optimizer_states(old.models[0])['param'].numel() == 257
assert compat.repair_parameter_lookup(old) == 0
reference = fixture()
assert compat.repair_parameter_lookup(reference) == 3
for step in range(1, 7):
    update(reference, step)
saved = {'models': [p.detach().clone() for p in reference.models],
         'states': [{k: v.detach().clone() for k, v in reference._get_main_param_and_optimizer_states(p).items()}
                    for p in reference.models]}
stream = io.BytesIO()
torch.save(saved, stream)
stream.seek(0)
saved = torch.load(stream, weights_only=True)
resumed = fixture()
assert compat.repair_parameter_lookup(resumed) == 3
update(resumed, 0)  # Allocate real Adam state, like the native checkpoint loader.
with torch.no_grad():
    for param, model, state in zip(resumed.models, saved['models'], saved['states']):
        param.copy_(model)
        resumed._set_main_param_and_optimizer_states(param, state)
for step in range(7, 11):
    update(reference, step)
    update(resumed, step)
for a, b in zip(reference.models, resumed.models):
    assert torch.equal(a, b)
    for key, tensor in reference._get_main_param_and_optimizer_states(a).items():
        assert torch.equal(tensor, resumed._get_main_param_and_optimizer_states(b)[key]), key
bf16 = fixture(mixed=False)
assert compat.repair_parameter_lookup(bf16) == 0
broken = fixture()
broken.optimizer.param_groups[0]['params'] = list(reversed(broken.optimizer.param_groups[0]['params']))
try:
    compat.repair_parameter_lookup(broken)
except ValueError:
    pass
else:
    raise AssertionError('changed native shard identities accepted')
print('PASS: original mixed BF16/FP32 checkpoint shape error reproduced; pinned native builders/get/set and real Adam restore exactly through step10; pureBF16 unchanged; idempotent; bad native identity rejected. Torch='+torch.__version__)
