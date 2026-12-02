#!/bin/bash
# Read-only cache/disk checks ON cmpt046, using SSH if available or a tiny CPU-only
# Slurm step after login-node resource inspection. This never allocates a GPU.
set -euo pipefail
BASE=/tmp/tai-december-c115550802-854018
test "$(hostname -s)" = cmpt046
test -x "$BASE/venv/bin/python"
test -f "$BASE/data/cifar-10-batches-py/data_batch_1"
test -f "$BASE/work/cache/features.npz"
test -f "$BASE/work/cache/seed0/cache.npz"
df -h /tmp "$HOME"
BASE="$BASE" "$BASE/venv/bin/python" - <<'PY'
import hashlib,json,os,pathlib,shutil
import numpy as np
base=pathlib.Path(os.environ['BASE'])
feature=base/'work/cache/features.npz'
h=hashlib.sha256()
with feature.open('rb') as f:
    for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
with np.load(feature,allow_pickle=False) as z:
    print('features',z['train_x'].shape,z['test_x'].shape,'sha256',h.hexdigest())
    print('feature_metadata',str(z['metadata']))
if shutil.disk_usage('/tmp').free < 5*1024**3:
    raise RuntimeError('Need at least 5 GiB free node-local space for preserved recovery/export')
if shutil.disk_usage(pathlib.Path.home()).free < 2*1024**3:
    raise RuntimeError('Need at least 2 GiB filesystem free space; also inspect user quota before launch')
found={}
for study in list(pathlib.Path.home().glob('tai_december*'))+[base/'work']:
    # Only research-owned JSON; never read or alter Deep Learning Labs directories.
    for p in study.rglob('*.json'):
        if any(part in {'venv','site-packages','torch_home'} for part in p.parts):continue
        try:d=json.loads(p.read_text())
        except (ValueError,OSError,UnicodeError):continue
        if not isinstance(d,dict):continue
        for obj in (d,d.get('input',{})):
            if not isinstance(obj,dict):continue
            for key in ('split_seed','teacher_seed','student_seed'):
                seed=obj.get(key)
                if isinstance(seed,int):found.setdefault(key,set()).add(seed)
print('historical_seed_inventory',json.dumps({k:sorted(v) for k,v in found.items()}))
new=set(range(101,106))|set(range(201,206))|set(range(301,306))
if any(new & values for values in found.values()):
    raise RuntimeError('Proposed seed already appears in historical cluster artifacts; inspect before submitting')
print('CACHE_AND_DISK_PREFLIGHT_PASSED: user quota and current jobs must also be checked')
PY
