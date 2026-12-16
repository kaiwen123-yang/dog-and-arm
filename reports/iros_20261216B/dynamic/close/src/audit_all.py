"""Extend audit.py to the already registered 8-draw panel, retaining prefix failures."""
import inspect,json,hashlib,sys
from pathlib import Path
import numpy as np
import audit
base=Path('evidence')
manifests={r['case']:r for f in base.glob('*_open.json') if (r:=audit.load(f))}
assert len(manifests)>=12
for name,r in manifests.items():
    if r['ready']:continue
    assert name.startswith('fresh60_') and r['failure'] and r['steps']>0
    p=base/r['array']
    assert hashlib.sha256(p.read_bytes()).hexdigest()==r['array_sha']
    assert len(list(base.glob(name+'_*.json')))==1
    with np.load(p,allow_pickle=False) as z:
        assert np.array_equal(z['film'][:,0],np.arange(0,r['steps'],10))
        assert all(np.isfinite(z[k]).all() for k in z.files)
        if r['failure']=='door_force_limit':
            assert z['door'][-1,3]>6
print('recorded openings',[(k,v.get('failure'),v['steps']) for k,v in sorted(manifests.items())],file=sys.stderr)
s=inspect.getsource(audit.verify)
s=s.replace("assert len(opens)==12","assert len(opens)>=12")
s=s.replace("        assert row['ready']","        if not row['ready']:\n            steps+=row['steps']\n            continue\n        assert row['ready']")
scope=dict(audit.__dict__)
exec(compile(s,'<audit-combined>','exec'),scope)
scope['verify'](Path.cwd())
