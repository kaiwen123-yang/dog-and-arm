"""D006 native scene binding, cache and pregrasp state provenance. CPU only."""
import hashlib
import os
from pathlib import Path
import re
from unittest.mock import patch

import numpy as np
import native5_source as legacy
from native5_source import st,read,sha,F,R


G=Path(os.environ['G']).resolve()
DEC=read(G/'src/decision.json')
STAMP=sha(G/'src/decision.json')
ARMS=('reference','low_carry','high_carry','outboard_pregrasp','inboard_pregrasp',
      'wrist_lead','elbow_first','low_outboard_brake','high_inboard_ramp')


def validate():
    assert __debug__ and DEC['decision_id']=='IROS-D006' and DEC['allow_new_physical_jobs']
    assert DEC['allowed_simulation_only'] and not DEC['formal_tests'] and not DEC['real_hardware']
    assert DEC['source_commit']==st.rev and not os.environ['CUDA_VISIBLE_DEVICES']
    assert G==Path(DEC['run_root']) and len({R,F,G})==3 and G.parent==F.parent==R.parent
    assert DEC['previous_sha256']==sha(F/'src/decision.json') and STAMP==os.environ['DECSHA']
    assert os.environ['PYTHONDONTWRITEBYTECODE']=='1' and st.torch.get_num_threads()==1
    assert Path.cwd()==Path('/root/autodl-tmp/dog-and-arm-mm10-replan')
    for name,h in {
        'native5_source.py':'200afcc7f62f7f09e0b7dad619ad4702ccb730545b238dfd739e634eaadcbc9c',
        'native5_run.py':'7e0c84ef77d6697c0c17bd7a48e18d6ce8b21c2fd730e94aa16d0cb3b8143bd4',
        'native5_resume.py':'080c57dcf22e82352f7f649be0772ab67f9a349ce8da9812c059232eefa25306'}.items():
        assert sha(F/'src'/name)==h,name


def source(key):
    validate()
    if not isinstance(key,dict) or key['index']<40:
        meta,old=legacy.source(key)
    else:
        # All D006 roots use a different physical RNG stream from D005.
        # Reuse the D005 exclusion list, then check the complete D005 stream.
        def draw(_,counts,used):
            reserved=set(used)
            reserved.update(st.fingerprint(x) for x in st.fresh('d005-native',{'dev':40}).values())
            return st.fresh('d006-native',counts,reserved)
        with patch.object(legacy,'fresh',lambda index: fresh_scene(index,draw)):
            meta,old=legacy.source(key)
    if isinstance(key,dict):
        assert set(key)<={'index','load','arm','scale','friction','damping'}
        for field in ('arm','scale','friction','damping'):
            if field in key:meta[field]=key[field]
        assert meta['arm'] in ARMS and .1<=meta['friction']<=3.2 and .21<=meta['damping']<=.39
        assert .7<=meta['scale']<=1.
        if meta['arm']=='high_inboard_ramp':
            for s in ('pull','push'):meta['params'][s][2]*=.9
    meta.update(decision=STAMP)
    return meta,old


def fresh_scene(index,draw):
    from domain_run import split_roots
    assert 40<=index<4096
    domains,_,_=split_roots(R/'src/domain_design.csv')
    used=set(st.known()) | set(map(st.fingerprint,domains.values()))
    for k in ('geo1','geo2','sup2'):
        scenes=read(st.T/k/'plan.json')['scenes']
        used.update(map(st.fingerprint,scenes.values() if isinstance(scenes,dict) else scenes))
    for folder in (st.V,st.W):
        for path in folder.glob('*/scenes.json'):used.update(map(st.fingerprint,read(path).values()))
    used.update(map(st.fingerprint,read(R/'jobs/abc_gate/result.json').get('scenes',[])))
    return draw('d006-native',dict(dev=index+1),used)['dev-%03d'%index]


def configure(w,meta):
    # The only cache writer is D006. Old roots provide strictly read-only
    # memoized rendering keyed by exact geometry and physical state.
    assert (G/'renders').resolve()==G/'renders'
    assert (G/'renders'/meta['root']).resolve()==G/'renders'/meta['root']
    with patch.object(legacy,'F',G):
        ix=legacy.configure(w,meta)
    old=F/'renders'/meta['root']
    if old.is_dir():
        sensor=w.writer.sensors
        fallback=sensor.image
        def image(q,v):
            digest=hashlib.sha256(q.tobytes()+v.tobytes()).hexdigest()
            p=old/(str(w.tick)+'-'+digest+'.npz')
            if not p.is_file():return fallback(q,v)
            d=sensor.scratch
            d.qpos[:],d.qvel[:]=q,v
            st.mj.mj_forward(w.m,d)
            with np.load(p,allow_pickle=False) as z:return z['rgb'],z['z'],z['mask']
        sensor.image=image
    return ix


def provenance(spec,meta):
    name=spec['prefix_from']
    assert re.fullmatch(r'(?:(?:D005|D006):)?[A-Za-z0-9_-]+',name)
    gen,_,job=name.rpartition(':')
    choices={'D005':F,'D006':G}
    if not gen:
        hits=[k for k,p in choices.items() if (p/'receipts'/(job+'.json')).is_file()]
        assert len(hits)==1,(name,hits)
        gen=hits[0]
    base=choices[gen]
    d=base/'jobs'/job
    r=read(base/'receipts'/(job+'.json'))
    assert r['result_sha']==sha(d/'result.json') and r['issued_sha']==sha(d/'issued.json')
    issued=read(d/'issued.json')
    assert issued['spec_sha']==sha(d/'spec.json')
    decision=sha(base/'src/decision.json')
    assert issued.get('decision_sha',issued.get('decision'))==decision
    prior=read(d/'result.json')
    assert prior['mode']=='fork' and prior['source']==spec['source']
    assert prior['meta']==dict(meta,decision=decision)
    shared=prior['shared']
    path=Path(prior['prefix_origin']) if gen=='D006' else d/'prefix'
    path=path.resolve()
    assert path.parent.parent in {F/'jobs',G/'jobs'} and path.name=='prefix'
    assert read(path/'result.json')==shared
    origin=path.parent.parent.parent
    assert shared['meta']==dict(meta,decision=sha(origin/'src/decision.json'))
    assert sha(path/'trace.npz')==shared['trace'] and sha(path/'state.pkl.zst')==shared['state']
    assert shared['steps']==shared['tick']*10
    if 'branch_tick' in spec:assert shared['tick']==spec['branch_tick']
    return path,shared
