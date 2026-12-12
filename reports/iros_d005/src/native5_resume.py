"""D005 same-state successor. Reconstruct controller history without reintegration.

The authoritative native state is an internally sealed, hash-bound MuJoCo checkpoint
of the same source, at a public template tick before grasp. No external snapshots.
"""
import sys
import re
import os
from pathlib import Path

import numpy as np
from native5_run import st,F,read,sha,Run,spawn,source,check_prefix
from compare import raw


def parent(spec,meta):
    name=spec['prefix_from']
    assert re.fullmatch(r'[A-Za-z0-9_-]+',name)
    d=F/'jobs'/name
    receipt=read(F/'receipts'/(name+'.json'))
    assert receipt['result_sha']==sha(d/'result.json') and receipt['issued_sha']==sha(d/'issued.json')
    issued=read(d/'issued.json')
    assert issued['decision_sha']==meta['decision'] and issued['spec_sha']==sha(d/'spec.json')
    p=read(d/'result.json')
    assert p['mode']=='fork' and p['meta']==meta and p['source']==spec['source']
    block=p['shared']
    root=(d/'prefix').resolve()
    assert root.parent.parent==(F/'jobs') and root.name=='prefix'
    assert block==read(root/'result.json') and block['meta']==meta
    assert block['trace']==sha(root/'trace.npz') and block['state']==sha(root/'state.pkl.zst')
    assert block['steps']==block['tick']*10
    if 'branch_tick' in spec: assert block['tick']==spec['branch_tick']
    return root,block


def restore(run,root,block):
    # Restore physics, unchanged judge, pending teacher action, executor and sensor clock.
    a=raw(root)
    check_prefix(a,run.old,True)
    assert not np.any(a['low'][:,:2])
    s=st.n.unpack((root/'state.pkl.zst').read_bytes())
    w=run.w
    assert s['draw']==w.job and s['judge']['steps']==block['steps']
    st.n.clock_only(w)
    st.n.restore(w,s)
    assert not w.observe()['done'] and w.tick==block['tick']
    assert np.array_equal(w.d.qpos,a['qpos'][-1]) and np.array_equal(w.d.qvel,a['qvel'][-1])
    run.clock_only=True
    run.entry=block['entry']
    run.cost.update(steps=block['steps'],paid=block['tick'])
    run.hist={k:list(a[k]) for k in run.hist}
    # Replay only admitted pre-action measurements. The history is used to recover
    # the two independent actors, never to advance or override the physical solver.
    arrays=w.writer.arrays
    frames={int(row[0]):i for i,row in enumerate(a['exposure'])}
    for i in range(w.tick):
        j=frames.get(i)
        image=None if j is None else tuple(arrays[k][j] for k in ('rgb','depth','depth_valid'))
        p=arrays['proprio'][i]
        prev=arrays['action_clipped'][i-1] if i else np.zeros(23,'f')
        o=dict(p=p,prev=prev,executor=arrays['executor'][i],time=arrays['t'][i],image=image,
               image_t=arrays['image_t'][arrays['image_index'][i]])
        assert np.array_equal(np.r_[p,prev,o['executor'],o['time'],o['image_t']],a['sensor'][i])
        for actor in (run.m,run.shadow):
            assert actor.nav.obs.cursor==a['control'][i,2]
            cmd,e,ok=actor.act(o)
            assert np.array_equal(cmd.astype('f'),a['applied'][i]) and not np.any(actor.body_cmd)
            assert np.array_equal(e[:7],a['control'][i,8:15]) and ok==a['control'][i,4]
    assert not run.m.interp[0] and run.m.engage==run.shadow.engage==block['entry']['tick']
    assert run.m.nav.obs.cursor < np.flatnonzero(run.m.nav.phases==4)[0]


@st.torch.no_grad()
def main(name,home):
    assert home==F/'jobs'/name and not (home/'result.json').exists()
    spec=read(home/'spec.json')
    assert sha(home/'spec.json')==read(home/'issued.json')['spec_sha']
    assert spec['mode']=='fork'
    pairs=spec['candidates']
    assert len(pairs)==len({x['id'] for x in pairs})>0
    assert all(re.fullmatch(r'[A-Za-z0-9_-]+',x['id']) and x['id']!='prefix' for x in pairs)
    meta,old=source(spec['source'])
    st.seal(home/'native_plan.json',meta)
    root,block=parent(spec,meta)
    (home/'prefix').symlink_to(root,target_is_directory=True)
    rows=[]
    paid=0
    run=Run(home,meta,old,{})
    try:
        restore(run,root,block)
        with st.arm_interp(run.w,run.m.interp):
            for item in pairs:
                path=home/item['id']
                path.mkdir()
                row=spawn(run,path,item,spec,block['steps'],paid)
                rows.append(row)
                paid+=row['physics_steps']
    finally:
        run.close()
    st.put(home/'result.json',dict(key=name,meta=meta,source=spec['source'],rows=rows,
           physics_steps=paid,training_updates=0,shared_steps=0,reused_steps=block['steps'],
           prefix_from=spec['prefix_from'],mode=spec['mode'],shared=block,
           spec_sha=sha(home/'spec.json'),at=st.now()))


if __name__=='__main__':
    main(sys.argv[1],Path(sys.argv[2]).resolve())
