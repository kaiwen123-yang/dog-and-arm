from pathlib import Path
import io,sys,hashlib,json,numpy as np
from tx_model import Sense
from n6_check import load,G,F,read,sha
import effort_dynamic,effort_proxy,depth_pose
from force_run import SEEDS
from force_data import JOBS
from base64 import b64encode
weights={};sources={}
for name in ('body5','tx9','tx5','body9'):
    num=0
    for seed,(net,z) in zip(SEEDS,Sense(name,'mean').weights):
        home=(G/'jobs'/f'tx-train-{seed}' if name.startswith('tx') else JOBS/f'force-mixed-train-{seed}')
        original=home/(name+'.pt')
        ident=f'{name}.{seed}.'
        sources[ident[:-1]]=dict(sha256=sha(original),parameters=sum(p.numel() for p in net.parameters()),
            digest=read(home/'result.json')['models'][name]['final'])
        for k,q in net.state_dict().items():weights[ident+k]=q.detach().numpy()
        for k in ('mean','std'):weights[ident+k]=z[k].numpy()
examples={};samples=[]
for label in ['pitch03:pitch','pitch06:pitch','panel41_hi:policy','panel45_hi:policy']:
    meta,r,a=load(label)
    first=r['sw']
    end=np.flatnonzero(a['control'][:,3]>=6)
    stop=int(end[0]) if len(end) else len(a['sensor'])
    t=slice(first-8,stop)
    data=a['sensor'][t,:75]
    tag=label.split(':')[0]+'.'
    examples[tag+'sensor']=data
    examples[tag+'cursor']=a['aux'][t,0].astype(np.int32)
    examples[tag+'interpolated']=np.r_[np.zeros(9,dtype=np.uint8),np.ones(stop-first-1,dtype=np.uint8)]
    examples[tag+'reference']=a['aux'][t,:][:,[1,2,3,38,39,40,28,29,30,34]]
    assert data.shape==(stop-first+8,75)
    samples.append(dict(name=tag[:-1],source=label,start=first,stop_exclusive=stop,sha256=r['trace'],observations=len(data)))
def write(name,raw):
    sys.stdout.write(name+' '+hashlib.sha256(raw).hexdigest()+' '+b64encode(raw).decode()+'\n')
def pack(name,obj):
    f=io.BytesIO()
    np.savez_compressed(f,**obj)
    write(name,f.getvalue())
pack('history_weights.npz',weights)
pack('observations.npz',examples)
# Reuse the exact analytical solver and robot constants from the published project.
modules={}
for name,obj,end in [('depth_pose',depth_pose,'_CAM_TRANSLATION ='),('effort_proxy',effort_proxy,None),('effort_dynamic',effort_dynamic,'class EffortObserver:')]:
    p=Path(obj.__file__);a=p.read_text()
    if end:a=a[:a.index(end)]
    modules[name]=dict(original_sha256=sha(p),end_before=end)
    write(name+'.py',a.rstrip().encode()+b'\n')
write('lineage.json',(json.dumps(dict(weights=sources,examples=samples,modules=modules),indent=2)+'\n').encode())

