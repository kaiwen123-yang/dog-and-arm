"""Train the 2 x 3 CPU ablation on six roots, evaluate on two disjoint roots."""
from pool54 import ROOT,load,save,now,check,restrict,usage,limit,stamp,sha
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import time,os

def dataset(train):
    xx=[];yy=[];split=[]
    for r in load(ROOT/'delivery/fitdata.json')['rows']:
        if (r['env']<26)!=train:continue
        with np.load(ROOT/'snapshots'/(r['id']+'.npz')) as f:
            d=f['x']
            if sha(d.tobytes()+f['door'].tobytes())!=r['trace_sha']:raise ValueError('trace')
        # Current label for all eligible frames, mask missing 100 ms future labels.
        z=d[:,1:49].reshape(-1,8,6)
        y=d[:,-3:]
        idx=np.arange(11,len(z))
        xx.append(z[idx[:,None]-np.arange(11,-1,-1)])
        yy.append(np.c_[y[idx],y[np.minimum(idx+5,len(y)-1)]-y[idx],idx+5<len(y)])
        split.extend([r['env']]*len(idx))
    import torch
    return torch.tensor(np.concatenate(xx),dtype=torch.float32),torch.tensor(np.concatenate(yy),dtype=torch.float32),np.array(split)

def fit(c):
    check()
    import torch
    torch.set_num_threads(1)
    import torch.nn.functional as fn
    from learning54 import Estimator
    kind,seed=c
    name=f'{kind}-{seed}'
    path=ROOT/'weights'/(name+'.pt')
    result=ROOT/'delivery'/(name+'.json')
    if result.exists():
        r=load(result)
        if r['weight_sha']!=sha(path.read_bytes()) or r['source']!=source():raise ValueError('frozen model')
        return r
    x,y,tr=dataset(True);v,w,va=dataset(False)
    assert not set(tr)&set(va)
    mu=x[:,-1].mean(0)
    sd=x[:,-1].std(0).clamp_min(.005)
    torch.manual_seed(seed)
    model=Estimator(kind)
    opt=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.005)
    curve=[]
    for step in range(360):
        idx=torch.randint(len(x),(64,))
        raw=x[idx];target=y[idx]
        output=model(((raw-mu)/sd).clamp(-8,8),raw)
        err=output[:,:3]+raw[:,-1,6,3:]-target[:,:3]
        future=fn.smooth_l1_loss(output[:,3:],target[:,3:6],beta=.2,reduction='none')
        loss=fn.smooth_l1_loss(err,torch.zeros_like(err),beta=.12)+.22*(future*target[:,6:]).mean()
        if not torch.isfinite(loss):raise ValueError('loss')
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        if step%60==0 or step==359:curve.append([step+1,float(loss.detach())])
    model.eval()
    with torch.no_grad():
        z=torch.cat([model(((a-mu)/sd).clamp(-8,8),a) for a in v.split(128)])
        proxy,dyn=v[:,-1,6,:3],v[:,-1,6,3:]
        pred=dyn+z[:,:3].clamp(-1.,1.)
        score=lambda s:float(s.square().sum(-1).mean().sqrt())
        ok=w[:,6].bool()
        metrics={k:score(u-w[:,:3]) for k,u in [('proxy',proxy),('dynamics',dyn),('estimate',pred)]}
        metrics.update(change=score(z[ok,3:]-w[ok,3:6]),hold_change=score(w[ok,3:6]))
        per_root={int(i):score((pred-w[:,:3])[va==i]) for i in np.unique(va)}
    tmp=path.with_suffix('.part')
    torch.save(dict(mean=mu,std=sd,state=model.state_dict()),tmp)
    tmp.replace(path)
    r=dict(name=name,train_windows=len(x),eval_windows=len(v),train_roots=sorted(map(int,set(tr))),
        eval_roots=sorted(map(int,set(va))),params=sum(p.numel() for p in model.parameters()),
        rmse_N=metrics,by_root=per_root,curve=curve,steps=360,batch=64,source=source(),
        weight_sha=sha(path.read_bytes()),at=now())
    save(result,r)
    print(now(),name,r['rmse_N'],flush=True)
    return r

def source():
    return stamp(['src/learning54.py','src/train54.py','delivery/fitdata.json'])[0]

if __name__=='__main__':
    with restrict():
        assert load('fitdata.done.json')['count']==24
        (ROOT/'weights').mkdir(exist_ok=True)
        tasks=[(k,s) for s in (3,7,11) for k in ('plain','structured')]
        rows=[]
        while tasks:
            p=usage();time.sleep(1.5);_,a=limit(p)
            if not a['cap']:continue
            n=min(a['cap'],len(tasks))
            with ProcessPoolExecutor(max_workers=n) as pool:
                rows+=list(pool.map(fit,tasks[:n]))
            tasks=tasks[n:]
        save('delivery/training.json',dict(at=now(),items=rows,selected_seed=3,source=source()))

