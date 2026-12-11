"""Equal-native-budget residual actor critic, with independent held-out multi-step WM checks."""
from .runtime10 import *
import numpy as np,torch
from torch import nn
from scripts.mm09 import common as c
torch.set_num_threads(1)
AMP=np.array([.002]*6+[.008],dtype='f')
H=(1,4,8,16,32)
def warp(j,d,cost):
    from scripts.mm08 import warp_dev as wd
    from scripts.mm07 import warp as engine
    out=R/'pairing';out.mkdir(exist_ok=True)
    inputs=read(OLD8/'L6/inputs.json');assert len(inputs['windows'])==32 and list(map(sha,inputs['windows']))==inputs['hashes']
    for src in inputs['windows']:
        p=out/Path(src).name
        try:p.symlink_to(Path(src).resolve())
        except FileExistsError:assert p.resolve()==Path(src).resolve()
    seal(out/'inputs.json',inputs)
    part=j['part']
    def reserve(name,role,b):assert b<=1200
    def settle(name,v,s,status,*args):
        if part=='native':cost['paid']+=v;cost['steps']+=s
        else:cost['warp_steps']+=v
    wd.D=out;wd.R=OLD9;wd.reserve=reserve;wd.settle=settle
    if part=='compare':
        for dep in j['parents']:
            for name,h in row(dep)['windows'].items():assert sha(out/name)==h
        engine.D=out;engine.compare();data=read(out/'windows.json')['comparisons']
        hit=sum(bool(r['passed']) for r in data if r['pair']=='native-gpu')
        write(d/'compare.json',data)
        return dict(outcome='pass' if hit>=30 else ('plateau' if hit>=24 else 'fail'),n=32,passed=hit,training_backend='native')
    wd.main(part)
    files={Path(f).stem+'-'+part+'.npz':sha(out/(Path(f).stem+'-'+part+'.npz')) for f in inputs['windows']}
    return dict(outcome='pass',windows=files,part=part)
def obs(o,w):
    # B0-T is a frozen privileged parent. These inputs do not enter B1 or B2-est.
    a=w.j.last
    return np.r_[o['p'][16:23],o['p'][39:46],o['prev'][16:23],o['oracle'][:14],
        float(a.get('both',False)),a.get('net_door_n',0.)/6,w.j.i/12,o['expert'],o['time']-o['image_t']].astype('f')
N=48
def actor():return nn.Sequential(nn.Linear(N,96),nn.Tanh(),nn.Linear(96,64),nn.Tanh(),nn.Linear(64,8))
def wm():return nn.Sequential(nn.Linear(N+7,128),nn.SiLU(),nn.Linear(128,128),nn.SiLU(),nn.Linear(128,N+4))
def episode(j,i,net,rng,limit,cost,training=False):
    from .plant10 import snapshot,scene,restore,clock_only,World,enable,n
    full=bool(j.get('full'));win=j['window'];stage=(2,4)[win]
    if full:s=None;draw=scene(dict(split='rl-full',i=i))
    else:
        z=dict(stage=stage,i=i)
        if not training and not j.get('qa'):z.update(src=f'rl-parent-{i:03}')
        s=snapshot(z);draw=s['draw']
    w=World(OLD9,draw);enable(w,.003);clock_only(w)
    try:
        o=restore(w,s) if s else w.observe()
        pre=float(o['oracle'][9]);origin=w.j.i;start=w.tick
        log=[];peak=[];old=w.j.observe
        def meter(*a,**k):
            v=old(*a,**k);peak.append(w.j.last['net_door_n']);return v
        w.j.observe=meter
        result=False;control=j.get('control','learned')
        while len(log)<limit and not o['done']:
            x=obs(o,w);assert x.shape==(N,);ph=w.j.i
            active=(2<=ph<4) if win==0 else (ph==4 and np.rad2deg(o['oracle'][9]-pre)<1.)
            cmd=o['expert'].copy();raw=np.zeros(7,'f');noise=rng.normal(0,.3,7).astype('f')
            if active and control=='learned':
                with torch.no_grad():raw=net(torch.from_numpy(x))[:7].numpy()
                if training:raw=raw+noise
            if active and control=='random':raw=noise
            if control!='parent':cmd[2:]+=np.tanh(raw)*AMP
            t=o['time'];peak.clear();next_o=n.record_step(w,o,cmd,'student' if active else 'teacher',cost)
            next_x=obs(next_o,w);a=w.j.last;solved=(w.j.i>=4 if win==0 else bool(np.rad2deg(next_o['oracle'][9]-pre)>=1. and a['both'] and w.j.i>=4))
            result=bool(solved and not w.j.failure)
            terminated=bool(next_o['done'] or (result and not full))
            truncated=bool(not terminated and len(log)+1==limit)
            reward=2.*(w.j.i-ph)+5.*result-3.*bool(w.j.failure)-.1*max(0.,max(peak)-5)-.004*np.square(np.tanh(raw)).sum()
            reward+=float(5*(np.linalg.norm(o['oracle'][11:14])-a['tcp_handle_m']) if win==0 else 20*(next_o['oracle'][9]-o['oracle'][9]))
            log.append((x,raw.copy(),cmd,w.writer.arrays['high9_applied'][-1],next_x,next_o['time']-t,terminated,truncated,
               float(reward),ph,bool(a['both']),float(max(peak)),float(a['hinge_deg']),w.teacher.index,o['prev'],int(w.tick)))
            o=next_o
            if terminated:break
        if not training and full and not o['done']:raise ValueError('full bound insufficient')
        a={k:np.asarray(v) for k,v in zip(('obs','latent','requested','applied','next_obs','dt','terminated','truncated','reward','phase','contact','peak','angle','actor_phase','previous','tick'),zip(*log))}
        assert np.all(a['dt']>0) and np.max(a['dt'])<=.0200001 and len(a['obs'])==len(log)
        return a,dict(outcome='pass' if (w.j.passed if full else result) else 'fail',i=i,window=win,draw=draw['id'],task=draw['side']+str(draw['goal']),
            inherited=origin,events=w.j.i,angle=float(a['angle'][-1]),peak=float(a['peak'].max()),contact=int(a['contact'].sum()),
            full_from_start=bool(w.j.passed and start==0),terminated=bool(a['terminated'][-1]),truncated=bool(a['truncated'][-1]),
            failure=(w.j.failure or {}).get('reason'),parent='B0-T/P6-v2-3mm',control=control)
    finally:w.close()
def tensors(a):
    return [torch.as_tensor(a[k],dtype=torch.float32) for k in ('obs','latent','next_obs','reward','terminated','truncated','contact','peak')]
def fit(net,opt,model,mopt,train,hold,use_model,cost):
    x,u,y,r,done,cut,contact,peak=tensors(train)
    with torch.no_grad():
        v=net(x)[:,7];nextv=net(y)[:,7];d=r+.99*(1-done)*nextv-v;adv=torch.zeros_like(d);g=0.
        for i in reversed(range(len(x))):
            g=d[i]+.95*.99*(1-done[i])*(1-cut[i])*g;adv[i]=g
        target=adv+v;adv=(adv-adv.mean())/adv.std().clamp_min(1e-5)
        previous=net(x)[:,:7];old=-.5*((u-previous)/.3).square().sum(1)
    for _ in range(4):
        for ix in torch.randperm(len(x)).split(256):
            out=net(x[ix]);ll=-.5*((u[ix]-out[:,:7])/.3).square().sum(1)
            ratio=(ll-old[ix]).clamp(-8,8).exp()
            loss=-torch.minimum(ratio*adv[ix],ratio.clamp(.8,1.2)*adv[ix]).mean()+.5*(out[:,7]-target[ix]).square().mean()
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True);opt.step();cost['updates']+=1
    if not use_model:return []
    for _ in range(8):
        for ix in torch.randperm(len(x)).split(256):
            out=model(torch.cat((x[ix],u[ix].tanh()),1))
            loss=(out[:,:N]-(y[ix]-x[ix])).square().mean()+(out[:,N]-r[ix]).square().mean()
            loss+=nn.functional.binary_cross_entropy_with_logits(out[:,N+1:N+3],torch.stack([done[ix],contact[ix]],1))+(out[:,-1]-peak[ix]/6).square().mean()
            mopt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True);mopt.step();cost['updates']+=1
    gates=validate(model,net,hold)
    h=max([r['h'] for r in gates if r['pass']]+[0])
    if h:
        model.requires_grad_(False)
        start=x[torch.randperm(len(x))[:128]];z=start;reward=0.;alive=1.
        for tick in range(h):
            action=net(z)[:,:7].tanh();w=model(torch.cat([z,action],1))
            reward=reward+alive*(w[:,N]-.1*(w[:,-1]-1).relu());alive=alive*(1-w[:,N+1].sigmoid())*.99;z=z+w[:,:N]
        objective=-.05*reward.mean()/h
        opt.zero_grad();objective.backward();nn.utils.clip_grad_norm_(net.parameters(),.5,error_if_nonfinite=True);opt.step();cost['updates']+=1;cost['imagined']+=len(start)*h
        model.requires_grad_(True)
    return gates
@torch.no_grad()
def validate(model,net,hold):
    x,u,y,r,done,cut,contact,peak=tensors(hold);out=[]
    ending=torch.cumsum((done+cut)>0,0)
    for h in H:
        starts=torch.arange(len(x)-h+1) if len(x)>=h else torch.empty(0,dtype=torch.long)
        if h>1:starts=starts[(ending[starts+h-2]-ending[starts]+(done[starts]+cut[starts]>0).long())==0]
        if not len(starts):break
        z=x[starts];parent=z.clone();policy=z.clone();base=0.;gain=0.
        for k in range(h):
            q=model(torch.cat([z,u[starts+k].tanh()],1));z=z+q[:,:N]
            f=model(torch.cat([parent,torch.zeros(len(z),7)],1));parent=parent+f[:,:N];base=base+f[:,N]
            v=model(torch.cat([policy,net(policy)[:,:7].tanh()],1));policy=policy+v[:,:N];gain=gain+v[:,N]
        last=starts+h-1;error=(z-y[last]).square().mean(1);reference=(x[starts]-y[last]).square().mean(1)
        ce=((q[:,N+2]>0)!=contact[last].bool()).float();te=((q[:,N+1]>0)!=done[last].bool()).float()
        fe=abs(q[:,-1]*6-peak[last]);distance=torch.linalg.norm(x[starts,32:35],dim=1)
        strata={'free':distance>.12,'near':(distance<=.12)&(contact[starts]==0),'touch':(contact[starts]==0)&(contact[last]==1),
                'opening':(contact[last]==1)&(x[last,37]>=4/12),'loss':(contact[starts]==1)&(contact[last]==0)}
        detail={k:dict(n=int(m.sum()),mse=float(error[m].mean()),contact=float(ce[m].mean()),force_mae_N=float(fe[m].mean())) for k,m in strata.items() if m.any()}
        ok=len(last)>=32 and error.mean()<reference.mean() and ce.mean()<.1 and te.mean()<.05 and fe.mean()<.5 and gain.mean()>=base.mean()
        out.append({'h':h,'n':len(last),'pass':bool(ok),'mse':float(error.mean()),'persistence':float(reference.mean()),'termination_error':float(te.mean()),'parent_gain':float((gain-base).mean()),'strata':detail})
        if not ok:break
    return out
def handle(j,d,cost):
    if j['kind']=='warp':return warp(j,d,cost)
    from .plant10 import save_np
    seed=j['seed'];rng=np.random.default_rng(seed);torch.manual_seed(seed);net=actor()
    if j['kind']=='rl_eval':
        if j.get('model'):
            pkg=torch.load(locked(j['model'],'deploy.pt'),map_location='cpu',weights_only=False)
            assert pkg['window']==j['window'];net.load_state_dict(pkg['actor'])
        data,res=episode(j,j['i'],net,rng,j['bound'],cost)
        save_np(d/'transitions.npz',**data)
        return res
    model=wm();opt=torch.optim.Adam(net.parameters(),lr=2.5e-4);mopt=torch.optim.Adam(model.parameters(),lr=.001)
    parent=j.get('prev');resume=d/'resume.pt';u=0;nr=0;history=[]
    if resume.exists() or parent:
        ck=torch.load(resume if resume.exists() else locked(parent,'resume.pt'),map_location='cpu',weights_only=False)
        assert ck['window']==j['window'] and ck['seed']==seed and ck['method']==j['method']
        for m,k in [(net,'actor'),(model,'world'),(opt,'opt'),(mopt,'mopt')]:m.load_state_dict(ck[k])
        rng.bit_generator.state=ck['rng'];torch.set_rng_state(ck['torch']);u=ck['paid_to'];nr=ck['nr'];history=ck['history']
    target=j['target'];assert target-u<=j['bound'];held=[]
    while u<target:
        start=u;train=[];held=[];identities=[]
        while u<min(target,start+4096):
            hold=(nr%6==0);i=(56+nr//6%8 if hold else nr%56)
            seq,res=episode(j,i,net,rng,min((1052,300)[j['window']],target-u,start+4096-u),cost,True)
            u+=len(seq['obs']);nr+=1
            (held if hold else train).append(seq);identities.append([i,hold,len(seq['obs']),res['failure']])
        def combine(a):return {k:np.concatenate([s[k] for s in a]) for k in a[0]}
        if train and held:gates=fit(net,opt,model,mopt,combine(train),combine(held),j['method']=='wm',cost)
        elif train and sum(len(s['obs']) for s in train)>1:gates=fit(net,opt,model,mopt,combine(train),None,False,cost)
        else:gates=[]
        block=f'transitions-{u}.npz';save_np(d/block,**combine(train+held),held_start=sum(len(s['obs']) for s in train))
        history.append(dict(end=u,parts=identities,gates=gates,sha256=sha(d/block)))
        packet=dict(window=j['window'],method=j['method'],actor=net.state_dict(),seed=seed,paid_to=u,amplitudes=AMP.tolist())
        with atomic(resume) as f:torch.save(packet|dict(world=model.state_dict(),opt=opt.state_dict(),mopt=mopt.state_dict(),rng=rng.bit_generator.state,torch=torch.get_rng_state(),nr=nr,history=history),f)
        emit(d/'progress.json',paid=cost['paid'],cumulative=u,steps=cost['steps'],updates=cost['updates'],imagined=cost['imagined'])
    b=torch.load(resume,map_location='cpu',weights_only=False)
    with atomic(d/'deploy.pt') as f:torch.save({k:b[k] for k in ('window','method','actor','seed','paid_to','amplitudes')},f)
    actor().load_state_dict(torch.load(d/'deploy.pt',map_location='cpu',weights_only=False)['actor'])
    write(d/'wm-gates.json',history)
    return dict(outcome='pass',reloaded=True,cumulative=u,actor_sha=sha(d/'deploy.pt'),seed=seed,window=j['window'],method=j['method'],parent='B0-T/P6-v2-3mm',wm_admitted=max([g['h'] for r in history for g in r['gates'] if g['pass']]+[0]))
