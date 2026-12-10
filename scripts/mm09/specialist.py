"""Separate backend pairing and bounded residual PPO on physical arm windows."""
from scripts.mm09.common import *
import numpy as np,torch
from torch import nn
D=R/'pairing'
def pair(j,d,cost):
    from scripts.mm08 import warp_dev as mod
    mode=j['part'];D.mkdir(exist_ok=True)
    inputs=read(OLD/'L6/inputs.json')
    assert len(inputs['windows'])==32 and list(map(sha,inputs['windows']))==inputs['hashes']
    for src,h in zip(inputs['windows'],inputs['hashes']):
        link=D/Path(src).name
        try:link.symlink_to(Path(src).resolve(strict=True))
        except FileExistsError:pass
        assert sha(link)==h
    seal(D/'inputs.json',inputs)
    def reserve(name,role,n):
        assert cost['paid']+n<=j['bound']
    def settle(name,n,subs,status,*args):
        cost['paid']+=n;cost['steps']+=subs
    mod.D=D;mod.R=R;mod.reserve=reserve;mod.settle=settle
    if mode=='compare':
        for part in ['native','xml33','matched','gpu']:
            for file,h in result('pair-'+part)['windows'].items():assert sha(D/file)==h
        mod.main(mode)
        rows=read(D/'windows.json')['comparisons']
        summary=read(D/'attribution.json');write(d/'attribution.json',summary)
        return dict(pairs=96,windows=32,passed={a:sum(r['passed'] for r in rows if r['pair']==a) for a in ('native-matched','native-gpu','matched-gpu')},
                    max_tcp_mm={p:max(r['tcp_p95_mm'] for r in summary if '-'.join(r['pair'])==p) for p in ['native-xml33','xml33-matched','matched-gpu']})
    mod.main(mode)
    windows={}
    for p in inputs['windows']:
        z=D/(Path(p).stem+'-'+mode+'.npz')
        with np.load(z) as a:assert np.isfinite(a['rows']).all() and len(a['rows'])==10*len(np.load(p)['control'])
        windows[z.name]=sha(z)
    return dict(windows=windows,part=mode,count=len(windows))
def network():
    return nn.Sequential(nn.Linear(17,96),nn.Tanh(),nn.Linear(96,64),nn.Tanh(),nn.Linear(64,8))
class Transfer:
    def __init__(self,j,w):
        ck=torch.load(locked(j['specialist'],'deploy.pt'),map_location='cpu',weights_only=False)
        self.net=network();self.net.load_state_dict(ck['net']);self.phase=ck['phase'];self.step=0
    @torch.inference_mode()
    def act(self,o,clean,w):
        if w.j.i!=self.phase or self.step>=25:return clean
        a=w.teacher.arm;d=w.teacher.scratch;diff=d.site_xpos[a.handle_id]-d.site_xpos[a.grasp_id]
        x=np.r_[o['p'][16:22],o['p'][39:45],diff,o['p'][22],self.phase/12].astype('f')
        out=self.net(torch.from_numpy(x))[:7].tanh().numpy()
        y=clean.copy();y[2:]+=out*np.array([.002]*6+[.008]);self.step+=1
        return y
def train(j,d,cost):
    import mujoco as mj,mujoco_warp as mw,warp as wp
    from scripts.mm07.warp import xml
    from learning.b0.physics import ActionMap,FINGERS
    assert mj.__version__=='3.17.0'
    wp.config.kernel_cache_dir=str(D/'warp-cache');wp.init()
    stream=wp.Stream('cuda:0');wp.set_stream(stream);torch.cuda.set_stream(wp.stream_to_torch(stream))
    torch.manual_seed(1901)
    n=j['worlds'];phase=j['phase'];side=j['side'];dev=j.get('dev',False)
    net=network().cuda();opt=torch.optim.Adam(net.parameters(),lr=.00025)
    if j.get('prev'):
        ck=torch.load(locked(j['prev'],'deploy.pt'),map_location='cpu',weights_only=False)
        assert ck['phase']==phase and ck['side']==side
        net.load_state_dict(ck['net']);opt.load_state_dict(ck['opt'])
    m=mj.MjModel.from_xml_string(xml(side));mp=ActionMap(m);gm=mw.put_model(m)
    gd=mw.make_data(m,nworld=n,nconmax=192,njmax=640)
    def gpu(a):return torch.as_tensor(a,device='cuda',dtype=torch.float32)
    inputs=[]
    for k in j['sources']:
        src=result(k)
        assert (src['split'] in ('transfer','diagnostic'))==dev and src['task'].startswith(side)
        with np.load(locked(k,'warp.npz')) as a:inputs.append([a[f'{phase}_{s}'] for s in ('q','v','ctrl')])
    q0,v0,ctrl=[gpu(np.stack(v)) for v in zip(*inputs)]
    num=len(inputs);assert num>1 and (not dev or num==128)
    slot=torch.arange(n,device='cuda');idx=slot%num
    t=torch.zeros_like(idx);rng=torch.Generator(device='cuda').manual_seed(1901)
    q=wp.to_torch(gd.qpos);v=wp.to_torch(gd.qvel);u=wp.to_torch(gd.ctrl)
    qi=mp.q[16:22].tolist();vi=mp.dof[16:22].tolist();ids=mp.actuator_ids.tolist()
    tcp=m.site('p4_grasp').id;handle=mj.mj_name2id(m,mj.mjtObj.mjOBJ_SITE,j['handle'])
    assert handle>=0
    finger=[m.joint(name).qposadr.item() for name in FINGERS]
    factor=gpu(mp.scale[16:]*mp.finger_factor[16:]*np.array([.002]*6+[.008]))
    horizon=torch.full_like(t,25) if dev else torch.randint(12,26,(n,),device='cuda',generator=rng)
    q.copy_(q0[idx]);v.copy_(v0[idx]);mw.forward(gm,gd)
    with wp.ScopedStream(stream):
        with wp.ScopedCapture() as graph:mw.step(gm,gd)
    stats=[];episodes=0;tic=time.monotonic();wins=torch.zeros(n,dtype=torch.bool,device='cuda')
    pos=wp.to_torch(gd.site_xpos);warm=wp.to_torch(gd.qacc_warmstart)
    over=torch.zeros_like(wins)
    def obs():
        return torch.cat((q[:,qi],v[:,vi],pos[:,handle]-pos[:,tcp],(q[:,finger[0]]-q[:,finger[1]])[:,None],torch.full((n,1),phase/12,device='cuda')),1)
    for cycle in range(j['cycles']):
        batch=[]
        for tick in range(25):
            reset=t>=horizon
            if reset.any():
                episodes+=int(reset.sum());idx[reset]=torch.randint(num,(int(reset.sum()),),device='cuda',generator=rng)
                q[reset]=q0[idx[reset]];v[reset]=v0[idx[reset]];warm[reset]=0;t[reset]=0
                horizon[reset]=torch.randint(12,26,(int(reset.sum()),),device='cuda',generator=rng)
                mw.forward(gm,gd)
            with torch.no_grad():
                x=obs();z=net(x);mu=z[:,:7];act=mu if dev else mu+.32*torch.randn_like(mu)
                ll=-.5*((act-mu)/.32).square().sum(1);du=act.tanh()*factor
                before=torch.norm(x[:,12:15],dim=1)
                for sub in range(10):
                    target=ctrl[idx,t,sub].clone();target[:,16:]+=du
                    u[:,ids]=target;wp.capture_launch(graph.graph,stream=stream)
                    over|=(wp.to_torch(gd.overflow).reshape(n).int()&int(mw.OverflowType.ALL & ~(mw.OverflowType.ITERATIONS|mw.OverflowType.LS_ITERATIONS)))!=0
                cost['paid']+=n;cost['steps']+=10*n;t+=1
                new=obs();dist=torch.norm(new[:,12:15],dim=1);jaw=new[:,15]
                reward=20*(before-dist)-dist-.002*act.square().sum(1)-.0003*new[:,6:12].square().sum(1)
                if phase>=3:reward-=.1*(jaw-.04).abs()
                success=(dist<=.005)&(jaw<.055)&(jaw>.015) if phase>=3 else (dist<=.005)
                reward+=success.float()*.2;wins=success&~over
                batch.append((x,act,ll,z[:,7],reward,t>=horizon))
        if not torch.isfinite(q).all() or over.any():raise ValueError('nonfinite or Warp contact capacity overflow')
        if not dev:
            x,a,old,vals,reward,done=map(torch.stack,zip(*batch))
            with torch.no_grad():
                value=net(obs())[:,7];adv=torch.zeros(n,device='cuda');advantages=[]
                for l in reversed(range(25)):
                    alive=(~done[l]).float();delta=reward[l]+.99*alive*value-vals[l]
                    adv=delta+.99*.95*alive*adv;advantages.append(adv);value=vals[l]
                adv=torch.stack(advantages[::-1]);target=adv+vals;adv=(adv-adv.mean())/(adv.std()+1e-6)
            for epoch in range(4):
                pred=net(x);logp=-.5*((a-pred[:,:,:7])/.32).square().sum(-1)
                ratio=(logp-old).exp();loss=-torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv).mean()+.5*(pred[:,:,7]-target).square().mean()
                opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),.5,error_if_nonfinite=True);opt.step();cost['secondary']+=1
        stats.append(float(torch.stack([z[4] for z in batch]).mean()))
        emit(d/'progress.json',cycles=cycle+1,rate=cost['paid']/(time.monotonic()-tic),episodes=episodes,paid=cost['paid'],reward=stats[-1])
    wp.synchronize()
    with atomic(d/'deploy.pt') as f:torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),side=side,phase=phase),f)
    check=network();check.load_state_dict(torch.load(d/'deploy.pt',map_location='cpu',weights_only=False)['net'])
    return dict(worlds=n,phase=phase,side=side,actor_sha=sha(d/'deploy.pt'),reward=stats,episodes=episodes,dev=dev,
                rate=cost['paid']/(time.monotonic()-tic),wins=int(wins.sum()),denominator=n,
                goal='last-frame 5mm and jaw width 15-55mm in local contact window; development proxy only',reloaded=True)
