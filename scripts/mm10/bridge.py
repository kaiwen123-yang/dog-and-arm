"""Simulation-only adapter for MM09 artifacts. No execution at import time."""
from pathlib import Path
from contextlib import ExitStack
from unittest.mock import patch
from functools import lru_cache
from hashlib import sha256
import json
from .matrix import A,B,FITS

BASE=Path(__file__).resolve().parents[2]
PROOF=BASE/'results/multimodal/mm09_20261210'
PRIOR=Path('/root/autodl-tmp/mm09-20261210')
NEW=PRIOR.parent/'mm10-probes-20261211'

def digest(p):
    with open(p,'rb') as f:
        import hashlib
        return hashlib.file_digest(f,'sha256').hexdigest()

def check(x,msg):
    if not x:raise ValueError(msg)

@lru_cache(None)
def published():
    out={}
    for path in sorted((PROOF/'batches').glob('*/receipts.jsonl')):
        for line in path.read_text().splitlines():
            x=json.loads(line)
            if x['receipt']['verdict']=='done':
                r=x['result']
                if r['name'].startswith(('pilot-','clean-','entry-','dagger-','dart-')):
                    out[r['name']]=r
    return out

def old(k):
    obj=published()[k]
    local=json.loads((PRIOR/'jobs'/k/'result.json').read_text())
    check(local==obj,'MM09 result changed '+k)
    return obj

def preflight():
    from scripts.mm09 import common as c
    from scripts.mm09 import native
    from learning.multimodal.judge import PHASES
    check(c.R==PRIOR and native.mj.__version__=='3.3.0' and len(PHASES)==12,'plant identity')
    lock=json.loads((PROOF/'lock.json').read_text())
    check(lock==c.read(PRIOR/'lock.json') and lock['registration']==c.REG,'lock mismatch')
    for name,h in lock['inputs'].items():
        check(digest(BASE/name)==h,'changed frozen source '+name)
    for side in ('pull','push'):
        p=PRIOR/f'B/native-models/{side}.mjb'
        check(p.is_file() and digest(p)==lock['models'][side],str(p))
    check(digest(PRIOR/'A/kinematic.json')==lock['kinematic'],'kinematic')
    for split in ('train','engineering','dev'):c.draws(split)
    check(digest(c.NAV)==lock['models']['panels/A/1702/u524288/final'],'A1702')
    check(digest(c.E0)==lock['e0'],'E0')
    check(all(digest(BASE/'sim/scenes'/k)==h for k,h in lock['xml'].items()),'scene identity')
    for model in A+B:
        check(digest(c.locked(model,'deploy.pt'))==old(model)['actor_sha'],model)
    for stage,n,src in [(2,64,'clean'),(3,64,'clean'),(2,128,'entry')]:
        for i in range(n):
            name=f'{src}-{i:04}';old(name);c.locked(name,f's{stage:02}.zst')
    return dict(lock=digest(PROOF/'lock.json'),judge=len(PHASES),native=native.mj.__version__)

def members(mix):
    names=[f'clean-{i:04}' for i in range(64)]
    if mix=='mixed':
        names+=sorted(k for k,r in published().items()
            if (k.startswith('dagger-') or (k.startswith('dart-') and r['pulses']))
            and r['inherited'] in (2,3) and r['valid']>0)
    out=[]
    for k in names:
        r=old(k)
        check(r['split']=='train' and r['valid']>0,'ineligible training data '+k)
        out.append(dict(job=k,kind={'clean':0,'dart':1,'dagger':2}[r['mode']],
                        draw=r['draw'],sha=r['files']['data.npz']))
    check(set(x['kind'] for x in out)==({0,1,2} if mix=='mixed' else {0}),'missing source')
    return out

def fit(job,d,cost):
    from scripts.mm09 import common as c,student as s
    _,variant,mix,seed=job.model.split('-')
    data=members(mix);key=c.key(data)
    c.seal(d/'cohorts'/(key+'.json'),data)
    spec=dict(cohort=key,seed=int(seed),variant=variant,head='A',rung=job.bound,weighted=True,attempt=1)
    # Resolve cohort in this new folder only. locked() still resolves input data in MM09.
    with patch.object(s,'R',d):
        r=s.train(spec,d,cost)
    check(r['actor_sha']==digest(d/'deploy.pt') and r['updates']==job.bound and r['reloaded'],'fit failed')
    return r

class Gate:
    """Before switching, insist on consecutive fresh frames and low measured motion.
    This is a control ablation, not a calibrated uncertainty model.
    """
    def __init__(self):
        self.frames=0;self.stage=0;self.fresh=False;self.calm=False;self.since=0
    def read(self,fresh,ok):
        self.fresh=fresh
        if not ok:self.frames=self.since=0
    def step(self,p,e,goal,speed):
        from math import hypot,atan2,radians
        if self.stage:return
        ok=(hypot(*e[:2])<.006 and abs(atan2(e[2],e[3]))<radians(.65)
            and abs(speed)<.005 and abs(sum(a*b for a,b in zip(p[-3:],p[-6:-3])))<radians(.5))
        if not ok:
            self.frames=self.since=0
            return
        self.since+=1
        if self.fresh:self.frames+=1
        if self.since>=51 and self.frames>=11 and self.fresh:self.stage=1

def guarded(cls):
    class G(cls):
        def __init__(self,*args):
            super().__init__(*args)
            self.route=Gate()
        def control(self,a,e,visible):
            self.route.read(a['image'] is not None,visible)
            return super().control(a,e,visible)
    return G

def factors(angle,trial):
    strength=min(1.,max(0.,2.-angle))
    return 1.-(.35*strength if trial in ('both','rate') else 0.),1.-(.20*strength if trial in ('both','lead') else 0.)

def pull_control(trial,enable):
    from math import degrees
    from scripts.mm08.control import MeasuredTeacher
    class Ramp(MeasuredTeacher):
        def before(self,data):
            if self.phase!='open':
                return super().before(data)
            angle=degrees(data.qpos[self.hinge.qposadr.item()])
            f,g=factors(angle,trial)
            original=self.cfg
            try:
                self.cfg=dict(original,angle_rate_deg_s=original['angle_rate_deg_s']*f,
                              angle_lead_deg=original['angle_lead_deg']*g)
                return super().before(data)
            finally:
                self.cfg=original
    def init(world,lead):
        enable(world,lead)
        check(world.job['side']=='pull','unexpected direction')
        world.teacher.__class__=Ramp
    return init

def simulate(job,d,cost):
    from scripts.mm09 import native as n,student as s,common as c
    spec=dict(name=job.key,i=job.i,bound=job.bound,intervention=job.intervention)
    with ExitStack() as stack:
        if job.lane=='teacher':
            spec.update(mode='clean',split='engineering')
        elif job.lane=='pull':
            spec.update(mode='hybrid',split='engineering',actor_sha=c.read(PROOF/'lock.json')['models']['panels/A/1702/u524288/final'])
            if job.trial!='nominal':
                stack.enter_context(patch.object(n,'enable',pull_control(job.trial,n.enable)))
        elif job.lane=='vision':
            from scripts.mm09 import vision as vis
            spec.update(mode='engine',split='engineering',fusion='filter',actor_sha=c.read(PROOF/'lock.json')['e0'])
            if job.trial=='guard':
                stack.enter_context(patch.object(vis,'Observer',guarded(vis.Observer)))
            if job.trial=='oracle_xy':
                spec.update(replace='xy',end=2)
        else:
            m=job.model
            if m in FITS:
                fitdir=NEW/'jobs'/f'fit_factor_{m}_raw_s0_0000'
                r=c.read(fitdir/'receipt.json')
                check(r['spec']['model']==m and digest(fitdir/'deploy.pt')==r['actor_sha'],'changed model '+m)
                orig=s.locked
                def selected(k,p):
                    if k==m and p=='deploy.pt':return fitdir/p
                    return orig(k,p)
                stack.enter_context(patch.object(s,'locked',selected))
            else:r=old(m)
            split='dev' if job.trial=='dev' else 'train'
            src=('entry' if split=='dev' else 'clean')+f'-{job.i:04}'
            old(src)
            spec.update(mode='student',model=m,seed=r['seed'],actor_sha=r['actor_sha'],family=r['variant']+'-'+r['head'],
                        split=split,src=src,snap=f's{job.stage:02}.zst',rung=r['updates'],end=6 if job.stage==3 else 4)
        z=n.run(spec,d,cost)
        if job.trial=='oracle_xy':z.update(assisted=True,privileged_diagnostic=True)
        if job.lane=='vision':
            import numpy as np
            with np.load(d/'sensors.npz') as a:
                u=a['predictions'];hits=np.flatnonzero(u[:,4])
                z['first_arm_tick']=int(hits[0]) if len(hits) else None
                if len(hits):
                    j=int(hits[0])
                    with np.load(d/'motion.npz') as m:
                        z['judge_at_arm_offline']=int(m['trace'][j,1])
                        if j:z['xy_mm_before_arm_offline']=float(1000*m['force'][j*10-1,6])
        check(z['physical_commands']==0 and not z['official_score'] and z['inherited']==job.stage,'changed protocol')
        return z
