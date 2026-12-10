"""Replayable graph. Materialize jobs only after concrete producers have settled."""
from scripts.mm09.common import *
from scripts.mm09 import flow
from collections import Counter,defaultdict
from functools import lru_cache
import traceback
@lru_cache(32768)
def row(k):return result(k)
@lru_cache(32768)
def spec(k):return read(dst(k)/'job.json')
def fmt(base,i):return f'{base}-{i:04}'
def panel(x):
    assert len(x)==128 and len(set(r['draw'] for r in x))==128
    assert len(set(r['actor_sha'] for r in x))==1 and all(not r['physical_commands'] for r in x)
    assert Counter(r['task'] for r in x)==Counter({t:32 for t in TASKS})
    def count(field):
        vals=[sum(bool(field(r)) for r in x if r['task']==t) for t in TASKS]
        return sum(vals),min(vals)
    full,each=count(lambda r:r['full_from_start'])
    settle,least=count(lambda r:r['events']>=2 and not r['inherited'])
    grip,min_grip=count(lambda r:r['new_grip'] and r['inherited']==2)
    return dict(full=full,each=each,settle=settle,least=least,grip=grip,min_grip=min_grip,
                G3=grip>=103 and min_grip>=22,G4=full>=64 and each>=1 and settle>=126 and least>=31,
                Eng=full>=64 and each>=1,Vis=full>=39)
def clean_cohort(keys):
    values=[]
    for k in keys:
        r=row(k)
        if not r['valid']:continue
        assert r['split'] in ('train','accept','stressTrain')
        values.append(dict(job=k,kind={'clean':0,'dart':1,'dagger':2,'distill':0,'warp-transfer':3}[r['mode']],draw=r['draw'],sha=r['files']['data.npz']))
    assert values
    h=key(values);seal(R/'cohorts'/(h+'.json'),values);return h
class Graph:
    def __init__(self,q):
        self.q=q;self.code=digest_code();self.heads=read(R/'lock.json')
        self.states={};self.errors={};self.reasons={}
    def add(self,k,lane,kind,pool,bound,priority=30,**params):
        if k in self.states:return k
        if (R/'STOP').exists():return k
        if pool in C['native_conditional']:assert (R/'release'/pool).exists()
        if pool=='confirm':assert params.get('permit')
        if params.get('src'):params['snapshot_sha']=row(params['src'])['files'][params.get('snap','s02.zst')]
        heavy=kind in ('fit','visionfit','ppo','residual') or (kind=='pair' and params['part']=='gpu')
        mem={'visionfit':14000,'fit':5000,'ppo':11000,'pair':8000,'residual':2200}.get(kind,0)
        j=dict(name=k,lane=lane,kind=kind,pool=pool,bound=int(bound),priority=priority,heavy=heavy,mem=mem,
               run=ID,code=self.code,protocol=REG,inputs=key(self.heads['splits']),**params)
        self.q.register(k,pool,int(bound),j,1 if params.get('permit') else 3);self.states[k]='ready'
        return k
    def done(self,keys):
        if isinstance(keys,str):keys=[keys]
        return bool(keys) and all(self.states.get(k)=='done' for k in keys)
    def terminal(self,keys):
        return all(self.states.get(k) in ('done','failed','budget','blocked') for k in keys)
    def native(self,k,lane,mode,split,i,priority=30,pool=None,**kw):
        bound=9800 if kw.get('verify') else {2:1952,3:2752,4:3002}.get(kw.get('end'),9702)
        if kw.get('src') or mode=='old':bound={3:802,4:1052}.get(kw.get('end'),7752)
        return self.add(k,lane,'native',pool or lane,bound,priority,mode=mode,split=split,i=i,**kw)
    def movie(self,k,reason,priority=16):
        if self.done(k):self.add('film-'+k,'L6','video','io',0,priority,source=k,reason=reason)
    def train(self,k,keys,v,head,seed,u,prev=None,priority=5,**kw):
        if k not in self.states:
            cohort=clean_cohort(keys);base=row(prev)['updates'] if prev else 0
            self.add(k,'L2','fit','student',u-base,priority,variant=v,head=head,cohort=cohort,seed=seed,rung=u,prev=prev,**kw)
        return k
    def actor(self,k):
        p=row(k)
        return dict(model=k,actor_sha=p['actor_sha'],seed=p['seed'],rung=p['updates'],family=p['variant']+'-'+p['head'])
    def note(self,k,**info):
        p=R/'decisions'/(k+'.json')
        if not p.exists():emit(p,node=k,**info)
    def release(self,gate,evidence):
        p=R/'release'/gate
        if not p.exists():emit(p,gate=gate,cap=C['native_conditional'][gate],evidence=evidence,passed=True)
    def permit(self,name,models,per_model,decision):
        split='check'+name;n=SPLITS[split];path=R/'seals'/split
        keys=[v['actor_sha'] for v in models]
        if len(set(keys))!=len(keys):return
        if name in ('G3','G4') and (len(models)<2 or len(set(x['seed'] for x in models))<2):return
        packet=dict(split=split,indices=list(range(n)),actors=keys,models=models,split_sha=self.heads['splits'][split],
                    worst=per_model*n*len(keys),reason=decision)
        with self.q._write() as con:
            prior=con.execute('select manifest from openings where name=?',(name,)).fetchone()
            if prior:
                if key(json.loads(prior[0]))!=key(packet):return
            else:
                cap,paid,held=self.q.balance('confirm')
                if con.execute("select count(*) from jobs where pool='confirm' and state in ('ready','active')").fetchone()[0]:return
                if cap-paid-held<packet['worst']:
                    self.note('confirm-budget-'+name,available=cap-paid-held,needed=packet['worst']);return
                con.execute('insert into openings values(?,?)',(name,json.dumps(packet)))
        seal(path,packet);return key(packet)
    def accept(self):
        if (R/'acceptance.json').exists():return True
        root=[self.native(fmt('A0-data',i),'L1','clean','accept',i,1,stages=[2],collect=True,verify=True) for i in range(8)]
        if not self.done(root):return False
        assert all(row(k)['success'] and len(row(k)['checks'])==3 for k in root)
        model=self.train('A1-fit',root,'V1','A',1901,512,accept=True)
        if not self.done(model):return False
        evals=[self.native(fmt('A2-eval',i),'L6','student','accept',i,1,src=src,**self.actor(model)) for i,src in enumerate(root)]
        if not self.done(evals):return False
        grips=sum(row(k)['new_grip'] for k in evals)
        branch='hold' if grips<7 else 'base'
        self.note('A3',observed_grips=grips,n=8,branch=branch,source=evals,scope='offline acceptance only')
        follow=[self.native(fmt('A3-'+branch,i),'L1','student','accept',i,1,src=root[i],intervention=branch,**self.actor(model)) for i in (0,3)]
        if not self.done(follow):return False
        dis=read(R/'disconnected.json')
        assert dis['control_shell_exited'] and dis['ssh_parent_exited'] and dis['tmux'] and dis['publish_held']
        fit=row(model);assert fit['reloaded'] and fit['updates']==512
        assert all(row(k)['terminal'] and row(k)['actor_sha']==fit['actor_sha'] for k in evals+follow)
        assert min(row(k)['begin'] for k in root)>=dis['at']
        assert max(row(k)['at'] for k in evals)<=min(row(k)['begin'] for k in follow)
        data=[{a:row(k).get(a) for a in ('name','begin','at','draw','inherited','events','paid','steps','failure','actor_sha','token','files','owner')} for k in root+[model]+evals+follow]
        assert all(self.q.db.execute('select paid from attempts where token=?',(a['token'],)).fetchone()==(a['paid'],) for a in data)
        emit(R/'acceptance.json',disconnected=dis,passed=True,teacher=8,train=fit['updates'],reloaded=fit['actor_sha'],
             tested=8,grips=grips,triggered=follow,fault_tests=read(R/'preflight.json'),rows=data,hardware_commands=0)
        return True
    def advance(self):
        self.states=dict(self.q.db.execute('select job,state from jobs'));self.errors={}
        if not self.accept():return
        from scripts.mm09 import research as work
        for func in (work.start,work.students,work.corrections,work.perception,work.specialists,work.promote,work.media):
            try:func(self)
            except Exception as exc:
                why=traceback.format_exc();self.errors[func.__name__]=str(exc)[:200]
                path=R/'queue'/('graph-'+key(why)[:12]+'.json')
                if not path.exists():emit(path,route=func.__name__,trace=why)
    def unresolved(self):
        faults=self.errors.copy()
        if not (R/'acceptance.json').exists():faults['admission']='pending 8 native + fit + reload + eval + follow-up'
        for k,state in self.states.items():
            if state in ('failed','budget','blocked'):faults[k]=state
        return faults
