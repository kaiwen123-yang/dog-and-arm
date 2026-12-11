"""Finite event graph. All votes on immutable full cohorts; never mix experiment identities."""
from .runtime10 import *
from statistics import median
from dataclasses import asdict
from itertools import product
from math import sqrt
SEEDS=(1901,1902,1903)
HEADS=('A','Bcmd','K')
FORCE=[0,1,4,5,8,9,12,13,16,17,20,21,24,25,28,69]
OLD={t.key:t for t in matrix.grid()}
assert len(OLD)==776
def ci(n,k):
    z=1.95996398454;d=1+z*z/n;p=k/n
    a=(p+z*z/(2*n))/d;b=z*sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return [a-b,a+b]
def rank(rows):
    return (sum(r['full_from_start'] for r in rows),sum(r['new_grip'] for r in rows),
      sum(r['new_reach'] for r in rows),sum(r['grip_ms'] for r in rows),sum(r['angle_deg'] for r in rows),
      -median(r['nearest_tcp_m'] for r in rows),sum(r['dwell5_ms'] for r in rows),-median(r['station_min'] for r in rows))
def promote(a,b=None):
    return bool(a[0] or a[1] or a[2] or (b and any(a[i]>b[i]+(1e-5 if i in (5,7) else 0) for i in (5,6,7))))
def b2_gate(scores):
    return len(scores)==3 and median(r[2] for r in scores)>=64 and median(r[1] for r in scores)>=32
def wm_gate(v):
    if len(v)!=6:return False
    return any(all(r['gain']>0 and r['peak']<=r['reference_peak']+.05 and r['contact']>=r['reference_contact']*.95 for r in v if r['method']==m) for m in ('native','wm'))
ROUTES={
 'L1':('freeze / paired confirmation / Wilson card','same-progress loading control','friction and solver isolation'),
 'L2':('verified trajectory segments / cohort','restore from audited parent or fresh frame0','reduced disturbance and handback'),
 'L3':('frozen reload / conditional and frame0 / next rung','matched phase, base, arm and DAgger','family vote, data revision, three-generation limit'),
 'L4':('frozen audit / confirmation if funded','same-control truth replacement','stratified capture / matched control'),
 'L5':('matched closed loop and B2 input','target error cell acquisition','one bounded correction and re-evaluation'),
 'L6':('paired native panel / complete window promotion','preserve native and parent results','seal unqualified accelerator or WM')}
class Graph:
    def __init__(self,q):
        self.q=q;self.pin=read(R/'pin.json');self.run=key(self.pin)
        self.state={};self.notes={k:json.loads(v) for k,v in q.db.execute('select k,body from notes')}
        self.ids={};self.totals=Counter();self.qa=(R/'acceptance.json').is_file()
        self.bench=None;self.pending=False;self.original=set(OLD)
        self.refresh()
    def refresh(self):
        self.state=dict(self.q.db.execute('select job,state from jobs'))
    def done(self,k):return self.state.get(k)=='done'
    def all(self,ks):return bool(ks) and all(self.done(k) for k in ks)
    def closed(self,ks):return bool(ks) and all(self.state.get(k) in ('done','failed','budget') for k in ks)
    def note(self,k,**value):
        if k not in self.notes:
            x=dict(at=now(),**value)
            self.q.db.execute('insert or ignore into notes(k,body) values(?,?)',(k,json.dumps(x,ensure_ascii=False,default=lambda z:z.tolist())))
            self.notes[k]=x;write(R/'events'/(k+'.json'),x);event(self.q,k,'decision',**value)
        return self.notes[k]
    def add(self,k,lane,kind,bound=0,priority=20,parents=(),gpu=False,camera=False,pool=None,**opts):
        if k in self.state:return k
        if parents and not self.all(parents):return k
        assert k.isascii() and '/' not in k and '..' not in k
        inputs={p:row(p)['id'] for p in parents}
        base=dict(name=k,kind=kind,lane=lane,pool=pool or (lane if bound else 'io'),bound=bound,
              priority=priority,parents=list(parents),input_hashes=dict(lock=self.pin['lock'],pin=self.run,parents=key(inputs)),
              code=self.pin['code'],camera=camera,gpu=gpu,original=k in self.original,
              after_pass=ROUTES[lane][0],after_fail=ROUTES[lane][1],after_plateau=ROUTES[lane][2],
              after_infra_error='verify, resume on confirmed exit or OOM, otherwise isolate',terminal_status='scientific_unresolved',
              **opts)
        base['identity']=key(base)
        self.q.register(k,base['pool'],bound,base,3 if base['pool']!='confirmation' else 1)
        self.state[k]='ready'
        return k
    def guard(self,j):
        if j['pool']!='L3':return 0
        left=0
        if not j.get('first'):
            left=max(0,12388608-self.first_issued)
        if not j.get('b2') and not j.get('first'):
            left+=max(0,822912-self.b2_issued)
        return left
    def benchmark_active(self):return self.bench is not None
    def gpu_slots(self):return self.bench or self.notes.get('gpu-selection',{}).get('slots',3)
    def acceptance(self):
        tests=[self.add('qa-'+k,'L2','fault_test',priority=0) for k in ('worker','oom')]
        collects=[self.add(f'accept-{i}','L2','accept_collect',9702,1,i=i) for i in range(4)]
        if not self.all(tests+collects):return
        bank=self.add('accept-bank','L3','dataset',priority=0,parents=collects,sources=collects,qa=True)
        fit=self.add('accept-fit','L3','accept_fit',priority=0,parents=[bank],bank=bank,seed=1901,head='A',updates=512,gpu=True,clean=True)
        if not self.done(fit):return
        trials=[]
        for i in range(4):
            for assist in (False,True):
                k=self.add(f'accept-eval-{i}-{int(assist)}','L2','eval',1052,1,parents=[fit,collects[i]],model=fit,i=i,stage=2,src=collects[i],end=4,arm=assist,intervention='hold' if assist else None)
                trials.append(k)
        if not self.all(trials):return
        passed=[k for k in trials if row(k)['new_grip']];failed=[k for k in trials if not row(k)['new_grip']]
        # The independent teacher probe verifies the success route even if the fitted student never reaches.
        ctrl=self.add('accept-teacher','L2','eval',1052,0,parents=[fit,collects[0]],i=0,stage=2,src=collects[0],end=4)
        if not self.done(ctrl):return
        if row(ctrl)['new_grip']:passed.append(ctrl)
        if not passed or not failed:return
        win=passed[0];lose=failed[0]
        succ=self.add('accept-pass-follow','L2','codec',32,0,parents=[win,collects[0]],src=collects[0],stage=2,i=0,head='A')
        bad=self.add('accept-fail-follow','L2','dagger',155,0,parents=[lose,fit,collects[0]],src=collects[0],stage=2,i=0,model=fit,repair=50,fork=5)
        trans=self.add('accept-real-transition','L6','rl_eval',300,0,parents=[succ],i=0,window=1,control='zero',seed=1901,pool='RE',qa=True)
        if not self.all([succ,bad,trans]):return
        import numpy as np
        with np.load(locked(trans,'transitions.npz')) as a:
            assert a['dt'].min()>0 and (a['terminated'][-1] or a['truncated'][-1])
            assert not np.array_equal(a['obs'][-1],a['next_obs'][-1])
        result=dict(at=now(),collected=len(collects),labels=row(bank)['labels'],updates=row(fit)['cumulative'],actor_sha=row(fit)['actor_sha'],
         evaluations=len(trials),unassisted_grips=sum(row(k)['new_grip'] for k in trials[::2]),assisted_grips=sum(row(k)['new_grip'] for k in trials[1::2]),
         pass_parent=win,fail_parent=lose,follow=[succ,bad],transition_steps=row(trans)['steps'],worker_recovered=all(row(k)['recovered'] for k in tests))
        if not (R/'audit/acceptance-chain.json').exists():write(R/'audit/acceptance-chain.json',result)
        if not (R/'audit/faults-passed.json').exists() or not (R/'audit/independent.json').exists():return
        if not (R/'acceptance.json').exists():
            write(R/'acceptance.json',result);event(self.q,'acceptance','passed',**result)
        self.q.db.execute("delete from backoff where kind='gpu'");self.qa=True
    def bench_jobs(self):
        if 'gpu-selection' in self.notes:self.bench=None;return
        scores={}
        for size in (2,3,5):
            self.bench=size
            jobs=[self.add(f'bench-{size}-{i}','L3','benchmark',priority=-1,gpu=True,parents=['accept-bank'],bank='accept-bank',
                     head='A',seed=1901,updates=2048,concurrency=size,clean=True) for i in range(size)]
            if any(self.state.get(k)=='failed' for k in jobs):
                (R/'queue'/f'cancel-{size}').touch();continue
            go=R/'queue'/f'go-{size}'
            if not go.exists() and all((R/'queue'/('ready-'+k+'.json')).exists() for k in jobs):
                write(go,dict(at=now(),time=time.monotonic(),native=sum(self.q.balance(p)[1] for p in CAPS)))
            if not self.all(jobs):return
            b=read(go)
            s=self.note(f'gpu-{size}',targets_per_second=size*2048*256/max(row(k)['elapsed'] for k in jobs),
                native_per_second=(sum(self.q.balance(p)[1] for p in CAPS)-b['native'])/max(.1,time.monotonic()-b['time']),
                peak_MiB=sum(row(k)['peak_MiB'] for k in jobs),work=size*2048,inputs=row('accept-bank')['cohort'])
            scores[size]=s['targets_per_second']
        self.bench=None
        self.note('gpu-selection',slots=max(scores,key=scores.get) if scores else 2,scores=scores)
    def legacy(self):
        completed={k:row(k) for k,v in self.state.items() if v=='done' and k.startswith(('arm_','grip_','teacher_','fit_','pull_','vision_','eval_'))}
        for t in [*OLD.values(),*matrix.next_jobs(completed)]:
            if t.key in self.state:continue
            lane=dict(fit='L3',arm='L2',grip='L2',eval='L2',vision='L4',teacher='L1',pull='L1')[t.lane]
            isfit=t.lane=='fit'
            self.add(t.key,lane,'legacy',0 if isfit else t.bound,4 if t.lane=='eval' else (12 if t.key in OLD else 32),gpu=isfit,
                camera=t.lane=='vision',spec=asdict(t),i=t.i,parents=[matrix.Job('fit','factor',0,t.model).key] if t.lane=='eval' else [])
        for model in matrix.FITS:
            base=matrix.Job('fit','factor',0,model).key
            matched=self.add('match-'+model,'L3','matched',priority=11,gpu=True,parents=[base],legacy=base)
            if self.done(matched):
                for i in range(16):self.add(f'matched-{model}-{i:02}','L2','matched_eval',1052,7,parents=[matched],model=matched,stage=2,end=4,i=i)
    def l1(self):
        refs=[]
        for i in FORCE:
            p=self.add(f'force-parent-{i:03}','L1','force_source',9702,2,i=i)
            if not self.done(p) or row(p)['outcome']!='pass':continue
            for mode in range(3):
                refs.append(self.add(f'force-{mode}-{i:03}','L1','force',300,3,parents=[p],src=p,i=i,stage=3,mode=mode))
        if len(refs)<48 or not self.all(refs):return
        def get(m):return [row(f'force-{m}-{i:03}') for i in FORCE]
        a,b=get(0),get(1);pairs=[(x['at_angle']['0.2'],y['at_angle']['0.2']) for x,y in zip(a,b) if x.get('at_angle',{}).get('0.2') and y.get('at_angle',{}).get('0.2')]
        better=len(pairs)>=8 and median(y-x for x,y in pairs)<0 and sum(z['outcome']=='pass' for z in b)>=sum(z['outcome']=='pass' for z in a)
        self.note('force-initial',n=48,matched=len(pairs),delta_N=median(y-x for x,y in pairs) if pairs else None,interpolation=better,diagnostic_only=True)
        for mode in range(3 if better else 4,8):
            for i in FORCE:
                src=f'force-parent-{i:03}'
                self.add(f'force-{mode}-{i:03}','L1','force',300,17,parents=[src],src=src,stage=3,i=i,mode=mode)
        development=[t.key for t in OLD.values() if t.lane in ('teacher','pull')]
        if not self.all(development):return
        base=sum(row(k)['full_from_start'] for k in development if OLD[k].lane=='teacher')
        results={v:sum(row(k)['full_from_start'] for k in development if OLD[k].lane=='pull' and OLD[k].trial==v) for v in ('nominal','rate','lead','both')}
        trial=max(results,key=results.get)
        if better:
            check=[self.add(f'force-dev-{i:03}','L1','b0',9702,8,i=i,split='engineering',system='H',mode=1,trial=trial) for i in range(128) if i%4<2]
            if not self.closed(check):return
            improved=self.all(check) and sum(row(k)['full_from_start'] for k in check)>results[trial]
        else:improved=False
        if base<120 or results[trial]<58:
            self.note('B0-dev-fail',teacher=base,hybrid=results,route='force controls, no confirmation');return
        cfg=dict(teacher='P6-v2',navigation=self.pin['old'].get('nav',read(OLD9/'lock.json')['models']['panels/A/1702/u524288/final']),trial=trial,mode=int(improved),dev_T=base,dev_H=results,registration=self.run)
        freeze=key(cfg);seal(R/'seals/frozen-b0.json',dict(identity=freeze,config=cfg))
        for system in ('T','H'):
            u=dict(system=system,trial=trial if system=='H' else 'nominal',mode=int(improved and system=='H'),freeze=freeze)
            group=[self.add(f'confirm-{system}-{i:03}','L1','b0',9702,16,pool='confirmation',i=i,split='b0-confirm',**u) for i in range(512)]
            if not self.all(group):continue
            hits=[sum(row(k)['full_from_start'] for k in group[t::4]) for t in range(4)]
            self.note('B0-'+system,hits=hits,n=512,wilson=ci(512,sum(hits)),passed=min(hits)>=125,freeze=freeze,
                failures=[k for k in group if not row(k)['full_from_start']])
            for cell in range(8):
                for i in range(32):self.add(f'stress-{system}-{cell}-{i:02}','L1','b0',9702,70,i=i,split='mm10-stress',cell=cell,**u)
    def l2(self):
        hist=[];codec=[];snaps=[]
        for i in range(64):
            snaps.append(self.add(f'snaps-{i:02}','L2','snapshots',priority=3,i=i))
            if i>=32:continue
            for v in ('V2','V3'):
                mod=f'pilot-{v}-A-c0-r1';ref=f'history-{v}-0-{i:02}'
                for mode in range(4):
                    hist.append(self.add(f'history-{v}-{mode}-{i:02}','L2','history',2952 if not mode else 200,2,parents=[ref] if mode else [],model=mod,mode=mode,i=i,stage=2,ref=ref))
            for h in HEADS:codec.append(self.add(f'codec-{h}-{i:02}','L2','codec',64,3,i=i,stage=2,head=h))
        if not self.closed(hist+codec+snaps):return
        approved={v:all(self.done(k) and row(k)['outcome']=='pass' for k in hist if f'-{v}-2-' in k) for v in ('V2','V3')}
        self.note('history-gate',R2=approved,verified_snapshots=sum(row(k)['snapshots'] for k in snaps if self.done(k)),
          codec={h:sum(self.done(k) and row(k)['outcome']=='pass' for k in codec if '-'+h+'-' in k) for h in HEADS},tolerance=1e-7)
        first=[];extra=[]
        for st in (2,3,4,1,5,6,7,8,9,10,11):
            if st not in (2,3,4) and not self.closed(first):break
            for i in range(64):
                if not self.done(snaps[i]):continue
                for cond in range(3):
                    k=self.add(f'suffix-{st:02}-{cond}-{i:02}','L2','suffix',300,10 if st in (2,3,4) else 34,parents=[snaps[i]],stage=st,condition=cond,i=i)
                    (first if st in (2,3,4) else extra).append(k)
                    if self.done(k) and row(k)['valid']==0 and cond:
                        self.add('smaller-'+k,'L2','suffix',200,33,parents=[k],stage=st,condition=cond,i=i,smaller=True)
        if not self.closed(first):return
        # Existing P6/DAgger queries are independent of the R2 student restorer.
        sources=[k for k in first if self.done(k) and row(k)['valid']>=8]
        self.add('bank-g0','L3','dataset',priority=1,old=True,parents=sources,sources=sources)
    def panel(self,m,first=False):
        if not self.done(m):return [],[]
        keys=[]
        for st,bound in [(2,1052),(0,9702)]:
            group=[self.add(f'panel-{m}-{st}-{i:03}','L3','eval',bound,4 if first else 12,
              parents=[m],i=i,stage=st,end=4 if st else 12,model=m,split='dev',first=first) for i in range(128)]
            keys.append(group)
        return keys
    def b2(self,models,scores):
        if not b2_gate(scores) or 'visual-select' not in self.notes:return
        if 'b2-freeze' not in self.notes:
            self.note('b2-freeze',models=models,estimator=self.notes['visual-select']['model'])
        frozen=self.notes['b2-freeze']
        if frozen['models']!=models:return
        est=frozen['estimator'];pairs=[]
        for i in range(32):
            src=self.add(f'b2-parent-{i:02}','L2','b2source',9702,4,i=i)
            for m,estimate in product(models,(0,1)):
                pairs.append(self.add(f'b2-{m}-{estimate}-{i:02}','L3','b2',1052,2,parents=[src,m,est],model=m,src=src,i=i,stage=2,end=4,
                    estimator=est,estimated=bool(estimate),camera=bool(estimate),b2=True))
        if not self.all(pairs):return
        counts={m:[sum(row(f'b2-{m}-{v}-{i:02}')['new_grip'] for i in range(32)) for v in (0,1)] for m in models}
        m=max(models,key=lambda k:counts[k][1]);t,e=counts[m]
        self.note('b2-pair',hits=counts,selected=m,pass_gate=e>=16 and t-e<=8)
        if e>=16 and t-e<=8:
            for i,v in product(range(32),(0,1)):
                self.add(f'b2-full-{v}-{i:02}','L3','b2',9702,3,parents=[m,est],model=m,i=i,stage=0,split='b2dev',estimator=est,estimated=bool(v),camera=bool(v),b2=True)
        elif t-e>8:self.retarget('b2')
        else:self.dagger(m,1)
    def dagger(self,m,gen):
        if not self.done(m) or gen>3:return []
        h=row(m)['head'];seed=row(m)['seed'];jobs=[]
        for stage,i in product((2,3,4),range(32)):
            duration=(25,50,100)[(i+stage+seed)%3]
            k=f'repair-{h}-{seed}-g{gen}-{stage}-{i:02}'
            jobs.append(self.add(k,'L2','dagger',duration+105,8,parents=[m],i=i,stage=stage,model=m,fork=5,repair=duration))
        return jobs
    def l3(self):
        if not self.done('bank-g0'):return
        all_first=[];families={}
        for head in HEADS:
            bank='bank-g0';prev={};surviving=list(SEEDS)
            for gen in range(4):
                if not self.done(bank):break
                repair=False;family=[]
                for rung in (32768,65536,131072):
                    first=gen==0 and rung==32768
                    panel_scores={};models={}
                    for seed in surviving:
                        m=f'gru-{head}-{seed}-g{gen}-u{rung}';models[seed]=m
                        pr=prev.get(seed)
                        self.add(m,'L3','fit',priority=5 if first else 13,gpu=True,parents=[bank]+([pr] if pr else []),prev=pr,
                              bank=bank,seed=seed,head=head,updates=rung,focus=gen>0,clean=False)
                        short,full=self.panel(m,first)
                        if self.all(short+full):
                            a=rank([row(k) for k in short]);b=rank([row(k) for k in full])
                            score=(b[0],*a[1:])
                            self.note('panel-'+m,score=score,from_start=b,n=[128,128])
                            panel_scores[seed]=score
                        if first:all_first.append(m)
                    if len(panel_scores)<len(surviving):break
                    family=list(models.values());scores=list(panel_scores.values())
                    if len(models)==3:self.b2(family,scores)
                    alive=[]
                    for seed,score in panel_scores.items():
                        base=self.notes.get('panel-'+prev.get(seed,''),{}).get('score')
                        if promote(score,base):alive.append(seed)
                    self.note('vote-'+head+f'-{gen}-{rung}',models=family,progress=alive,scored=len(scores),plateau=not alive)
                    if first:families[head]=max(scores)
                    if not alive:
                        repair=True;break
                    if rung==131072:break
                    surviving=alive;prev=models
                if not repair:break
                fixes=[]
                for m in family:
                    for a,i in product(('phase','arm','hold','base'),range(8)):
                        self.add(f'intervene-{m}-{a}-{i}','L2','eval',1052,12,parents=[m],model=m,i=i,stage=2,end=4,intervention=a)
                    fixes+=self.dagger(m,gen+1)
                if gen==3:
                    self.note('family-stop-'+head,status='scientific_unresolved',generations=3);break
                if not self.closed(fixes):break
                valid=[k for k in fixes if self.done(k) and row(k)['valid']>=8]
                if not valid:
                    self.note('invalid-repairs-'+head+str(gen),status='scientific_unresolved');break
                bank=self.add(f'bank-{head}-g{gen+1}','L3','dataset',priority=7,parents=valid,sources=valid,old=True)
                prev={};surviving=list(SEEDS)
        if len(families)==3 and any(promote(a) for a in families.values()):
            winner=max(families,key=families.get)
            for seed in SEEDS[:2]:
                m=self.add(f'split-{winner}-{seed}','L3','fit',priority=24,gpu=True,parents=['bank-g0'],bank='bank-g0',seed=seed,head=winner,updates=32768,split_head=True)
                self.panel(m)
    def retarget(self,reason):
        plan=self.note('targeted-'+reason,source=reason,bands='reacquire near and grasp under yaw')
        for i in range(64):self.add('recapture-'+reason+f'-{i:02}','L5','capture',priority=18,camera=True,i=i+256,dist=i//4%2,yaw=i//8%4,round=1)
    def l45(self):
        groups=('template','strict','servo','residual')
        residual=self.add('b1-residual','L5','residual_fit',priority=7)
        for g in groups:
            if g=='residual' and not self.done(residual):continue
            a=[]
            for i in range(128):
                if i==32 and not self.closed(a):break
                a.append(self.add(f'b1-{g}-{i:03}','L4','b1',9702,10 if i<32 else 24,camera=True,i=i,group=g,split='engineering',
                     parents=[residual] if g=='residual' else [],residual=residual if g=='residual' else None))
            if len(a)!=128 or not self.all(a):continue
            wins=[k for k in a if row(k)['full_from_start']];miss=[k for k in a if k not in wins]
            self.note('b1-'+g,success=len(wins),n=128,early=sum(row(k)['early'] for k in a),revoked=sum(row(k)['revoked'] for k in a))
            if len(wins)>=64 and len({row(k)['task'] for k in wins})==4:
                available=self.q.balance('L4')
                card=self.note('b1-review-'+g,funded=available[0]-sum(available[1:])>=512*9702,freeze=key([row(k)['id'] for k in a]))
                if card['funded']:
                    for i in range(512):self.add(f'b1-confirm-{g}-{i:03}','L4','b1',9702,40,camera=True,i=i,group=g,split='b1-confirm',residual=residual if g=='residual' else None)
            truth=[self.add('truth-'+k,'L4','b1',9702,28,parents=[k],i=row(k)['i'],group=g,camera=True,split='engineering',oracle=True,residual=residual if g=='residual' else None) for k in miss]
            if self.all(truth):
                corrected=sum(row(k)['full_from_start'] for k in truth)
                self.note('truth-'+g,success=corrected,n=len(truth),cause='estimation' if corrected else 'controller')
                if corrected:self.retarget(g)
                else:
                    for i in range(32):self.add(f'reenter-{g}-{i:02}','L4','b1',9702,31,i=i,group='servo',camera=True,split='engineering',tighter=True)
        views=[self.add(f'view-{i:03}','L5','capture',priority=14,camera=True,i=i,yaw=(i//4)%4,dist=(i//16)%4) for i in range(512)]
        shards=[self.add(f'features-{k:02}','L5','features',priority=19,gpu=True,data='old',indices=list(range(100*k,100*k+100))) for k in range(50)]
        dev=self.add('visual-dev','L5','features',priority=18,gpu=True,data='dev',indices=list(range(64)))
        if not self.all(views+[dev]+shards):return
        new=self.add('features-new','L5','features',priority=6,gpu=True,data='new',indices=list(range(512)),parents=views,sources=views)
        if not self.done(new):return
        final=[]
        for method,seed in product(('temporal','geometric'),SEEDS[:2]):
            prev=None
            for step in (10240,20480,40960):
                name=f'vis-{method}-{seed}-{step}'
                fit=self.add(name,'L5','visual_fit',priority=8,gpu=True,parents=shards+[new]+([prev] if prev else []),method=method,seed=seed,updates=step,new=new,sources=shards,prev=prev)
                test=self.add('test-'+name,'L5','visual_test',priority=6,gpu=True,parents=[fit,dev],model=fit,sources=[dev])
                if not self.done(test):break
                for i in range(32):self.add(f'closed-{name}-{i:02}','L4','b1',9702,26,parents=[fit,test],camera=True,estimator=fit,i=i,group='servo',split='engineering')
                if row(test)['outcome']!='pass' and step==10240:self.retarget('visual')
                prev=fit
                if step==40960:final.append(test)
        if len(final)==4:
            winner=min(final,key=lambda k:sum(row(k)['mean'][:2]));self.note('visual-select',model=winner[5:],view_count=5000+row(new)['trajectories'],test=winner)
    def l6(self):
        parts=[self.add('warp-'+p,'L6','warp',1200 if p=='native' else 0,8,gpu=p=='gpu',warp=p in ('gpu','matched'),pool='RE' if p=='native' else 'io',part=p) for p in ('native','matched','gpu')]
        check=self.add('warp-check','L6','warp',priority=4,parents=parts,part='compare')
        if self.done(check):self.note('warp-verdict',n=32,passed=row(check)['passed'],route='accelerator qualified for development' if row(check)['passed']>=30 else 'isolate backend mismatch, native continues')
        refs=[self.add(f'rl-parent-{i:03}','L2','rl_source',9702,18,i=i) for i in range(128)]
        gains={};eligible={}
        for win in range(2):
            prev={};scores=[]
            for target,count,lo in [(262144,32,0),(524288,128,32),(1048576,128,128)]:
                if target==1048576 and self.notes.get('rl-window',{}).get('winner')!=win:break
                ab=[];models={};checks=[]
                for control in ('parent','zero','random'):
                    for i in range(count):
                        name=f'rl-control-{win}-{control}-{i:03}'
                        if i>=lo:self.add(name,'L6','rl_eval',(1052,300)[win],10,pool='RE',parents=[refs[i]],window=win,control=control,i=i,seed=1901+i)
                        ab.append(name)
                for method,seed in product(('native','wm'),SEEDS):
                    pr=prev.get((method,seed))
                    model=self.add(f'rl-{win}-{method}-{seed}-{target}','L6','rl_train',target-(target//2 if pr else 0),13,pool='RL',parents=[pr] if pr else ['accept-real-transition'],
                            window=win,method=method,seed=seed,target=target,prev=pr,disk=2)
                    models[(method,seed)]=model
                    if self.done(model):
                        for i in range(count):
                            checks.append(self.add(f'test-{model}-{i:03}','L6','rl_eval',(1052,300)[win],4,pool='RE',parents=[model,refs[i]],model=model,control='learned',seed=seed,i=i,window=win))
                if len(checks)<6*count or not self.all(checks+ab):break
                parent=[row(k) for k in ab[:count]]
                def measures(rows):return sum(r['outcome']=='pass' for r in rows),sum(r['contact'] for r in rows),median(r['peak'] for r in rows)
                n0,c0,f0=measures(parent);scores=[]
                for (method,seed),m in models.items():
                    n1,c1,f1=measures([row(f'test-{m}-{i:03}') for i in range(count)])
                    scores.append(dict(method=method,seed=seed,gain=n1-n0,contact=c1,peak=f1,reference_contact=c0,reference_peak=f0))
                self.note(f'rl-vote-{win}-{target}',scores=scores,n=count,reference=n0)
                if not any(s['gain']>0 and s['peak']<=f0+.05 for s in scores):break
                if target==524288 and wm_gate(scores):eligible[win]=sum(s['gain'] for s in scores)
                prev=models
                if target==1048576 and wm_gate(scores):
                    winner=max(('wm','native'),key=lambda v:sum(a['gain'] for a in scores if a['method']==v))
                    for seed,i in product(SEEDS,range(32)):
                        m=models[(winner,seed)]
                        self.add(f'rl-full-{seed}-{i:02}','L6','rl_eval',9702,6,pool='RE',parents=[m],model=m,seed=seed,window=win,i=i,full=True)
            gains[win]=scores
        if eligible and all(f'rl-vote-{w}-524288' in self.notes or (f'rl-vote-{w}-262144' in self.notes and not any(a['gain']>0 and a['peak']<=a['reference_peak']+.05 for a in self.notes[f'rl-vote-{w}-262144']['scores'])) for w in (0,1)):
            self.note('rl-window',winner=max(eligible,key=eligible.get),gains=eligible)
    def advance(self):
        self.refresh()
        if not self.qa:
            self.acceptance()
            if not self.qa:return
        self.first_issued,self.b2_issued=self.q.db.execute("""select coalesce(sum(case when json_extract(spec,'$.first') then reserve else 0 end),0),
           coalesce(sum(case when json_extract(spec,'$.b2') then reserve else 0 end),0) from jobs where pool='L3' and state in ('active','done')""").fetchone()
        self.bench_jobs()
        for fn in (self.legacy,self.l1,self.l2,self.l3,self.l45,self.l6):
            try:fn()
            except Exception as e:
                traceback.print_exc();self.note('infra-'+fn.__name__,error=str(e)[:300],route='independent lanes continue')
        for k,v in self.state.items():
            if v in ('failed','budget') and 'isolate-'+k not in self.notes:
                self.note('isolate-'+k,state=v,route='hold descendants, pursue independent candidates')
    def final(self):
        if not self.qa:return 'waiting' if (R/'audit/acceptance-chain.json').exists() else 'acceptance_blocked'
        if any(v=='failed' for v in self.state.values()) or any(k.startswith('infra-') for k in self.notes):return 'incomplete_infrastructure'
        return 'scientific_unresolved'
