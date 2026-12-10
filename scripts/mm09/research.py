"""Concrete L1-L6 routes. All deposits and conditional releases use immutable identities."""
from scripts.mm09.routes import *
import numpy as np
from itertools import product
def clean(i):return fmt('clean',i)
def pilot(v,h,c=0,retry=0):return f'pilot-{v}-{h}-c{c}-r{retry}'
def old(g,f,s,i,arm='raw',priority=20,**kw):
    k=f'fork-{f}-{s}-{arm}-{i:04}'
    if 'fork' in kw:k+='-t'+str(kw['fork'])
    return g.native(k,'L1','old','dev',i,priority,family=f,seed=s,rung=131072,intervention=arm,
                    actor_sha=g.heads['old_heads'][f'{f}-{s}'],end=4,**kw)
def start(g):
    for i in range(512):
        g.native(clean(i),'L1','clean','train',i,2 if i<16 else (12 if i<64 else 42),
                 collect=True,stages=list(range(1,12)) if i<64 else [2],warp_input=i<128)
    for h in ('A','B','T','Bcmd'):
        for i in range(8):g.native(fmt('codec-'+h,i),'L2','codec','diagnostic',i+8,3,head=h)
    for i in range(128):
        g.native(fmt('hybrid',i),'L4','hybrid','engineering',i,8 if i<8 else 25,actor_sha=g.heads['models']['panels/A/1702/u524288/final'])
        g.native(fmt('visible',i),'L4','visible','engineering',i,9 if i<8 else 26,actor_sha=g.heads['models']['panels/A/1702/u524288/final'])
        g.native(fmt('entry',i),'L2','entry','dev',i,45,stages=[2],end=3)
    for i in (147,239,195,166,170,128,129):
        for s in (1803,1802):
            orig=old(g,'B-local',s,i,priority=5)
            if g.done(orig):
                for t in set(row(orig)['fork_ticks']):
                    for act in ('handoff','teacher','servo'):
                        old(g,'B-local',s,i,act,18,fork=t)
        old(g,'B-local',1803,i,'teacher',7)
    for fam,seed in [('A',1803),('B-local',1802),('B-local',1803)]:
        base=[]
        for arm in ('raw','vx','wz','hold','arm','base'):
            ks=[old(g,fam,seed,i,arm,10 if i<132 else 22) for i in range(128,160)]
            if arm=='raw':base=ks;continue
            if not g.done(base+ks):continue
            def compare(group):
                x=[row(k) for k in group]
                return [sum(r['station']['5'] for r in x),sum(r['events']>=3 for r in x),
                     sum((r['failure'] or '').startswith(('unexpected_contact','grip_base_handle')) for r in x)]
            a,b=compare(base),compare(ks)
            expand=(b[0]-a[0]>=4 or b[1]-a[1]>=4) and b[2]<=a[2]
            g.note(f'pair-{fam}-{seed}-{arm}',baseline=a,intervention=b,expand=expand,fields=['station5','reach','contact'])
            if expand:
                for i in range(160,256):
                    old(g,fam,seed,i,'raw',39);old(g,fam,seed,i,arm,39)
    for t in range(4):
        if g.done(clean(t)):
            for ph in (3,4,5,6):
                for gain in (.65,.85,1.):
                    g.native(f'contact-{t}-{ph}-{gain}','L3','contact','train',t,11,src=clean(t),snap=f's{ph:02}.zst',gain=gain)
    for k in ('A2-eval-0000','A2-eval-0003','A3-hold-0000','A3-hold-0003','A0-data-0000','A0-data-0003','hybrid-0000','hybrid-0003'):
        g.movie(k,'paired acceptance or first hybrid',6)

def corrections(g):
    # Current policy labels from independent training draws, including stage-specific starts.
    models=[pilot('V1','A'),pilot('V2','Bcmd'),pilot('V3','Bcmd')]
    if not any(g.done(k) for k in models):return
    for i in range(1024):
        ph=1+(i//64)%11 if i<704 else 2
        if not g.done(clean(i%64)):continue
        model=models[(i//4)%3]
        if not g.done(model):
            if model in g.states and not g.terminal([model]):continue
            model=next(k for k in models if g.done(k))
        args=dict(src=clean(i%64),snap=f's{ph:02}.zst') if i<704 else {}
        ident=fmt('dagger',i)
        g.native(ident,'L1','dagger','train',i%64 if i<704 else 512+i,6 if i<128 else (24 if i<704 else 46),
                 collect=True,**args,**g.actor(model))
    for ph in range(1,12):
        ks=[fmt('dagger',i) for i in range((ph-1)*64,ph*64)]
        if not g.done(ks):continue
        cal=g.add('cal-'+str(ph),'L1','calibrate','io',0,4,sources=ks)
        if not g.done(cal):continue
        counts=row(cal)['counts']
        for i in range(ph-1,128,11):
            for t in range(4):
                src=(i%16)*4+t
                if counts[t][ph]<2:
                    g.note(f'empty-{t}-{ph}',reason='empty current-policy DART cell after 16 parents',eligible=counts[t][ph]);continue
                g.native(fmt('dart',4*i+t),'L1','dart','train',src,8 if ph==2 else 28,src=clean(src),snap=f's{ph:02}.zst',
                         collect=True,cal=cal,noise=(0.,.5,1.)[(i//11)%3])
    for i in range(64):
        k=fmt('dagger',64+i)
        if g.done(k) and not row(k)['new_grip']:
            for arm in ('teacher','handoff'):
                g.native(fmt('recover-'+arm,i),'L1','student','train',i,27,src=clean(i),intervention=arm,
                         fork=row(k)['fork_ticks'][0],end=4,**g.actor(spec(k)['model']))

def students(g):
    small=[clean(i) for i in range(16)]
    if not g.done(small):return
    variants=[('V1','A'),('V2','B'),('V3','B'),('V1','B'),('V2','A'),('V3','A'),('V0','A'),('V0','B')]
    pairs=variants+[(v,h) for v in ('V0','V1') for h in 'AB']+[('Servo',h) for h in 'AB']
    for ix,(v,h) in enumerate(pairs):
        if h=='B':
            raw=[fmt('codec-B',i) for i in range(8)]
            if not g.done(raw):continue
            if not all(row(k)['success'] for k in raw):
                g.note('B-local-retired',passed=sum(row(k)['success'] for k in raw),n=8,reason='measured-delta roundtrip changed the physical verdict',next='Bcmd previous applied command, same per-axis slew limit')
                h='Bcmd'
        codecs=[fmt('codec-'+h,i) for i in range(8)]
        if not g.done(codecs):continue
        if not all(row(k)['success'] for k in codecs):
            g.note('codec-stop-'+h,reason='teacher round trip failed',cases=codecs);continue
        c=int(8<=ix<12)
        if v=='Servo':
            key0=pilot('V3',h,0,1)
            if not g.done([fmt(key0+'-test',i) for i in range(16)]) and not (R/'decisions'/('plateau-V3-'+h+'.json')).exists():continue
        data=small.copy()
        if c:
            correction=[fmt('dagger',i) for i in range(64,80)]
            if not g.done(correction):continue
            data+=correction
        for retry in (0,1):
            model=pilot(v,h,c,retry)
            if retry:
                orig=pilot(v,h,c);a=[fmt(orig+'-test',i) for i in range(16)]
                if not g.done(a) or sum(row(k)['new_grip'] for k in a)>=14:continue
                repairs=[]
                for i in range(16):
                    for arm in ('hold','arm','base','handoff'):
                        repairs.append(g.native(fmt(orig+'-'+arm,i),'L2','student','train',i,13,src=small[i],end=4,
                                                intervention=arm,**g.actor(orig)))
                    repairs.append(g.native(fmt(orig+'-relabel',i),'L2','dagger','train',i,10,src=small[i],end=4,collect=True,**g.actor(orig)))
                if not g.done(repairs):continue
                diag=g.add(orig+'-diagnose','L2','diagnose','io',0,4,sources=small+repairs)
                if not g.done(diag):continue
                data=data+[fmt(orig+'-relabel',i) for i in range(16)]
                dart=[fmt('dart',4*i+t) for i in range(1,128,11) for t in range(4)]
                if 'cal-2' not in g.states or not g.terminal(['cal-2']):continue
                if g.done('cal-2') and any(k in g.states and not g.terminal([k]) for k in dart):continue
                data.extend(k for k in dart if g.done(k) and row(k)['valid'] and row(k)['pulses'])
            g.train(model,data,v,h,1901,16384,priority=2+min(ix,12)+retry*10,weighted=bool(retry))
            if not g.done(model):continue
            tests=[g.native(fmt(model+'-test',i),'L2','student','train',i,4,src=small[i],**g.actor(model)) for i in range(16)]
            if not g.done(tests):continue
            grips=sum(row(k)['new_grip'] for k in tests)
            next_step=flow.pilot(grips)
            if grips<14 and retry:next_step={'V0':'V1','V1':'V2','V2':'V3','V3':'Servo','Servo':'exhausted'}[v]
            g.note(model,grips=grips,n=16,next=next_step,cohort=row(model)['cohort'],source='training only')
            if grips>=14:scale(g,model,v,h,data,c,retry)
    # Check recurrent prefix sensitivity on the identical parents.
    for h in ('A','B','Bcmd'):
        k=pilot('V2',h)
        if g.done(k):
            for warm in (50,100):
                for i in range(16):
                    g.native(fmt(k+'-warm'+str(warm),i),'L2','student','train',i,20,src=small[i],warm=warm,end=4,**g.actor(k))

def scale(g,source,v,h,pilot_data,c,retry):
    data=[clean(i) for i in range(512)]
    if not g.done(data):return
    if c or retry:
        keys=[k for k in g.states if k.startswith(('dart-','dagger-'))]
        if len([k for k in keys if k.startswith('dagger-')])<1024 or not g.terminal(keys):return
        data+=sorted(k for k in keys if g.done(k) and row(k)['valid'])
    for seed in P['seeds']:
        series=[];prev=None
        for u in P['scale_rungs']:
            model=f'scale-{source}-{seed}-u{u}'
            if seed==1903:
                first=[f'scale-{source}-{s}-u{u}' for s in (1901,1902)]
                if not all((R/'scores'/k).exists() for k in first):break
                if len(set(read(R/'scores'/k)['grip']>=103 for k in first))==1:break
            if seed==1902 and not (R/'scores'/f'scale-{source}-1901-u{u}').exists():break
            g.train(model,data,v,h,seed,u,prev=prev,weighted=bool(retry))
            if not g.done(model):break
            tests=[]
            for i in range(128):
                if i==32 and not g.done(tests):break
                if not g.done(fmt('entry',i)):break
                tests.append(g.native(fmt(model+'-dev',i),'L6','student','dev',i,3,pool='L2',src=fmt('entry',i),panel='G3',**g.actor(model)))
            if len(tests)!=128 or not g.done(tests):break
            scores=flow.score([row(k) for k in tests],row(model)['cohort'],source)
            seal(R/'scores'/model,scores);series.append(scores)
            if scores['grip']>=32:residual(g,model,False)
            if flow.plateau(series):
                g.note(f'plateau-{v}-{h}',model=model,next={'V1':'V2','V2':'V3','V3':'Servo'}.get(v,'bounded stop'))
                if series[-1]['near_200']>series[0]['near_200'] and not scores['reach']:
                    for i,k in enumerate(tests):
                        if row(k)['nearest_tcp_m']<.2:
                            g.native(fmt(model+'-bounded',i),'L2','student','dev',i,5,src=fmt('entry',i),intervention='handoff',
                                     fork=row(k)['fork_ticks'][1],end=4,**g.actor(model))
                break
            prev=model
def perception(g):
    for i in range(32):
        for rep in ('none','xy','yaw','both','handle'):
            g.native(fmt('E0-'+rep,i),'L5','vision','diagnostic',i,6 if i<4 else 23,replace=rep,actor_sha=g.heads['e0'],end=2)
        for f in ('filter','front','lidar'):
            g.native(fmt('fusion-'+f,i),'L5','vision','diagnostic',i,16 if i<4 else 30,fusion=f,actor_sha=g.heads['e0'],end=2)
    for i in range(64):
        g.native(fmt('reacquire',i),'L5','vision','stress',i,9 if i<8 else 29,fusion='recover',actor_sha=g.heads['e0'],end=2)
    for sign in range(2):
        group=[fmt('reacquire',i) for i in range(64) if (i//4)%2==sign]
        if g.done(group) and any(row(k)['events']>=2 for k in group):
            for i in range(128):
                if (i//4)%2==sign:g.native(fmt('recovery-capture',i),'L5','capture','stressTrain',i,33,fusion='recover',actor_sha=g.heads['e0'],end=3)
    for i in range(128):
        g.native(fmt('estimated',i),'L4','engine','engineering',i,12 if i<8 else 29,fusion='filter',actor_sha=g.heads['e0'])
    eng=[fmt('estimated',i) for i in range(128)]
    if g.done(eng):
        score=panel([row(k) for k in eng]);g.note('estimated',**score)
        if score['Eng'] and read(R/'preflight.json')['permutation']:
            permit=g.permit('Eng',[dict(actor_sha=g.heads['e0'])],9702,score)
            if permit:
                for i in range(128):g.native(fmt('confirm-engineering',i),'L4','engine','checkEng',i,1,pool='confirm',permit=permit,fusion='filter',actor_sha=g.heads['e0'])
    prev=None
    for b in range(20):
        name=g.add(f'visionfit-{b:02}','L5','visionfit','vision',5000,2,block=b,prev=prev)
        if not g.done(name):break
        prev=name
        if b in (0,3,7,11,15,19):
            vision=dict(vision=str(dst(name)/'deploy.pt'),vision_sha=row(name)['actor_sha'],actor_sha=row(name)['actor_sha'])
            check_perception(g,name,vision)
def check_perception(g,name,v):
    for split in ('percept','checkG5'):
        kw={}
        if split=='checkG5':
            permit=g.permit('G5',[v],2752,name)
            if not permit:return
            kw=dict(pool='confirm',permit=permit)
        tasks=[g.native(fmt(name+'-'+split,i),'L5','measure',split,i,9 if kw else 25,end=3,**v,**kw) for i in range(64)]
        if not g.done(tasks):return
        p=R/'scores'/(name+'-'+split)
        if not p.exists():
            errors=[np.load(locked(k,'sensors.npz'))['errors'] for k in tasks]
            valid=all(len(a) and row(k)['vision']['refused']==0 for k,a in zip(tasks,errors))
            summary={}
            if valid:
                summary=dict(frame=np.quantile(np.vstack(errors),[.5,.95],axis=0),episode=np.quantile(np.array([np.quantile(a,.95,axis=0) for a in errors]),[.5,.95],axis=0))
            seal(p,dict(complete=bool(valid),covered=sum(bool(len(a)) for a in errors),n=64,actor=v['actor_sha'],**summary))
        stat=read(p)
        if not stat['complete'] or stat['frame'][1][0]>5 or stat['frame'][1][1]>.5:return
    g.release('G5',name)
    ks=[g.native(fmt(name+'-nav',i),'L5','vision','nav',i,2,pool='G5',end=2,**v) for i in range(128)]
    if g.done(ks):g.note(name+'-nav',score=panel([row(k) for k in ks]),threshold=116)

def specialists(g):
    packets=[]
    for part in ('native','xml33','matched','gpu'):
        packets.append(g.add('pair-'+part,'L3','pair','warp' if part=='gpu' else 'L3',1200,1,part=part,warp_env=part in ('gpu','matched')))
    if not g.done(packets):return
    if not g.done(g.add('pair-compare','L3','pair','io',0,1,part='compare')):return
    for side,j0 in [('pull',0),('push',2)]:
        sources=[clean(i) for i in range(16) if i%4 in (j0,j0+1)]
        if not g.done(sources):continue
        for phase in (3,2,4,5,6,7):
            prev=None
            for ix,n in enumerate((128,256,512,1024)):
                name=f'ppo-{side}-{phase}-{n}'
                p=10+phase if ix else (2 if phase==3 else 20+phase)
                args=dict(sources=sources,side=side,phase=phase,worlds=n,cycles=1,prev=prev,warp_env=True,
                          handle='door_single_'+('front' if side=='pull' else 'back')+'_handle')
                model=g.add(name,'L3','ppo','warp',n*25,p,aux=['rl',4],**args)
                if not g.done(model):break
                prev=name
            if not prev or not g.done(f'ppo-{side}-{phase}-1024'):continue
            if phase!=3:
                g.note('local-'+prev,scope='PPO local reset and transfer-gap diagnostic',reward=row(prev)['reward']);continue
            path=R/'warp-level.json'
            if not path.exists():emit(path,max=8000000,reason='32 window attribution and four world-count trials complete',evidence=prev)
            best=max((f'ppo-{side}-{phase}-{n}' for n in (128,256,512,1024)),key=lambda k:row(k)['rate'])
            n=row(best)['worlds'];cycles=min(128,2500000//(25*n))
            fit=g.add('special-'+side,'L3','ppo','warp',n*cycles*25,6,aux=['rl',cycles*4],
                      **(args|dict(worlds=n,cycles=cycles,prev=prev)))
            if not g.done(fit):continue
            dev=[]
            for i in range(256):
                if i%4 in (j0,j0+1):
                    dev.append(g.native(fmt('warp-entry',i),'L3','clean','transfer' if i<128 else 'diagnostic',i,14,stages=[3],warp_input=True,end=4))
            if not g.done(dev):continue
            test=g.add('warp-dev-'+side,'L3','ppo','warp',128*25,4,**(args|dict(sources=dev,worlds=128,prev=fit,dev=True)))
            if not g.done(test):continue
            if row(test)['wins']<103:
                g.note('warp-not-admitted-'+side,wins=row(test)['wins'],n=128,action='retain local only, native compliance continues');continue
            tests=[]
            for i in range(256,320):
                if i%4 not in (j0,j0+1):continue
                for mode in ('warp-transfer','clean'):
                    src=g.native(fmt('native-entry',i),'L3','entry','diagnostic',i,5,stages=[3],end=4)
                    if not g.done(src):continue
                    tests.append(g.native(fmt('transfer-'+mode,i),'L3',mode,'diagnostic',i,4,src=src,snap='s03.zst',
                                end=4,specialist=fit,actor_sha=row(fit)['actor_sha'] if mode=='warp-transfer' else None))
            if len(tests)==64 and g.done(tests):
                a,b=[sum(row(k)['new_grip'] for k in tests[t::2]) for t in range(2)]
                gain=a>=23 and a>b
                g.note('transfer-'+side,native=a,p6=b,n=32,admit_labels=gain)
                if gain:
                    if read(path)['max']<64000000:emit(path,max=64000000,reason='paired native improvement',evidence=tests)
                    new=[g.native('special-label-'+k,'L3','warp-transfer','train',row(k)['i'],15,src=k,snap='s03.zst',specialist=fit,
                                  actor_sha=row(fit)['actor_sha'],collect=True) for k in sources]
                    if g.done(new):
                        m=g.train('paired-teacher-'+side,[clean(i) for i in range(16)]+[k for k in new if row(k)['success']],'V3','B',1901,16384)
                        if g.done(m):
                            for i in range(16):g.native(fmt(m+'-test',i),'L2','student','train',i,5,src=clean(i),**g.actor(m))

def residual(g,model,visual):
    pool='visual_RL_WM' if visual else 'L2'
    actor=g.actor(model)
    kwargs=dict(vision=spec(model)['visual_weights'],vision_sha=spec(model)['visual_sha']) if visual else {}
    train=[]
    for i in range(32):
        train.append(g.native(fmt(model+'-explore',i),'L2','visual' if visual else 'explore','train',i,15,pool=pool,
                     record=True,explore=True,**actor,**kwargs,**({} if visual else dict(src=clean(i)))))
    if not g.done(train):return
    variants={'parent':None,'zero':'zero'}
    for imagined in ([False,True] if visual else [False]):
        k=g.add(model+('-wm' if imagined else '-rl'),'L2','residual','rl',10240 if imagined else 6144,6,
                sources=train,parent_sha=actor['actor_sha'],imagined=imagined)
        if g.done(k) and not row(k)['withheld']:variants['wm' if imagined else 'rl']=k
    for label,delt in variants.items():
        tests=[]
        for i in range(128):
            tests.append(g.native(fmt(model+'-compare-'+label,i),'L6','visual' if visual else 'student','visual' if visual else 'dev',i,
                         14,pool=pool,delta=delt,**actor,**kwargs,**({} if visual else dict(src=fmt('entry',i)))))
        if g.done(tests):g.note(model+'-'+label,**panel([row(k) for k in tests]))

def promote(g):
    scores=sorted((R/'scores').glob('scale-*'))
    groups=defaultdict(list)
    for p in scores:
        v=read(p)
        if v['grip']>=103 and min(v['per_task'].values())>=22:
            groups[(v['version'],v['cohort'],v['panel'],v['rung'])].append(p.name)
    for group,models in groups.items():
        if len({row(k)['seed'] for k in models})<2:continue
        models=models[:2];actors=[g.actor(k) for k in models]
        token=g.permit('G3',actors,9702,models)
        if not token:continue
        okay=True
        for m,a in zip(models,actors):
            tests=[]
            for i in range(128):
                src=g.native(fmt('G3-prefix',i),'L6','entry','checkG3',i,1,pool='confirm',permit=token,actor_sha=actors[0]['actor_sha'],stages=[2],end=3)
                if not g.done(src):continue
                tests.append(g.native(fmt('checkG3-'+m,i),'L6','student','checkG3',i,1,pool='confirm',permit=token,src=src,end=4,**a))
            if len(tests)!=128 or not g.done(tests) or not panel([row(k) for k in tests])['G3']:okay=False
        if not okay:continue
        g.release('G3',models)
        for split in ('full','checkG4'):
            params=dict(pool='G3')
            if split=='checkG4':
                tok4=g.permit('G4',actors,9702,models)
                if not tok4:okay=False;break
                params=dict(pool='confirm',permit=tok4)
            for m,a in zip(models,actors):
                tests=[g.native(fmt(split+'-'+m,i),'L6','student',split,i,2,**params,**a) for i in range(128)]
                if not g.done(tests) or not panel([row(k) for k in tests])['G4']:okay=False
            if not okay:break
        if not okay:continue
        g.release('G4',models)
        for m,a in zip(models,actors):
            cam=dict(vision=str(E0),vision_sha=g.heads['e0'])
            labels=[g.native(fmt('distill-'+m,i),'L2','distill','train',i,6,pool='G4',collect=True,**a,**cam) for i in range(128)]
            if not g.done(labels):continue
            v=g.train('visual-'+m,labels,'V2','A',a['seed'],65536,visual_weights=str(E0),visual_sha=g.heads['e0'])
            if not g.done(v):continue
            for split in ('visual','checkVis'):
                kw=dict(pool='G4')
                if split=='checkVis':
                    tok=g.permit('Vis',[g.actor(v)],9702,v)
                    if not tok:break
                    kw=dict(pool='confirm',permit=tok)
                tests=[g.native(fmt(split+'-'+v,i),'L6','visual',split,i,4,**kw,**g.actor(v),**cam) for i in range(128)]
                if not g.done(tests) or not panel([row(k) for k in tests])['Vis']:break
            else:g.release('visual_RL_WM',v);residual(g,v,True)

def media(g):
    groups=defaultdict(list)
    for k,state in g.states.copy().items():
        if state!='done' or not any(k.startswith(p) for p in ('pilot-','scale-','E0-','estimated-','hybrid-','visible-','fusion-','fork-','visual-','check','full-','reacquire-')):continue
        r=row(k)
        if r['kind']!='native' or r['mode'] in ('dagger','measure'):continue
        base=k.rsplit('-',1)[0];groups[base,r['failure'] or 'success'].append(k)
        if r['full_from_start'] and len(groups[base,'success'])==1:g.movie(k,'first full from start',3)
    for (base,failure),keys in groups.items():
        if len(keys)<2:continue
        if (R/'decisions'/('film-'+key([base,failure])[:16]+'.json')).exists():continue
        if any(k.startswith(base+'-') and s in ('ready','active') for k,s in g.states.items()):continue
        ordered=sorted(keys,key=lambda k:row(k)['nearest_tcp_m'])
        for k,why in ((ordered[0],'nearest'),(ordered[len(ordered)//2],'median'),(min(keys,key=lambda k:row(k)['substeps']),'earliest')):
            g.movie(k,why+' '+failure,53)
        g.note('film-'+key([base,failure])[:16],panel=base,failure=failure,n=len(keys))
