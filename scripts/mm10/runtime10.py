"""New ledger and artifacts. Import the MM09 process/SQLite primitives, never its writable DB."""
import fcntl,json,os,sys,subprocess,hashlib,traceback,time,shutil,sqlite3
from collections import Counter
from pathlib import Path
from functools import lru_cache
from scripts.mm09.common import ident,alive,Ledger,git,REPO,read,write,atomic,seal,sha,key,now,append,emit,BOOT,WENV
from scripts.mm09.common import R as OLD9, OLD as OLD8
from scripts.mm10 import bridge,matrix
PLAN=REPO/'results/planning/mm10_replan_20261211/registration.json'
REG=read(PLAN)
R=Path(REG['run_root_proposed'])
CODE=REPO/'scripts/mm10'
BASE='9cd345d3ab0e918caee43d74b663463f9db41166'
SESSION=REG['tmux_proposed']
BRANCH='mm10-run-20261211'
CAPS=dict(L1=5000000,L2=13000000,L3=14000000,L4=8000000,L5=3000000,RL=10000000,RE=4000000,confirmation=10000000,io=0)
assert sum(CAPS.values())==67000000
SLOTS=dict(L1=3,L2=5,L3=4,L4=4,L5=2,L6=4)
def db():
    q=Ledger(R/'state.sqlite',CAPS)
    q.db.execute('pragma synchronous=full')
    return q
def path(k):return R/'jobs'/k
@lru_cache(32768)
def row(k):
    return read(path(k)/'result.json')
def locked(k,file):
    p=path(k)/file
    if sha(p)!=row(k)['files'][file]:raise ValueError('changed parent '+k+'/'+file)
    return p
def source():
    return key({p.name:sha(p) for p in sorted(CODE.glob('*.py')) if p.name not in ('transport.py','release_relay.py','daily.py','publisher.py')})
def init():
    for p in ['queue','jobs','events','logs','pins','outbox','seals','plans','audit','storage']:(R/p).mkdir(parents=True,exist_ok=True)
    assert __debug__ and REG['budget']['total']==sum(CAPS.values())
    assert git('merge-base',BASE,'HEAD')==BASE
    assert not git('diff','--name-only',BASE,'--','learning','sim','config','scripts/mm09','scripts/mm08','scripts/mm07','scripts/multimodal')
    assert not (bridge.NEW/'jobs').exists(), 'pre-existing MM10 requires reconciliation before a new launch'
    pin=bridge.preflight()
    from scripts.mm09.common import locked as prior
    frozen={}
    for k in [*matrix.A,*matrix.B,'pilot-V3-A-c0-r1']:
        frozen[k]=sha(prior(k,'deploy.pt'))
    for mix in ('clean','mixed'):
        frozen[mix]=key(bridge.members(mix))
    frozen['all_splits']=read(OLD9/'lock.json')['splits']
    pin.update(base=BASE,plan=sha(PLAN),code=source(),legacy=key([matrix.asdict(t) for t in matrix.grid()]),old=frozen,
        seed=1901,command='bash scripts/mm10/session.sh start-or-resume',revision=git('rev-parse','HEAD'),
        judge_sha=sha(REPO/'learning/multimodal/judge.py'),preexisting_mm10_paid=0)
    assert (R/'dependencies.json').exists()
    if (R/'pin.json').exists():pin['revision']=read(R/'pin.json')['revision']
    seal(R/'pin.json',pin)
    q=db();q.db.executescript("""PRAGMA journal_mode=WAL;
    CREATE INDEX IF NOT EXISTS job_state ON jobs(state);
    CREATE TABLE IF NOT EXISTS notes(k TEXT PRIMARY KEY, body TEXT);
    CREATE TABLE IF NOT EXISTS events(seq INTEGER PRIMARY KEY,at TEXT, name TEXT,kind TEXT, body TEXT);
    CREATE TABLE IF NOT EXISTS decisions(k TEXT PRIMARY KEY, value TEXT);
    CREATE TABLE IF NOT EXISTS backoff(kind TEXT PRIMARY KEY, n INTEGER);""")
    assert q.db.execute('pragma integrity_check').fetchone()==('ok',)
    q.close();print('pinned',pin['code'])
def event(q,name,kind,**info):
    q.db.execute('insert into events(at,name,kind,body) values(?,?,?,?)',(now(),name,kind,json.dumps(info,ensure_ascii=False,default=lambda x:x.tolist())))
def verify(j,r):
    assert r['job']==j['name'] and r['id']==j['identity'] and r['code']==j['code']
    assert r['paid']<=j['bound'] and r['paid']>=0 and r['steps']>=0 and not r.get('physical_commands',0)
    assert r['steps']<=r['paid']*10 or j.get('warp')
    for f,h in r['files'].items():
        assert Path(f).name==f and sha(path(j['name'])/f)==h
    if 'deploy.pt' in r['files']:assert r['reloaded'] and r['actor_sha']==r['files']['deploy.pt']
def reconcile(q,name,tok,exited=False):
    d=path(name)
    spec,num,prev=q.db.execute('select spec,num,paid from jobs join attempts using(job) where token=?',(tok,)).fetchone()
    if prev is not None:return
    j=json.loads(spec);p=d/'result.json';err=d/(tok+'.fault.json')
    if p.exists() and (r:=read(p))['token']==tok:
        verify(j,r);q.settle(tok,r['paid'],'done',sha(p))
        event(q,name,'settled',token=tok,paid=r['paid'],steps=r['steps'],outcome=r['outcome'],updates=r.get('updates',0))
        return
    if not err.exists():
        assert exited
        d.mkdir(parents=True,exist_ok=True)
        emit(err,error='worker exited, outstanding cost conservatively charged',uncertain=True,paid=j['bound'],steps=0,reason='exit')
    a=read(err)
    retry=a['reason'] in ('oom','exit','io') and num<3 and j['pool']!='confirmation'
    if a['reason']=='oom':q.db.execute("insert into backoff values('gpu',1) on conflict(kind) do update set n=n+1")
    q.settle(tok,a['paid'],'retry' if retry else 'failed',sha(err))
    event(q,name,'infra_error',retry=retry,attempt=num,token=tok,**a)
def execute(j,d,cost):
    kind=j['kind']
    if kind=='legacy':
        from unittest.mock import patch
        from scripts.mm09 import student
        t=matrix.Job(**j['spec'])
        bridge.NEW=R
        if t.lane=='fit':
            original=student.train
            def resume(spec,*a):return original(spec|dict(attempt=j['attempt']),*a)
            with patch.object(student,'train',resume):r=bridge.fit(t,d,cost)
            cost['updates']=cost['paid'];cost['paid']=0
        else:r=bridge.simulate(t,d,cost)
        return r|dict(spec=j['spec'],experiment='MM10-probes',key=key(j['spec']),legacy_bound=t.bound,
                    outcome='pass' if r.get('full_from_start') or r.get('reloaded') or r.get('new_grip') else 'fail')
    if kind in ('fit','matched','benchmark','accept_fit','dataset'):
        from .learning10 import train
        return train(j,d,cost)
    if kind in ('visual_fit','visual_test','features','residual_fit'):
        from .vision10 import learn
        return learn(j,d,cost)
    if kind in ('rl_train','rl_eval','warp','wm_test'):
        from .rl10 import handle
        return handle(j,d,cost)
    from .plant10 import simulate
    return simulate(j,d,cost)
def work(q,tok):
    ticket=q.db.execute('select spec,num,owner from jobs join attempts using(job) where token=? and paid is null',(tok,)).fetchone()
    if not ticket:return
    spec,num,who=ticket;j=json.loads(spec);name=j['name'];d=path(name)
    assert ident()==json.loads(who)
    d.mkdir(parents=True,exist_ok=True)
    cost=dict(paid=0,steps=0,secondary=0,updates=0,imagined=0,warp_steps=0)
    begin=now()
    try:
        seal(d/'job.json',j)
        if j['code']!=WORK_CODE:raise ValueError('worker code changed')
        if (d/'result.json').exists():raise ValueError('conflicting prior result')
        if name=='qa-worker' and num==1:os._exit(23)
        if name=='qa-oom' and num==1:raise MemoryError('injected simulated GPU OOM')
        if name.startswith('qa-'):r=dict(outcome='pass',recovered=num>1)
        else:r=execute(j|dict(attempt=num),d,cost)
        if j['kind']=='legacy' and j['spec']['lane']=='fit':cost['paid']=0
        files={p.name:sha(p) for p in d.iterdir() if p.is_file() and not p.name.startswith('.') and not p.name.endswith('.fault.json') and p.name not in ('progress.json','result.json','receipt.json','job.json')}
        record=r|dict(job=name,id=j['identity'],code=WORK_CODE,kind=j['kind'],lane=j['lane'],token=tok,
            pool=j['pool'],attempt=num,begin=begin,at=now(),files=files,physical_commands=0,
            cost={'paid':cost['updates'] if j['kind']=='legacy' and j['spec']['lane']=='fit' else cost['paid'],'steps':cost['steps']},**cost)
        verify(j,record)
        if j['kind']=='legacy':write(d/'receipt.json',record|dict(outputs=files))
        write(d/'result.json',record)
    except Exception as e:
        traceback.print_exc()
        reason='oom' if isinstance(e,MemoryError) or 'out of memory' in str(e).lower() else 'io' if isinstance(e,OSError) and not isinstance(e,FileNotFoundError) else 'deterministic'
        if not j['bound']:cost['updates']=max(cost['updates'],cost['paid']);cost['paid']=0
        if cost['paid']>j['bound']:raise
        emit(d/(tok+'.fault.json'),error=(type(e).__name__+' '+str(e))[:400],reason=reason,uncertain=False,**cost)
    reconcile(q,name,tok)
def worker():
    global WORK_CODE
    WORK_CODE=source()
    q=db()
    for s in sys.stdin:
        if s.strip():work(q,s.strip())
    q.close()
def recover(q):
    for name,tok,who in q.active():
        if alive(json.loads(who)) is False:
            reconcile(q,name,tok,True)
            event(q,name,'recovered',owner=json.loads(who),token=tok)
def sample(prev):
    from scripts.mm09.coordinator import stats
    s=stats(prev);m=s['memory'];s['anon_GiB']=round(m['stat']['anon']/2**30,3)
    return s
def snapshot(q,s,status):
    counts=Counter();completed=Counter();errs=[];active=[];test=[];inflight=Counter()
    for name,state,lane,kind,old in q.db.execute("select job,state,json_extract(spec,'$.lane'),json_extract(spec,'$.kind'),json_extract(spec,'$.original') from jobs"):
        counts[state]+=1
        if state=='done':completed[lane+'/'+kind]+=1;completed['legacy776']+=int(bool(old))
        if state=='active':
            active.append(name);progress=path(name)/'progress.json'
            if progress.exists():
                z=read(progress)
                inflight['native']+=z.get('paid',0);inflight['updates']+=z.get('updates',0)
        if state in ('failed','budget'):errs.append(name)
        if name.startswith('qa-'):test.append((name,state))
    caps={k:dict(cap=c,paid=v,held=u) for k,c,v,u in q.db.execute('select * from pools')}
    result=dict(at=now(),state=status,supervisor=ident(),active=active,counts=counts,completed=completed,caps=caps,
      registered=len(list(q.db.execute('select job from jobs'))),unresolved=errs[:100],paid=sum(x['paid'] for x in caps.values()),held=sum(x['held'] for x in caps.values()),
      inflight_lower_bound=inflight,sample=s,qa=test,hardware_commands=0,code=read(R/'pin.json')['code'])
    write(R/'queue/live.json',result)
    return result
class Controller:
    def __init__(self,q):
        self.q=q;self.children={};self.prev=None;self.current=None;self.last=0;self.count=-1
    def spawn(self,slot,warp=False):
        exe=str(WENV) if warp else sys.executable
        with (R/f'logs/{slot}.log').open('ab') as log:
            return subprocess.Popen([exe,'-u','-m','scripts.mm10.runtime10','worker',slot],stdin=subprocess.PIPE,stdout=log,stderr=subprocess.STDOUT)
    def dispatch(self,ready,active,graph):
        q=self.q;m=self.prev;ram=m['memory'];gpu=m.get('gpu') or {}
        if ram['full10']>1.0 or ram['stat']['anon']>.80*ram['limit']:return
        free=gpu.get('free_MiB',0);vm=0;disk=m['disk_GiB']
        act=[json.loads(z) for z, in q.db.execute("select spec from jobs where state='active'")]
        cpu=Counter(j['lane'] for j in act);g=sum(j['gpu'] for j in act);cam=sum(j['camera'] for j in act)
        budget=22-len(act)
        if budget<=0:return
        num_gpu=graph.gpu_slots()
        if q.db.execute("select 1 from backoff where kind='gpu'").fetchone():num_gpu=min(2,num_gpu)
        busy={json.loads(o)['pid'] for _,_,o in active}
        for id,p in list(self.children.items()):
            if p.poll() is not None:del self.children[id]
        idle=[k for k,p in self.children.items() if p.pid not in busy]
        grouped={};launched=0
        for k,s in ready:
            j=json.loads(s);grouped.setdefault(j['lane'],[]).append(j)
        for group in grouped.values():group.sort(key=lambda x:(x['priority'],x.get('i',0),x['name']),reverse=True)
        while grouped and launched<budget:
            if (R/'STOP').exists():break
            lane=min(grouped,key=lambda k:(cpu[k]/SLOTS[k],grouped[k][-1]['priority'],k))
            j=grouped[lane].pop()
            if not grouped[lane]:del grouped[lane]
            if j['camera'] and cam>=4:continue
            if j['gpu'] and (g>=num_gpu or free-vm<9000):continue
            if graph.benchmark_active() and j['gpu'] and j['kind']!='benchmark':continue
            if disk<max(8,2+len(act)*.40)+j.get('disk',1):continue
            if ram['stat']['anon']+(launched+1)*2**30*1.7>ram['limit']*.84:break
            cap,spent,held=q.balance(j['pool']);guard=graph.guard(j)
            if spent+held+j['bound']+guard>cap:
                if not held and spent+j['bound']+guard>cap and not guard:
                    q.db.execute("update jobs set state='budget' where job=? and state='ready'",(j['name'],))
                    event(q,j['name'],'budget_exhausted',pool=j['pool'],paid=spent,reserve=j['bound'])
                continue
            cls='warp' if j.get('warp') else ('gpu' if j['gpu'] else 'cpu')
            slot=next((a for a in idle if a.startswith(cls+'-')),None)
            if slot is None:
                slot=next(f'{cls}-{i}' for i in range(40) if f'{cls}-{i}' not in self.children)
                self.children[slot]=self.spawn(slot,j.get('warp'))
            else:idle.remove(slot)
            p=self.children[slot]
            try:who=ident(p.pid)
            except (ProcessLookupError,FileNotFoundError):continue
            if (R/'STOP').exists():break
            tok=q.claim(j['name'],json.dumps(who,sort_keys=True))
            if not tok:continue
            event(q,j['name'],'claimed',owner=who,token=tok,maximum=j['bound'],pool=j['pool'])
            try:p.stdin.write((tok+'\n').encode());p.stdin.flush()
            except BrokenPipeError:pass
            cpu[lane]+=1;launched+=1;cam+=j['camera'];g+=j['gpu'];vm+=j['gpu']*5500;disk-=j.get('disk',1)
        for k in idle:
            if k.startswith(('gpu-','warp-')) or len(self.children)>22 or not ready:
                self.children.pop(k).stdin.close()
    def run(self):
        from .graph10 import Graph
        q=self.q;graph=Graph(q);sentinel=R/'STOP'
        while True:
            recover(q)
            if (R/'rollover').exists():return 42
            n=q.db.execute('select count(*) from receipts').fetchone()[0]
            if not sentinel.exists() and (n!=self.count or time.monotonic()-self.last>=15):
                with (R/'dependencies.lock').open('a') as f:
                    fcntl.flock(f,fcntl.LOCK_EX);graph.advance()
                self.count=n;self.last=time.monotonic()
            active=q.active();ready=q.ready()
            if not self.prev or time.monotonic()-self.prev['mono']>10:
                self.prev=sample(self.prev)
                append(R/'queue/resources.jsonl',self.prev|dict(gpu_slots=graph.gpu_slots(),active=len(active),receipts=n))
            if not graph.qa and active and not (R/'audit/coord-crash.json').exists() and any(k.startswith('accept-') for k,_,_ in active):
                emit(R/'audit/coord-crash.json',active=active,owner=ident(),test='acceptance-only process exit')
                os._exit(24)
            if sentinel.exists():
                status='draining' if active else 'stopped'
            else:
                if ready:self.dispatch(ready,active,graph)
                status='running' if q.active() else 'waiting'
            if not sentinel.exists() and not q.active() and not q.ready():
                graph.advance()
                if not q.active() and not q.ready():
                    status=graph.final()
                    if status=='waiting':self.count=-1
            if not self.current or time.monotonic()-self.current>5 or status not in ('running','waiting'):
                snapshot(q,self.prev,status);self.current=time.monotonic()
            if status not in ('running','waiting','draining'):
                if status!='stopped':write(R/'queue/terminal.json',dict(at=now(),state=status))
                return 0
            time.sleep(.65 if active or ready else 2)
def main():
    if sys.argv[1]=='init':init();return
    if sys.argv[1]=='worker':worker();return
    if sys.argv[1]=='controller':
        with (R/'queue/controller.lock').open('a') as lk:
            fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if (R/'queue/terminal.json').exists():return
            q=db();assert read(R/'pin.json')['code']==source()
            event(q,'controller','started',owner=ident(),shell=os.environ.get('TMUX_PANE'))
            return Controller(q).run()
if __name__=='__main__':sys.exit(main())
