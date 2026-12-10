"""Single root, crash reconciliation, elastic CPU lending and independent publication."""
from scripts.mm09.common import *
from scripts.mm09.worker import reconcile,verify
from scripts.mm09.flow import run_state
from scripts.mm08.runtime import memory,admit,gpu,ints,CG,G,proc
from collections import Counter,defaultdict
import fcntl,shutil,traceback,signal
from scripts.mm09.routes import Graph

def stats(last):
    t=time.monotonic();u=ints(CG/'cpu.stat')['usage_usec']
    v=dict(at=now(),mono=t,cpu_usec=u,cpu=None if not last else (u-last['cpu_usec'])/(t-last['mono'])/1e6,
           memory=memory(),disk_GiB=shutil.disk_usage(R).free/G,io=(CG/'io.pressure').read_text(),gpu=None)
    try:v['gpu']=gpu()
    except Exception as e:v['gpu_fault']=type(e).__name__
    return v
def admission(mem,extra):
    if admit(mem,extra)[0]:return True
    s=mem['stat']
    # The same cgroup may be holding clean file cache from the previous 5,000 captures.
    credit=max(0,min(s['inactive_file'],s['file']-s['shmem'])-s['file_dirty']-s['file_writeback'])
    return (mem['full10']<.30 and s['anon']+extra<.65*mem['limit'] and
            mem['current']+extra-min(.75*credit,.22*mem['limit'])<.91*mem['limit'])
def recover(q):
    for name,token,owner in q.active():
        if alive(json.loads(owner)) is False:
            reconcile(q,name,token,exited=True)
            append(R/'queue/recoveries.jsonl',dict(at=now(),job=name,token=token,owner=json.loads(owner)))
def child(exe,slot):
    args=[str(exe),'-u','-m','scripts.mm09.worker',ID,str(slot)]
    with (R/f'logs/worker-{slot}.log').open('ab') as log:
        process=subprocess.Popen(args,stdin=subprocess.PIPE,stdout=log,stderr=subprocess.STDOUT)
        return process
def publisher():
    with (R/'logs/publisher.log').open('ab') as f:
        return subprocess.Popen(['bash','scripts/mm09/publish.sh'],stdout=f,stderr=subprocess.STDOUT)
def active(q):
    return {k:json.loads(v) for k,v in q.db.execute("SELECT job,spec FROM jobs WHERE state='active'")}
def ramp(last,totals,counts,level,peak):
    # Compare useful work delivered per second at matched kinds, not memory allocation.
    if not last:return level
    if last['memory']['full10']>=2 or not last['gpu'] or last['gpu']['free_MiB']<16384:return 2
    if any(counts.get(x,0)>=2 and totals[x]<.78*peak[x] for x in totals):return {5:3,3:2,2:2}[level]
    if sum(counts.values())>=2 and last['gpu']['free_MiB']>32000:return {2:3,3:5,5:5}[level]
    return level
class Runner:
    def __init__(self,q):
        self.q=q;self.slots={};self.pub=None;self.last=None;self.level=2;self.peak={};self.gpeak={}
        self.active_cpu=22;self.watch={};self.window={};self.rates=defaultdict(list);self.recent=0
        self.guard=None;self.cursors=0;self.reload=False
    def migrate(self,busy):
        if busy and not self.guard:
            self.guard=open(R/'queue/science.lock','a');fcntl.flock(self.guard,fcntl.LOCK_EX)
        if not busy and self.guard:
            self.guard.close();self.guard=None
    def monitor(self,a):
        m=stats(self.last);self.last=m
        m['by_lane']=dict(Counter(j['lane'] for j in a.values()))
        m['running']=list(a);m['gpu_slots']=self.level;m['pending']=self.q.db.execute("select count(*) from jobs where state='ready'").fetchone()[0]
        m['boot']=BOOT
        rates=defaultdict(list)
        for name,tok,owner in self.q.active():
            p=dst(name)/'progress.json'
            if not p.exists():continue
            x=read(p)
            last,n=self.watch.get(name,(None,0))
            self.watch[name]=(x,n+1 if x==last else 0)
            if n==3 and last==x:
                pid=json.loads(owner)['pid']
                z=proc(pid)
                for f in ('stack','wchan'):
                    try:z[f]=Path(f'/proc/{pid}/{f}').read_text()[:600]
                    except OSError:pass
                if alive(json.loads(owner)) and 'scripts.mm09.worker' in Path(f'/proc/{pid}/cmdline').read_bytes().decode(errors='ignore') and z.get('wchan')!='pipe_read':
                    try:os.kill(pid,signal.SIGUSR1)
                    except ProcessLookupError:pass
                append(R/'queue/stalls.jsonl',dict(at=now(),job=name,progress=x,process=z,pressure=m['memory']['psi'],action='inspect only'))
            if name in a and x.get('rate') and last!=x:
                k=a[name]['kind'];rates[k].append(x['rate'])
                self.gpeak[k]=max(self.gpeak.get(k,0),x.get('peak_MiB',0))
        self.watch={k:v for k,v in self.watch.items() if k in a}
        nums={}
        for k,vals in rates.items():
            self.rates[k].append(sum(vals));self.rates[k]=self.rates[k][-4:]
            nums[k]=sum(self.rates[k])/len(self.rates[k]);self.peak[k]=max(nums[k],self.peak.get(k,0))
        m['delivered_rate']=nums
        level=ramp(m,nums,{k:len(self.rates[k]) for k in nums},self.level,self.peak)
        if level!=self.level:self.level=level;self.rates.clear()
        if m.get('cpu') is not None and m['cpu']>24.3:self.active_cpu=max(16,self.active_cpu-1)
        elif (m.get('cpu') or 0)<22:self.active_cpu=min(22,self.active_cpu+1)
        append(R/'queue/resources.jsonl',m)
    def schedule(self,ready,a):
        q=self.q;m=self.last
        busy={json.loads(o)['pid'] for _,_,o in q.active()}
        for slot,p in list(self.slots.items()):
            if p.poll()!=None:del self.slots[slot]
        free=[s for s,p in self.slots.items() if p.pid not in busy]
        counts=Counter(j['lane'] for j in a.values())
        heavy=Counter(j['lane'] for j in a.values() if j.get('heavy'))
        available=self.active_cpu-len(a);launched=0;vram=0;reserved=0
        for name,j in a.items():
            if j.get('heavy') and not (dst(name)/'progress.json').exists():vram+=j['mem']
        candidates=defaultdict(list)
        for name,spec in ready:
            j=json.loads(spec);candidates[j['lane']].append(j)
        for jobs in candidates.values():jobs.sort(key=lambda j:j['priority'])
        while available>0 and candidates:
            lane=min(candidates,key=lambda k:(counts[k]/P['cpu_slots'][k],candidates[k][0]['priority'],k))
            j=candidates[lane].pop(0)
            if not candidates[lane]:del candidates[lane]
            name=j['name'];kind=j['kind']
            if kind=='video' and sum(x['kind']=='video' for x in a.values())>=2:continue
            if j.get('heavy'):
                need=max(j['mem'],int(1.2*self.gpeak.get(kind,0)))
                if (not m['gpu'] or sum(heavy.values())>=self.level or heavy[lane]>=P['gpu']['max_heavy'][lane]
                    or m['gpu']['free_MiB']-vram-need<16384):continue
            if j['pool'] in C['native_conditional'] and not (R/'release'/j['pool']).exists():continue
            if j['pool']=='confirm' and not j.get('permit'):raise ValueError('unsealed confirmation attempt')
            if m['disk_GiB']<18 or not admission(m['memory'],(1.5+reserved)*G):break
            if j.get('warp_env'):exe=WENV
            else:exe=sys.executable
            typ='warp' if j.get('warp_env') else ('cuda' if j.get('heavy') else 'cpu')
            if j.get('heavy'):typ+=lane
            for pool,need0 in [(j['pool'],j['bound'])]+([j['aux']] if j.get('aux') else []):
                cap,paid,held=q.balance(pool)
                if pool=='warp':cap=min(cap,read(R/'warp-level.json')['max'] if (R/'warp-level.json').exists() else 1000000)
                if cap-paid-held<need0:break
            else:
                same=next((s for s in free if s.startswith(typ+'-')),None)
                if same is None:
                    if free:
                        s=free.pop();self.slots.pop(s).stdin.close()
                    i=0
                    while f'{typ}-{i}' in self.slots:i+=1
                    same=f'{typ}-{i}';self.slots[same]=child(exe,same)
                else:free.remove(same)
                p=self.slots[same]
                token=q.claim(name,json.dumps(ident(p.pid),sort_keys=True))
                if not token:continue
                try:p.stdin.write((token+'\n').encode());p.stdin.flush()
                except BrokenPipeError:continue
                counts[lane]+=1;available-=1;launched+=1;reserved+=.85;a[name]=j
                if j.get('heavy'):heavy[lane]+=1;vram+=need
                append(R/'queue/launches.jsonl',dict(at=now(),name=name,token=token,pid=p.pid,kind=kind,pool=j['pool'],bound=j['bound']))
                continue
            if cap-paid<need0 and not held:
                q.db.execute("update jobs set state='budget' where job=? and state='ready'",(name,))
                append(R/'queue/budget-stops.jsonl',dict(at=now(),name=name,pool=pool,available=cap-paid,needed=need0))
        for s in free:
            if not ready or s.startswith(('warp','cuda')) or not admission(m['memory'],2*G):self.slots.pop(s).stdin.close()
        return launched
    def loop(self):
        q=self.q;graph=Graph(q);last_n=-1;pending=True;cycles=0
        while True:
            recover(q)
            stop=(R/'STOP').exists()
            n=q.db.execute('select count(*) from receipts').fetchone()[0]
            if stop and not q.active() and (R/'queue/reload-on-drain').exists():
                (R/'queue/reload-on-drain').unlink()
                self.migrate(False)
                os.execv(sys.executable,[sys.executable,'-u','-m','scripts.mm09.coordinator'])
            if not stop and (n!=last_n or pending or cycles%20==0):
                graph.advance();last_n=n;pending=False
            a=active(q);ready=q.ready()
            if not self.last or time.monotonic()-self.last['mono']>=12:self.monitor(a)
            self.migrate(bool(a or ready) and not (stop and not a))
            if not stop and ready:self.schedule(ready,a)
            accepted=(R/'acceptance.json').is_file()
            if accepted and (not self.pub or self.pub.poll() is not None):
                try:
                    with (R/'outbox/publisher.lock').open('a') as lf:fcntl.flock(lf,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:pass
                else:self.pub=publisher()
            unfinished=graph.unresolved()
            state=run_state(ready=len(ready),leases=len(a),producers=0,unclassified=len(unfinished),stop=stop,publish_pending=bool(q.db.execute('select 1 from receipts where confirmed=0 limit 1').fetchone()))
            if state.startswith(('science_closed','closed')) and not accepted:state='acceptance_blocked'
            if not a and not ready and cycles%20==0 and not stop:pending=True
            if cycles%3==0 or not ready or stop:
                emit(R/'queue/live.json',supervisor=ident(),run=ID,state=state,counts=dict(q.db.execute('select state,count(*) from jobs group by state')),
                     active=list(a),lanes=dict(Counter(j['lane'] for j in a.values())),ready_by_lane=dict(Counter(json.loads(s)['lane'] for _,s in ready)),
                     unresolved=unfinished,receipts=n,caps=budgets(q),sample=self.last,accepted=accepted,gpu_slots=self.level,
                     migration='existing only' if self.guard else 'idle',hardware_commands=0,code=graph.code)
            cycles+=1
            time.sleep(1 if a or ready else 5)
def main():
    launch=read(R/'queue/launch.json')
    while alive(launch['shell']) is True or alive(launch['controller']) is True:time.sleep(.25)
    if not (R/'disconnected.json').exists():
        emit(R/'disconnected.json',controller=launch,owner=ident(),control_shell_exited=alive(launch['shell']) is False,
             ssh_parent_exited=alive(launch['controller']) is False,tmux=os.environ.get('TMUX_PANE'),publish_held=True)
    q=db();print(now(),'MM09',ident(),flush=True);Runner(q).loop()
if __name__=='__main__':main()
