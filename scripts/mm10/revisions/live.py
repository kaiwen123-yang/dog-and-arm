"""Non-disruptive MM10 revision. Adopt active leases; only new immutable jobs use changed codecs."""
from scripts.mm10.runtime10 import *
from scripts.mm10 import runtime10 as rt,graph10 as g
from unittest.mock import patch
import signal
FOLDER=Path(__file__).resolve().parent
CONTRACT='mm10-command-v2-asinh-prev-and-keypose-ik'
def rev():
    return key(dict(native=source(),extension={p.name:sha(p) for p in sorted(FOLDER.glob('*.py'))}))
def instruction():
    return dict(version=CONTRACT,code=rev(),old=read(R/'pin.json')['code'],judge=sha(REPO/'learning/multimodal/judge.py'),
        parent='history-gate',protocol='retain the 96 historical cases, same 32 train draws and 64 decisions, new identity. Original actuator bounds only. No additional pregrasp 0.028 rad/tick cap.')
class Graph(g.Graph):
    def __init__(self,q):
        super().__init__(q);self.rev=rev();self.verified=read(R/'pins/command-v2.json')
        assert self.verified['code']==self.rev and source()==self.pin['code']
    def add(self,k,lane,kind,bound=0,priority=20,parents=(),gpu=False,camera=False,pool=None,**opts):
        if k in self.state:return k
        revised=(kind in ('dataset','fit','b2','dagger') or (kind=='eval' and not k.startswith('accept-')) or k.startswith('codec2-'))
        if revised:
            opts.update(revision_sha=self.rev,contract=CONTRACT)
        if kind=='suffix' and opts.get('stage') in (2,3,4):priority=5
        if kind=='rl_train' and opts.get('window')==1:priority=11
        if kind=='warp':priority=1
        return super().add(k,lane,kind,bound,priority,parents,gpu,camera,pool,**opts)
    def l2(self):
        probes=[]
        for h in ('Bcmd','K'):
            for i in range(32):
                k=f'codec-{h}-{i:02}'
                probes.append(self.add(f'codec2-{h}-{i:02}','L2','codec',64,0,parents=[k],i=i,stage=2,head=h))
        if self.all(probes):
            count={h:sum(row(f'codec2-{h}-{i:02}')['outcome']=='pass' for i in range(32)) for h in ('Bcmd','K')}
            self.note('codec-v2',n=64,passed=count,route='reversible increments / seeded handle keypose, flags on all clipped commands')
        super().l2()
    def l3(self):
        if 'codec-v2' not in self.notes:return
        super().l3()
    def l45(self):
        super().l45()
        # Forward only the new training captures, never labels from the engineering or dev panel.
        extra=sorted(k for k in self.state if k.startswith('recapture-'))
        if not extra or 'visual-select' not in self.notes or not self.closed(extra):return
        eligible=[k for k in extra if self.done(k) and row(k)['frames']]
        if not eligible:return
        # Assign supplementary revisions per error source; do not grow a previously sealed training cohort.
        for source in sorted({k.rsplit('-',1)[0] for k in eligible}):
            select=[k for k in eligible if k.rsplit('-',1)[0]==source]
            winner=self.notes['visual-select']['model'];packet=row(winner)
            new=self.add('extra-features-'+source,'L5','features',priority=4,gpu=True,data='new',indices=list(range(len(select))),parents=select,sources=select)
            old=[f'features-{k:02}' for k in range(50)]
            # Same fixed 40,960-update target, with a distinct cohort and seed, not an extra rung.
            m=self.add('targeted-fit-'+source,'L5','visual_fit',priority=8,gpu=True,parents=old+[new],method=packet['method'],
                     seed=packet['seed'],updates=40960,new=new,sources=old,prev=None)
            t=self.add('targeted-audit-'+source,'L5','visual_test',priority=5,gpu=True,parents=[m,'visual-dev'],model=m,sources=['visual-dev'])
            if self.done(t):
                for i in range(32):self.add(f'targeted-closed-{source}-{i:02}','L4','b1',9702,27,parents=[t,m],estimator=m,i=i,camera=True,group='servo',split='engineering')
    def guard(self,j):
        # Guard first-rung panels and the conditional paired estimator independently.
        if j['pool']!='L3':return 0
        remaining=max(0,12388608-self.first_issued) if not j.get('first') else 0
        est=max(0,822912-self.b2_issued) if not j.get('b2') and not j.get('first') else 0
        return remaining+est
    def advance(self):
        super().advance()
        if not self.qa:return
        # If all first panels are settled, budgets blocked only by the sealed B2 reserve must terminate explicitly.
        if self.first_issued>=12388608:
            cap,spent,held=self.q.balance('L3')
            if not held:
                for k,s in self.q.db.execute("select job,spec from jobs where pool='L3' and state='ready'").fetchall():
                    j=json.loads(s)
                    if spent+j['bound']+self.guard(j)>cap:
                        self.q.db.execute("update jobs set state='budget' where job=? and state='ready'",(k,))
                        self.note('budget-'+k,reason='protect conditional B2-est reservation',pool='L3')
def execute(j,d,cost):
    if j.get('revision_sha'):
        assert j['revision_sha']==rev() and j['contract']==CONTRACT
        from .contract import trial
        return trial(j,d,cost)|dict(revision_sha=j['revision_sha'],contract=CONTRACT)
    return original(j,d,cost)
original=rt.execute
class Service(rt.Controller):
    def spawn(self,slot,warp=False):
        exe=str(WENV) if warp else sys.executable
        with (R/f'logs/r2-{slot}.log').open('ab') as log:
            return subprocess.Popen([exe,'-u','-m','scripts.mm10.revisions.live','worker',slot],stdin=subprocess.PIPE,stdout=log,stderr=subprocess.STDOUT)
    def run(self):
        q=self.q;graph=Graph(q);sentinel=R/'STOP'
        # Provide room for a paired second-window learner and for the isolated backend check.
        rt.SLOTS.update(L6=7)
        while True:
            recover(q)
            if (R/'queue/r2-reload').exists():return 42
            n=q.db.execute('select count(*) from receipts').fetchone()[0]
            if not sentinel.exists() and (n!=self.count or time.monotonic()-self.last>=15):
                with (R/'dependencies.lock').open('a') as f:
                    fcntl.flock(f,fcntl.LOCK_EX);graph.advance()
                self.count=n;self.last=time.monotonic()
            active=q.active();ready=q.ready()
            if not self.prev or time.monotonic()-self.prev['mono']>10:
                self.prev=sample(self.prev)
                append(R/'queue/resources.jsonl',self.prev|dict(gpu_slots=graph.gpu_slots(),active=len(active),receipts=n,revision=graph.rev))
            if sentinel.exists():status='draining' if active else 'stopped'
            else:
                # No task can lose its reservation. A long learner blocks only its own slot.
                if ready:self.dispatch(ready,active,graph)
                status='running' if q.active() else 'waiting'
            if not sentinel.exists() and not q.active() and not q.ready():
                graph.advance()
                if not q.active() and not q.ready():status=graph.final()
            if not self.current or time.monotonic()-self.current>5 or status not in ('running','waiting'):
                snapshot(q,self.prev,status);self.current=time.monotonic()
            if status not in ('running','waiting','draining'):
                if status!='stopped':write(R/'queue/terminal.json',dict(at=now(),state=status))
                return 0
            time.sleep(.8 if active or ready else 2)
def main():
    op=sys.argv[1]
    if op=='worker':
        rt.execute=execute;return rt.worker()
    if op=='prepare':
        assert (R/'acceptance.json').is_file()
        assert source()==read(R/'pin.json')['code']
        assert not (R/'STOP').exists()
        seal(R/'pins/command-v2.json',instruction())
        print('revision',rev());return
    assert op=='controller'
    with (R/'queue/controller.lock').open('a') as l:
        fcntl.flock(l,fcntl.LOCK_EX)
        if (R/'queue/terminal.json').exists():return
        q=db();s=Service(q)
        event(q,'revision2','started',owner=ident(),adopted=[k for k,t,o in q.active()],revision=rev())
        return s.run()
if __name__=='__main__':sys.exit(main())
