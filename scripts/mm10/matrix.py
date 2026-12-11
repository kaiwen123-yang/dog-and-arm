"""Finite MM10 discovery grid. No confirmation, hardware, or MM09 mutations."""
from collections import Counter
from dataclasses import dataclass, asdict
from statistics import median

A = ('pilot-V1-A-c1-r1', 'pilot-V2-A-c0-r1')
B = ('pilot-V2-Bcmd-c0-r0', 'pilot-V3-Bcmd-c0-r0')
H = ('raw', 'vx', 'wz', 'hold', 'arm', 'base')
FITS = tuple(f'm10-{v}-{mix}-{seed}' for seed in (1901,1902)
             for v in ('V1','V2') for mix in ('clean','mixed'))

@dataclass(frozen=True)
class Job:
    lane: str
    trial: str
    i: int
    model: str = ''
    intervention: str = 'raw'
    stage: int = 0
    @property
    def key(self):
        return f'{self.lane}_{self.trial}_{self.model}_{self.intervention}_s{self.stage}_{self.i:04}'
    @property
    def bound(self):
        return 16384 if self.lane=='fit' else {2:1052,3:7752,0:9702}[self.stage]

def grid():
    # Interleaved, so all experiments begin before any broad sweep is drained.
    for m in FITS:
        yield Job('fit','factor',0,m)
    for i in range(128):
        if i<16:
            for m in A:
                for h in H:
                    yield Job('arm','screen',i,m,h,2)
            for m in B:
                for h in ('raw','hold','arm'):
                    yield Job('grip','screen',i,m,h,3)
        if i<32:
            for variant in ('repeat1','repeat2','guard'):
                yield Job('vision',variant,i)
        if i%4<2:
            for setting in ('nominal','rate','lead','both'):
                yield Job('pull',setting,i)
        yield Job('teacher','engineering',i)

def next_jobs(done):
    """One deterministic closure from completed results. Errors never count as misses."""
    def block(js):
        if not all(j.key in done for j in js):
            return None
        return [done[j.key] for j in js]
    for m in FITS:
        j=Job('fit','factor',0,m)
        if j.key in done:
            trials=[Job('eval','reloaded',i,m,a,2) for a in ('raw','hold') for i in range(16)]
            yield from trials
            rows=block(trials)
            if rows:
                for a,subset in [('raw',rows[:16]),('hold',rows[16:])]:
                    if sum(r['new_grip'] for r in subset)>=14:
                        for i in range(128):
                            yield Job('eval','dev',i,m,a,2)
                    else:
                        for i in range(16):
                            yield Job('eval','failed-'+a,i,m,'base' if a=='raw' else 'arm',2)
    for lane,models,phase,arms in [('arm',A,2,H),('grip',B,3,('raw','hold','arm'))]:
        for m in models:
            trials=[Job(lane,'screen',i,m,h,phase) for h in arms for i in range(16)]
            rows=block(trials)
            if not rows:
                continue
            # Both policies see all remaining same-draw comparisons. Only handoff is assisted.
            flags=['raw','hold']
            if lane=='arm':
                flags+=['vx','wz'] if any(r['events']>=3 for r in rows[:64]) else ['handoff','arm']
            else:
                flags+=['base'] if any(r['new_grip'] for r in rows[:32]) else ['handoff']
            for i in range(16,64):
                for h in flags:
                    yield Job(lane,'paired',i,m,h,phase)
    controls=[Job('vision',v,i) for v in ('repeat1','repeat2','guard') for i in range(32)]
    z=block(controls)
    if z:
        def evidence(xs):
            return (sum(x['events']>=2 for x in xs),
                    sum(x['vision']['armed'] and x['events']<2 for x in xs))
        a,b,c=map(evidence,(z[:32],z[32:64],z[64:]))
        if c[0]>=max(a[0],b[0]) and c[1]<min(a[1],b[1]):
            for i in range(32,128):
                yield Job('vision','guard',i)
        else:
            # Diagnostic only. Never eligible for an onboard score.
            for i in range(32):
                yield Job('vision','oracle_xy',i)

def summary(done):
    groups={}
    for r in done.values():
        j=Job(**r['spec'])
        k=j.key.rsplit('_',1)[0]
        groups.setdefault(k,[]).append(r)
    out={}
    for k,rs in sorted(groups.items()):
        if rs[0]['spec']['lane']=='fit':
            out[k]={'updates':rs[0]['updates'],'sampled':rs[0]['sampled']}
            continue
        def n(f):return sum(bool(f(x)) for x in rs)
        out[k]=dict(n=len(rs),inherited=sorted(set(x['inherited'] for x in rs)),
           assisted=n(lambda x:x['assisted']),settled_new=n(lambda x:x['inherited']<2<=x['events']),
           reach_new=n(lambda x:x['inherited']<3<=x['events']),
           grips=n(lambda x:x['new_grip']),full=n(lambda x:x['full_from_start']),
           armed_without_settle=n(lambda x:x.get('vision') and x['vision']['armed'] and x['events']<2),
           median_min_tcp_mm=1000*median(x['nearest_tcp_m'] for x in rs),
           failures=Counter(x['failure'] for x in rs if x['failure']))
    return out
