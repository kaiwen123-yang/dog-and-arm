"""Follow-up from observed stalled advancement. No changes to other running controllers."""
from intervene import source,proposal,f,fcntl,P,patch,ProcessPoolExecutor,base_save
from midarc import MidArc
FILES=f.sources+['src/reseat.py','src/intervene.py','src/midarc.py','src/midrun.py']
def budget(prev,active):
    cur,res=original(prev,active)
    # Preserve two cores for other work even when the other two pools are busy.
    slack=max(0,23-int(round(max(0,res['used']-active))))
    res['cap']=min(4,slack) if res['free_GiB']>60 and res['anon']<88 and max(res['pressure'])<2 and not P('HOLD').exists() else 0
    return cur,res
original=f.limit
def worker(*a,**k):return ProcessPoolExecutor(**dict(k,max_workers=4))
def status(path,obj):return base_save('mid-status.json' if str(path)=='status.json' else path,obj)
sets=[(0,0,0,0),(6,0,0,0),(12,0,0,0),(0,1.,0,0),(0,1.7,0,0),(0,0,0,.6),
    (0,1.5,.8,0),(0,.8,1.2,.5),(6,.9,0,0),(12,1.6,0,0),(12,.8,0,.45),(12,0,0,.65)]
def case(i,n):
    p,y,z,t=sets[n]
    return dict(proposal(i,'combined'),group='mid%02d'%n,middle=dict(cycles=p,side=y,press=z,tangent=t))
def verify(r):
    ref=f.history(f.key(source[r['env']]))
    f.same(r,ref,('opening','initial','prefix','profile','task'))
    if r['group']=='mid00':
        v=f.read('receipts/handcombined-pull60-403-both-quiet-p6.json')
        f.same(r,v,('digest','steps','failure','physical_sha','contact_trace_sha','trace_sha'))
def review(stage,rows):
    a=[dict(id=r['id'],passed=r['pass_strict'],loss=r['off_fingers'],deg=r['door_deg'],gap=r['tcp_mm'],
       peak=r['peak_N'],open_s=r['open_steps']*.002,reason=r['failure'],pulse=r['midarc']['extra_pulses'])for r in rows.values()]
    base_save('delivery/'+stage+'.scores.json',a)
if __name__=='__main__':
    with P('mid.lock').open('a') as lock,patch.object(f,'limit',budget),patch.object(f,'save',status),patch.object(f,'ProcessPoolExecutor',worker):
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        f.boot(MidArc)
        runs=f.wave('middle',[case(403,n) for n in range(len(sets))],FILES,verify)
        review('middle',runs)
        # Predeclared order for development only, preserving negative results.
        def criterion(j):
            r=runs[f.key(case(403,j))]
            return (not r['pass_strict'],r['off_fingers']>0,round(-r['door_deg'],1) if not r['pass_strict'] else 0,
                    r['peak_N'],r['open_steps'],j)
        win=min(range(1,len(sets)),key=criterion)
        r=runs[f.key(case(403,win))]
        if r['pass_strict']:
            tests=[case(i,win) for i in sorted(source) if i!=403]
            results=f.wave('middleback',tests,FILES,verify)
            review('middleback',results)
        base_save('delivery/mid.done.json',dict(at=f.now(),screen=12,winner=win if r['pass_strict'] else None,
                 regression=42 if r['pass_strict'] else 0,training=0))
