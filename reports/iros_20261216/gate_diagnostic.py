"""Post hoc 709 mechanism check only. Fixed time imported from a known run is a diagnostic intervention."""
from midrun import f,P,MidArc,FILES,fcntl,patch,base_save,ProcessPoolExecutor
def ref(m):
    return f.read('receipts/'+('newMoving' if m else 'newStill')+'-pull60-709-both-quiet-p6.json')
when=ref(True)['mode_time']
assert when==3.604 and not ref(False)['depth_mode']
class Gate(MidArc):
    def goal(self,phase,xy,yaw,theta,goal):
        typ=self.c['gate_diagnostic']
        if phase=='open' and self.decision and not self.latched and (
            (typ=='pairedtime' and self.tm>=when) or
            (typ=='extended' and self.tm>.9 and self.contact_z>=1.65)):
            self.latched=True
            self.time_at_entry=self.tm
            self.depth_at_entry=self.contact_z
            self.opt.update(self.c['adjust']['high'])
        return super().goal(phase,xy,yaw,theta,goal)
def spec(m,typ):
    c=ref(m)['case']
    return dict(c,adjust=dict(c['adjust'],threshold=1000.),group='mech'+str(int(m))+typ,gate_diagnostic=typ)
def check(r):
    c=r['case'];b=ref(c['wheels']);control=c['gate_diagnostic']
    f.same(r,b,('initial','prefix','opening','profile','task'))
    if control=='pairedtime':assert r['mode_time']==when
    if control=='off':assert not r['depth_mode']
    if bool(c['wheels'])==(control!='off') and not (not c['wheels'] and control=='extended'):
        f.same(r,b,('digest','trace_sha','physical_sha','contact_trace_sha','steps','failure'))
orig=f.limit
def cap(prev,w):
    cur,res=orig(prev,w)
    allowed=(res['anon']<83 and res['free_GiB']>60 and max(res['pressure'])<2 and not P('HOLD').exists())
    res['cap']=max(0,min(3,24-round(res['used']-w))) if allowed else 0
    return cur,res
def status(path,obj):
    base_save('gate-status.json' if path=='status.json' else path,obj)
if __name__=='__main__':
    with P('gate.lock').open('a') as lock,patch.object(f,'limit',cap),patch.object(f,'save',status),patch.object(f,'ProcessPoolExecutor',lambda *a,**k:ProcessPoolExecutor(**dict(k,max_workers=3))):
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        f.boot(Gate)
        jobs=[spec(m,t)for m,t in [(False,'pairedtime'),(True,'off'),(False,'extended'),(True,'pairedtime'),(False,'off'),(True,'extended')]]
        rr=f.wave('gate709',jobs,FILES+['src/gate_diagnostic.py','src/transfer16.py','src/execute_transfer.py'],check)
        b={k:[r['pass_strict'],r['failure'],r['mode_time'],r['door_deg'],r['open_steps']*.002,r['off_fingers'],r['tcp_mm'],r['peak_N']] for k,r in rr.items()}
        f.save('delivery/gate709.done.json',dict(at=f.now(),n=6,training=0,paired_time_s=when,posthoc=True,
              fields=['passed','failure','gate_s','angle','open_s','lost','gap_mm','peak_N'],records=b))
