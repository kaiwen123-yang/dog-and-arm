"""D54 dynamic scheduler. The worker executable, cases and physics are unchanged."""
import factor,program
from pathlib import Path as P
base=factor.limit
def available(prev,active):
    cur,res=base(prev,active)
    cpu,mem,io=res['pressure']
    # No wall deadline. SCHED_IDLE at the kernel level. Do not starve when other
    # consumers use the reserved cores. Do not bypass pause, memory or IO pressure.
    if not P('HOLD').exists() and res['free_GiB']>=60 and res['anon']<=88 and mem<=.5 and io<=3:
        floor=4 if cpu<=8 else 2 if cpu<=14 else 1
        res['cap']=max(floor,res['cap'])
    else:res['cap']=0
    return cur,res
if __name__=='__main__':
    factor.limit=available
    program.main()
