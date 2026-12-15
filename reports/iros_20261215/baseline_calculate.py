"""Read-only algebra checks. Usage: python -B baseline_calculate.py shadow [--old-records]."""
from baseline_geometry import *
from baseline_screen import *
def compute():
    proposals=[('push',25,[0,0,0,0]),('pull',60,[0,0,0,0]),
               ('push',25,[.035,0,.002,.15]),('pull',60,[-.06,0,.002,.15]),
               ('push',25,[.035,6,.002,.15])]
    rows=[]
    for side,goal,params in proposals:
        g=geometry(side,goal,params,101)
        g.update(screen(side,goal,params,101))
        rows.append(g)
    out=dict(scope='Nominal static IK and conservative wheel envelope at discrete angles. Not a physics rollout.',
        reach=necessary(),rows=rows)
    if '--old-records' in sys.argv:
        out['fk_gap_check_n_max_mm']=audit_recordings(Path.cwd())
    print(json.dumps(out))
if __name__=='__main__':compute()
