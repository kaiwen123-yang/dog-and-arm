"""Static timing check on the archived draft only. No control or physics call."""
import ast,json,hashlib,math
from pathlib import Path
D=Path(__file__).resolve().parent
f=D.parent/'IROS-腿臂协同开门'/'训练协同'/'D003'/'src'/'factors.py'
b=f.read_bytes()
tree=ast.parse(b)
c=next(v.value for v in tree.body if isinstance(v,ast.Assign) and v.targets[0].id=='PARAM')
params={k.arg:ast.literal_eval(k.value) for k in c.keywords}
assert params['feedback_begin']==49 and params['terminal_span']==125
assert b"fade((t-PARAM['feedback_begin'])/34)" in b
def smooth(t):
    z=min(1,max(0,t))
    return z**3*(10-15*z+6*z*z)
span=params['terminal_span']
a=[j-params['start_delay_ticks']*math.sin(math.pi*j/(params['start_join']-params['start_first']))**2 for j in range(params['start_join']-params['start_first']+1)]
m=[t+(span-t)*smooth(t/span/params['terminal_flat']) for t in range(span+1)]
def stats(x):
    v=[b-a for a,b in zip(x,x[1:])]
    return {'advance_min_ticks':min(v),'advance_max_ticks':max(v),'advance_max_index':v.index(max(v)),'stationary_intervals':sum(abs(k)<1e-10 for k in v),'max_ahead_ticks':max(q-i for i,q in enumerate(x)),'max_behind_ticks':max(i-q for i,q in enumerate(x))}
r=json.loads((D/'phase.json').read_text(encoding='utf8'))['rows']
hi=[x for x in r if x['load']=='hi' and x['task'].startswith('pull')]
first=min(x['end_s'] for x in hi)
bound=[{'tick':t,'ms_before_earliest_failure':round(1000*(first-.02*t),4),'bound_mm':1000*params['max_displacement_m']*smooth((t-params['feedback_begin'])/34)} for t in range(49,math.floor(first/.02)+1)]
print(json.dumps(dict(source=hashlib.sha256(b).hexdigest(),A=stats(a),C=stats(m),B_target_max_before_IK_on_K_clock=bound,note='Static equations only. Template index advance is not physical velocity. Bounds apply to B alone at the old K prefix before the earliest force failure, given zero initial displacement. A can change this trajectory. No materialized command or rollout.'),ensure_ascii=False,indent=2))
