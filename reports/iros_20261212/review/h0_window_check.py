"""Read-only summary of the H0 motion window in a dog-and-arm Git repository."""
import os, subprocess as sp, csv, json, struct, math, statistics as st, hashlib, bisect
os.environ.update(GIT_NO_LAZY_FETCH='1',GIT_OPTIONAL_LOCKS='0')
ref='377938e5b0c9246d6e9b3c1adc3dd39856c56a2d'
directory='results/hardware/h0/20261116_2051/evidence/motion_success/'
def read(name):
    spec=ref+':'+directory+name
    b=sp.check_output(['git','show',spec])
    digest=hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()
    assert sp.check_output(['git','rev-parse',spec]).decode().strip()==digest
    return b.decode('utf-8-sig').splitlines()
def rows(name):
    return list(csv.DictReader(read(name+'.csv')))
def stamp(r):
    return int(r['host_monotonic_ns'])
def ms(d):
    return d/1e6
def summary(arr):
    return [min(arr),st.median(arr),max(arr)]
commands=rows('motion_commands')
move=[r for r in commands if r['command_type']=='move_j']
tx=rows('motion_sdk_tx')
joint=rows('joints')
gripper=rows('gripper')
snap=[json.loads(r) for r in read('arm_snapshots.jsonl')]
current=[f['data']['bus_current'] for r in snap for f in r['drivers']]
ids=['0x155','0x156','0x157']
frames=[r for r in tx if r['id'] in ids]
assert [r['id'] for r in frames]==ids*(len(move)+1)
assert all(f['phase']=='enable' for f in frames[:3])
jt=list(map(stamp,joint))
assert all(b>a for a,b in zip(jt,jt[1:]))
time=[];age=[];errors=[]
for i,r in enumerate(move):
    group=frames[(i+1)*3:(i+2)*3]
    t=stamp(group[0])
    assert (stamp(move[i-1]) if i else 0)<t<stamp(group[1])<stamp(group[2])<stamp(r)
    q=[v/1000 for f in group for v in struct.unpack('>ii',bytes.fromhex(f['data_hex']))]
    errors.append(max(abs(a-math.degrees(b)) for a,b in zip(q,json.loads(r['values']))))
    j=bisect.bisect_left(jt,t)-1
    assert j>=0
    time.append(t)
    age.append(ms(t-jt[j]))
assert max(errors)<.00051
dt=[ms(b-a) for a,b in zip(time,time[1:])]
windows=[i for i in range(8,len(move)) if all(18<=v<=22 for v in dt[i-8:i])
         and len({r['phase'] for r in move[i-8:i+1]})==1]
print(json.dumps(dict(command_count=len(commands),move_j=len(move),tx_calls=len(tx),
    angle_groups=len(frames)//3,max_abs_error_deg=max(errors),feedback=len(joint),gripper=len(gripper),
    joint_period_ms=summary([ms(b-a) for a,b in zip(jt,jt[1:])]),feedback_age_ms=summary(age),
    move_period_ms=summary(dt),too_short=sum(t<1 for t in dt),too_long=sum(t>1000 for t in dt),
    cache_frames=len(snap),bus_current_count=len(current),nonzero=sum(x!=0 for x in current),
    window_candidates=len(move)-8,accepted=len(windows),window_ms=summary([ms(time[i]-time[i-8]) for i in windows]),
    changing_command=sum(len({r['values'] for r in move[i-8:i+1]})>1 for i in windows),
    varying_axes=[i+1 for i,col in enumerate(zip(*(json.loads(r['values']) for r in move))) if max(col)>min(col)]),indent=2))

