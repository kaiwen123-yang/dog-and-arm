"""Run-local immutable inputs, paid pools and hardware-free process identity."""
import os, sys, json, socket, subprocess, time, hashlib
from pathlib import Path
from functools import lru_cache
from scripts.mm08.io8 import (REPO, R as OLD, O as M7, read, write, sha, atomic, seal,
                              append, now, start, key)
from scripts.mm09.ledger import Ledger
from scripts.mm09.flow import PLAN,TASKS
P=read(PLAN)
ID=P['id']
R=Path(P['background']['root'])
CODE=REPO/'scripts/mm09'
OUT=REPO/'results/multimodal/mm09_20261210'
REG=sha(PLAN)
BOOT=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
HOST=socket.gethostname()
WENV=R.parent/'mm05-20261202/F/warp-env/bin/python'
E0=OLD/'L5/E0-wide-v1/u40960.pt'
NAV=M7/'L2/A/1702/deploy-u0524288.pt'
C=P['caps']
CAPS={**C['native_initial'],**C['native_conditional'],'confirm':C['native_confirm_only'],
      'student':C['student_optimizer_steps'],'vision':C['vision_optimizer_steps'],
      'rl':C['rl_optimizer_steps'],'warp':C['warp_dev_decisions'],'io':0}
assert sum(CAPS[x] for x in [*P['lanes'],*C['native_conditional'],'confirm'])==48000000
def git(*a):
    return subprocess.check_output(['git',*a],cwd=REPO,text=True).strip()
def ident(pid=None):
    pid=pid or os.getpid()
    born=start(pid)
    cmd=sha(f'/proc/{pid}/cmdline')
    while cmd==hashlib.sha256(b'').hexdigest():
        if born is None or start(pid)!=born:raise ProcessLookupError(pid)
        time.sleep(.01)
        cmd=sha(f'/proc/{pid}/cmdline')
    return dict(host=HOST,boot=BOOT,pid=pid,born=born,cmd=cmd)
def alive(o):
    if o['host']!=HOST:return None
    if o['boot']!=BOOT or not o['born'] or start(o['pid'])!=o['born']:return False
    try:return True if sha('/proc/%d/cmdline'%o['pid'])==o['cmd'] else None
    except FileNotFoundError:return False
def db():
    q=Ledger(R/'state.sqlite',CAPS)
    q.db.execute('PRAGMA busy_timeout=30000')
    q.db.execute('PRAGMA synchronous=FULL')
    return q
def dst(k):return R/'jobs'/k
def result(k):return read(dst(k)/'result.json')
def locked(k,f):
    p=dst(k)/f
    assert sha(p)==result(k)['files'][f],(k,f,'identity mismatch')
    return p
def emit(p,**values):
    write(p,dict(at=now(),**values))
def digest_code():
    return key({p.name:sha(p) for p in sorted(CODE.iterdir()) if p.suffix in ('.py','.sh')})
def budgets(q):
    return {k:dict(cap=c,paid=n,held=h,open=k not in C['native_conditional'] or (R/'release'/k).is_file())
            for k,c,n,h in q.db.execute('select * from pools')}
def scene(name,i):
    import numpy as np
    from scripts.mm07.common import TASKS as pairs
    stream=int(hashlib.sha256((ID+'/'+name).encode()).hexdigest()[:8],16)
    p,v,s=[np.random.default_rng(x) for x in np.random.SeedSequence([stream,i]).spawn(3)]
    side,goal=pairs[i%4]
    dx,dy=p.uniform(-.04,.04,2)
    yaw=p.uniform(-4,4)
    if name.startswith('stress'):yaw=(-20,20)[(i//4)%2]+p.uniform(-.25,.25)
    return dict(id=f'MM09-{name}-{i:06}',scene='tr_nominal',split=name,draw_index=i,side=side,goal=goal,
        perturbation=dict(dx=dx,dy=dy,yaw=yaw),panel_rgb=v.uniform(.25,.85,3).tolist(),floor_rgb=v.uniform(.55,.82,3).tolist(),
        floor_seed=int(v.integers(2**31)),light=v.uniform(.87,1.13),physics_stream=int(s.integers(2**31)),
        physics_recipe='nominal',look='look0',size=128,role='teacher',method='P6',nominal_yaw=bool(abs(yaw)<=4))
SPLITS=dict(accept=8,train=2560,diagnostic=512,dev=128,full=128,engineering=128,
            percept=64,stress=256,stressTrain=256,visual=128,transfer=128,nav=128,final=128,
            checkG3=128,checkG4=128,checkG5=64,checkEng=128,checkVis=128)
@lru_cache(None)
def draws(name):
    p=R/'splits'/(name+'.json')
    assert sha(p)==read(R/'lock.json')['splits'][name]
    return read(p)
def prepare():
    import mujoco, numpy as np
    from learning.multimodal.judge import PHASES
    from scripts.mm08.g2_data import gate
    from scripts.mm09.flow import replay
    gate()
    assert mujoco.__version__=='3.3.0' and len(PHASES)==12
    prior=read(OLD/'splits/lock.json')
    assert all(sha(REPO/f)==h for f,h in prior['source'].items())
    for part in ['A/kinematic.json','B/native-models/pull.mjb','B/native-models/push.mjb']:
        p=R/part;p.parent.mkdir(parents=True,exist_ok=True)
        if not p.exists():p.symlink_to((OLD/part).resolve(strict=True))
        assert p.resolve()==(OLD/part).resolve()
        assert sha(p)==(prior['kinematic'] if p.suffix=='.json' else prior['models'][p.stem])
    assert sha(NAV)==prior['models']['panels/A/1702/u524288/final']
    assert sha(M7/'L2/A/1702/deploy-u0065536.pt')==prior['models']['A1702/u65536']
    assert sha(E0)==read(E0.with_suffix('.json'))['sha256']
    heads={}
    for fam,seed in [('A',1803),('B-local',1802),('B-local',1803)]:
        p=OLD/f'advance/models/{fam}/{seed}/u131072.pt'
        assert sha(p)==read(p.with_suffix('.json'))['sha256']
        heads[f'{fam}-{seed}']=sha(p)
    replayed=replay()
    assert len(replayed['branches'])==9 and len(replayed['unique_work_types'])==8 and not replayed['nominations']
    seal(R/'replay.json',replayed)
    splits={};used=set()
    for name,n in SPLITS.items():
        batch=[scene(name,i) for i in range(n)]
        for x in batch:
            h=key([x['side'],x['goal'],x['perturbation']]);assert h not in used;used.add(h)
        path=R/'splits'/(name+'.json');seal(path,batch);splits[name]=sha(path)
    xml={p.name:sha(p) for p in (REPO/'sim/scenes').glob('*.xml')}
    assert xml and not git('diff','--name-only',P['baseline'],'--','sim','learning','config','scripts/mm07','scripts/mm08','scripts/multimodal')
    seal(R/'lock.json',dict(run=ID,registration=REG,base=P['baseline'],inputs=prior['source'],
          xml=xml,models=prior['models'],kinematic=prior['kinematic'],old_heads=heads,e0=sha(E0),
          splits=splits,sizes=SPLITS,unique=len(used),native=P['native'],numpy=np.__version__,
          protocol='frozen ordered splits. check* single nomination only, paired across seeds. final sealed.',
          roles=['privileged_teacher','privileged_student','estimated_engineering','onboard_student']))
    q=db();q.db.execute('PRAGMA journal_mode=WAL')
    q.db.executescript("""CREATE TABLE IF NOT EXISTS aux(token TEXT PRIMARY KEY, pool TEXT, held INTEGER, paid INTEGER);
    CREATE TABLE IF NOT EXISTS openings(name TEXT PRIMARY KEY,manifest TEXT);
    CREATE TABLE IF NOT EXISTS signals(name TEXT PRIMARY KEY, value TEXT);
    CREATE TABLE IF NOT EXISTS errors(sig TEXT PRIMARY KEY,n INTEGER);
    CREATE INDEX IF NOT EXISTS state_idx ON jobs(state);""")
    assert q.db.execute('pragma integrity_check').fetchone()[0]=='ok'
    q.close()
    print(now(),'sealed',len(used),sha(R/'lock.json'),HOST,flush=True)
if __name__=='__main__': prepare()
