"""Original P6 backside opening uses Balance, since MidArc applies only to front pulls.
Run after opening.py. Reuses the same snapshot code and opening conditions.
"""
import opening as o
import guard92
import inspect
from concurrent.futures import ProcessPoolExecutor
def worker(name):
    assert name.startswith('push')
    old=inspect.getsource(o.Fork)
    assert old.count('class Fork(MidArc):')==1
    cls=old.replace('class Fork(MidArc):','class Fork(guard92.Balance):')
    o.guard92=guard92
    exec(compile(cls,'<back-side-fork>','exec'),o.__dict__)
    row=o.execute(name)
    row['adapter_sha']=o.sha(o.P(__file__).read_bytes())
    row['adapter']='P6 Balance backside opening'
    o.put(o.OUT/(name+'_open.json'),row)
    print(name,row['ready'],row.get('failure'),row['angle_deg'],flush=True)
if __name__=='__main__':
    with o.P('prefix.lock').open('a') as lock:
        o.fcntl.flock(lock,o.fcntl.LOCK_EX|o.fcntl.LOCK_NB)
        plan=o.inputs()
        with ProcessPoolExecutor(max_workers=2,max_tasks_per_child=1) as pool:
            list(pool.map(worker,sorted(k for k in plan if k.startswith('push'))))
        rows=[o.read(o.OUT/(name+'_open.json')) for name in plan]
        o.put(o.P('opening.done.json'),dict(at=o.now(),count=len(rows),ready=sum(r['ready'] for r in rows)))
