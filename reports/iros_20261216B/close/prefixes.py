"""Use this entry point to build both sides of the prefix set from a clean root.
The original opening.py entry assumed all tasks were pulls. The backside uses the
existing Balance law, since MidArc and Reseat explicitly require a front handle.
"""
import opening as o
import pushprefix
from concurrent.futures import ProcessPoolExecutor
def one(name):
    if name.startswith('pull'):return o.worker(name)
    path=o.OUT/(name+'_open.json')
    if not path.exists():pushprefix.worker(name)
    row=o.read(path)
    assert row['adapter_sha']==o.sha(o.P(pushprefix.__file__).read_bytes())
    return row['ready']
if __name__=='__main__':
    with o.P('prefix.lock').open('a') as lock:
        o.fcntl.flock(lock,o.fcntl.LOCK_EX|o.fcntl.LOCK_NB)
        plan=o.inputs()
        freeze=dict(prefix_sha=o.sha(o.P(o.__file__).read_bytes()),source_build=o.verify(),cases=plan)
        if o.P('freeze.json').exists():assert o.read('freeze.json')==freeze
        else:o.put(o.P('freeze.json'),freeze)
        with ProcessPoolExecutor(max_workers=5,max_tasks_per_child=1) as pool:ran=list(pool.map(one,plan))
        o.put(o.P('opening.done.json'),dict(at=o.now(),count=len(ran),ready=sum(ran)))
