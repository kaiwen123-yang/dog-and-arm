"""Resume only the 12 registered jobs, preserving existing accepted receipts.
The original verification assumed 'scale < .999999' captured every nonzero change.
Use the first scale < 1 for equality checks. No changes to the policy, gains or physics.
"""
import math,inspect
from pathlib import Path
import soften
def main():
    original=inspect.getsource(soften.one)
    assert original.count('a[:,3]<.999999')==1
    revised=original.replace('a[:,3]<.999999','a[:,3]<1.')
    assert revised.count('put(path,r)')==1
    revised=revised.replace('put(path,r)',"r['audit_revision']='first_not_unity';put(path,r)")
    soften.math=math
    exec(compile(revised,'<verify-first-change>','exec'),soften.__dict__)
    with Path('close.lock').open('a') as lock:
        soften.fcntl.flock(lock,soften.fcntl.LOCK_EX|soften.fcntl.LOCK_NB)
        soften.main()
if __name__=='__main__':main()
