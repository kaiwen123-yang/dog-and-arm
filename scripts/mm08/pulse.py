"""Audit old DART commands and correct only cells where the historical covariance was empty."""
from scripts.mm08.io8 import *
from collections import Counter
import numpy as np
def inputs(p):
    row=read(p/"result.json")
    assert row["split"]=="train" and row["inherited"]==2
    labels=np.load(p/"labels.npy",mmap_mode="r")
    with np.load(p/"motion.npz") as motion:cmd=motion["controls"]
    assert cmd.shape==(len(labels),9)
    return row,labels,cmd
def check():
    samples=[]; old=Counter(); counts=Counter()
    for i in range(248):
        row,y,a=inputs(R/f"cases/dart-{i:03}")
        assert row["id"]==f"dart-{i:03}" and row["task"]==TASKS[i%4]
        changed=np.flatnonzero(abs(a[:,2:8]-y[:,113:119]).max(1)>1e-7)
        if len(changed):
            assert changed.tolist()==[2,3,4,5,6]
            old[row["task"]]+=1
        else:samples.append(i)
        counts[row["task"]]+=1
    assert len(samples)==186 and old=={"pull25":62}
    seal(R/"audit/dart-reconciliation.json",dict(teacher_from_settle=counts,real_pulses=old,clean_without_noise=len(samples),
         unchanged_indices=samples,excluded_from_perturbed_rate=True,reason="empty MM07 stage 2 cells in three tasks"))
    return samples
def calibrate():
    pool=[[] for _ in TASKS];refs=[]
    for i in range(64):
        p=R/f"cases/err-{i}"
        row,y,cmd=inputs(p)
        assert row["actor_sha"]==REG["baseline_final"]["panels/A/1702/u524288/final"] and row["task"]==TASKS[i%4]
        mask=(y[:25,120]==1)&(y[:25,121]==2)
        residual=cmd[:25][mask]-y[:25][mask,111:120]
        pool[i%4].extend(residual.astype("float64"))
        refs.append(dict(id=row["id"],motion=sha(p/"motion.npz"),labels=sha(p/"labels.npy")))
    count=np.zeros((4,12),int);cov=np.zeros((4,12,9,9))
    for j,x in enumerate(pool):
        count[j,2]=len(x)
        assert len(x)>=200
        cov[j,2]=np.cov(np.asarray(x).T)
        assert np.min(np.diag(cov[j,2])[2:8])>0
    p=R/"audit/pulse-calibration.json"
    seal(p,dict(count=count.tolist(),covariance=cov.tolist(),sources=refs,rule="first 25 ticks after settle, valid labels only, 0.12 times zero-mean empirical errors, arm axes only, ticks 2 to 6",version=2))
    return sha(p)
def make():
    missing=check();h=calibrate()
    jobs=[dict(name=f"pulse-{i:03}",role="L4_L5_shared",lane="pulse",mode="dart",i=i,stage=2,calibration=h,collect=True) for i in missing]
    seal(R/"plans/pulse-v2.json",jobs)
    print(len(jobs),h)
if __name__=="__main__":make()
