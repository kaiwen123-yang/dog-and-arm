"""Single-factor tests at the same exact grasp as 90. Not used for selection."""
from confirm90 import *
def factor():
    with restrict():
        setup(Reserve)
        for k,h in load('delivery/repeat.plan.json')['sources'].items(): assert sha(Path(k).read_bytes())==h
        full=load('receipts/repeat-pull60-90-both-quiet-p6.json')
        assert full['case']['opts']==FINAL
        jobs=[dict(make(name,FINAL),wheels=w,posture=p) for name,w,p in [
                ('bodyoff',False,False),('legoff',True,False),('wheeloff',False,True)]]
        jobs.extend([make(name,dict(FINAL,**delta)) for name,delta in [
                 ('yawoff',dict(sync=0.)),('jawoff',dict(pinch=0)),('speedoff',dict(speed=1.8))]])
        rows=runset('factor',jobs,INPUTS+['src/factor90.py'])
        check('factor',rows)
        assert all(r['switch_time']==full['switch_time'] and r['observed_X_N']==full['observed_X_N'] for r in rows if r['case']['wheels'] and r['case']['posture'])
if __name__=='__main__':factor()
