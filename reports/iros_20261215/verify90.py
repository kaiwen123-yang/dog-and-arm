"""Frozen candidate. Original-parameter regression and paired single-factor removals."""
from wrist90 import *
POLICY=dict(sync=1.35,cap=20,fade=19,end=52,pinch=3,speed=3.6,early=.42,gripfade=True)
SRC=EXT+['src/verify90.py']
if __name__=='__main__':
    with restrict():
        init()
        base=load('receipts/wr11-pull60-90-both-quiet-p6.json')
        assert base['case']['opts']==POLICY and base['pass_strict']
        study=[make('freeze',POLICY,i,t,d) for i,t,d in [
            (90,'pull60','both'),(40,'pull60','nominal'),(91,'pull60','both'),
            (40,'push25','nominal'),(92,'pull60','both'),(93,'pull60','both')]]
        entries=runset('freeze',study,SRC)
        check('freeze',entries)
        assert all(entries[0][k]==base[k] for k in ('trace_sha','physical_sha','digest','steps'))
        print(now(),'frozen replay matches',flush=True)
        drops=[make(k,dict(POLICY,**off)) for k,off in [
            ('nowrist',dict(sync=0)),('nopinch',dict(pinch=0)),('slow',dict(speed=1.8)),
            ('late',dict(early=0)),('constantjaw',dict(gripfade=False))]]
        drops.extend([dict(make('noheight',POLICY),posture=False),dict(make('parked',POLICY),posture=False,wheels=False)])
        dr=runset('ablate',drops,SRC)
        check('ablate',dr)
