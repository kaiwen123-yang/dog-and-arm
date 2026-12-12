"""Synthetic adaptation checks only. Does not import or run MuJoCo."""
from types import SimpleNamespace as NS
import unittest
import json
import numpy as np
from recovery_rz import Recovery,FIELDS
from recovery_logic import View,select_view


class Estimate:
    def __init__(self):
        self.k=-1
        self.depth=NS(estimate=self.estimate)
        self.lost=False
    def __call__(self,a,engaged):
        self.k+=1
        return np.array([0.,0.,0.,1.,.4,0.,0.,0.]),True
    def estimate(self,p,z,m):
        return None if self.lost else np.array([0.,0.,0.,.4,0.,0.])


class Synthetic:
    def __init__(self,w,s):
        self.est=Estimate()
        self.mp=NS(scale=np.r_[np.ones(22),.05],offset=np.r_[np.zeros(22),.05])
        self.nav=NS(obs=NS(cursor=0,switch=20,armed=False,nav=NS(coefs=np.ones(4))),
                    phases=np.r_[np.zeros(20),np.full(300,2),np.full(300,3)],
                    wrist=NS(pose=lambda q: (np.array([q[0],0,0]),None)))
        self.engage=None
        self.interp=[False]
        self.hold=False
        self.clock=0
        self.offset=np.zeros(6)

    def act(self,a):
        k=self.clock
        self.clock+=1
        e,ok=self.est(a,self.engage is not None)
        if k==20:
            self.engage=k
            self.nav.obs.armed=True
        if abs(e[0])>.014:
            self.hold=True
        c=self.nav.obs.cursor
        cmd=np.r_[0.,0.,a['prev'][16:]]
        if not self.hold:
            cmd[2]=max(0.,(c-20)*.001)
            cmd[8]=.8 if c>70 else -.2
            self.nav.obs.cursor+=1
        return cmd,e,ok


def check(mode,fault,*,disturb=None,loss=False,noise=None):
    m=Recovery(None,None,mode,fault,factory=Synthetic)
    prev=np.zeros(23,'f')
    rows=[]
    for k in range(390):
        p=np.zeros(52,'f')
        p[16:22]=prev[16:22]
        p[22]=.05+.05*prev[22]
        p[48]=-1.
        if k==disturb:
            p[45]=.0101
        if loss and m.trigger is not None:
            m.est.lost=True
        o=dict(p=p,prev=prev.copy(),executor=np.zeros(4),image=([1],[1],[1]) if k%5==0 else None,
               image_t=(k//5)*.1,time=.02*k,phase=noise,oracle=noise,teacher_phase=noise)
        cmd,e,ok=m.act(o)
        prev[16:]=cmd[2:]
        x=m.diag()
        assert len(x)==len(FIELDS) and np.isfinite(x).all()
        rows.append(cmd)
    json.dumps(m.report(),allow_nan=False)
    return m,np.asarray(rows)


class Tests(unittest.TestCase):
    def test_pair(self):
        h,u=check('hold',220)
        r,v=check('recover',220)
        self.assertEqual(h.trigger,r.trigger)
        self.assertTrue(np.array_equal(u[:r.trigger+1],v[:r.trigger+1]))
        self.assertIsNotNone(r.g.confirmed)
        self.assertLess(r.g.confirmed-r.trigger,100)
        self.assertGreaterEqual(r.accepted-r.g.confirmed,62)
        self.assertEqual(r.retry,r.accepted+1)
        self.assertFalse(r.hold)
        self.assertTrue(h.hold)
        self.assertTrue(np.array_equal(v[r.trigger],v[r.trigger-1]))
        self.assertTrue(np.all(v[r.trigger:r.retry+15,8]==v[r.trigger-1,8]))

    def test_clock_and_hidden(self):
        m,u=check('recover',220)
        s,v=check('recover',220,noise=np.nan)
        self.assertTrue(np.array_equal(u,v))
        self.assertEqual(m.report(),s.report())

    def test_narrow(self):
        m,u=check('recover',30)
        self.assertTrue(m.g.locked)
        self.assertIsNone(m.retry)
        self.assertTrue(np.all(u[m.trigger:]==u[m.trigger-1]))

    def test_rate_latches(self):
        for k in (237,240,241,256):
            m,u=check('recover',220,disturb=k)
            self.assertTrue(m.g.locked)
            self.assertIsNone(m.retry)

    def test_occluded(self):
        m,_=check('recover',220,loss=True)
        self.assertIsNone(m.retry)
        self.assertIsNone(m.accepted)

    def test_no_event(self):
        h,u=check('hold',None)
        r,v=check('recover',None)
        self.assertIsNone(r.trigger)
        self.assertTrue(np.array_equal(u,v))

    def test_route(self):
        long=[View(j,j,np.full(6,j*.010),.3 if not j else .2,not j) for j in range(95)]
        self.assertIsNone(select_view(long,np.ones(6)))
        long[0].clearance=.201
        self.assertIsNone(select_view(long[:15],np.ones(6)))


if __name__=='__main__':
    unittest.main()
