"""Pure synthetic tests of timing, no fresh aperture and loaded latches."""
import unittest
from unittest.mock import patch
from types import SimpleNamespace as NS
import numpy as np
import recovery_test
from recovery_logic import View
from recovery_smooth import Smooth,smooth_path


def run(mode,fault,**kwargs):
    def controller(w,s,*args,**kw):
        return Smooth(w,{'side':'pull'},*args,**kw)
    with patch.object(recovery_test,'Recovery',controller):
        return recovery_test.check(mode,fault,**kwargs)


def view(points,visible):
    return [View(k,k,np.full(6,.001*k),point,k in visible) for k,point in enumerate(points)]


class Checks(unittest.TestCase):
    def test_intact_prefix(self):
        prev,u=run('hold',220)
        new,v=run('recover',220)
        self.assertTrue(np.array_equal(u[:new.start_return],v[:new.start_return]))
        self.assertEqual(prev.trigger,new.trigger)
        self.assertEqual(new.start_return,new.interp_begin)
        self.assertTrue(new.g.confirmed-new.trigger<100)
        self.assertGreaterEqual(new.g.initial_len,55)
        self.assertLessEqual(new.g.initial_len,65)
        self.assertEqual(new.retry,new.accepted+1)
        self.assertTrue(np.all(v[new.trigger:new.retry,8]==v[new.trigger-1,8]))

    def test_unknown(self):
        for position in (238,241,256,298):
            m,u=run('recover',220,disturb=position)
            self.assertTrue(m.g.locked)
            self.assertIsNone(m.retry)
            applied=u.astype('f')
            self.assertTrue(np.all(applied[max(m.trigger,position):]==applied[max(m.trigger,position)-1]))

    def test_no_measurement(self):
        m,_=run('recover',220,loss=True)
        self.assertIsNone(m.retry)
        self.assertIsNone(m.accepted)

    def test_no_fault(self):
        _,u=run('hold',None)
        _,v=run('recover',None)
        self.assertTrue(np.array_equal(u,v))

    def test_slow_edges(self):
        q=view(np.linspace(.35,.15,80),[])
        path=np.array(smooth_path(q,np.ones(6)))
        speed=np.abs(np.diff(path[:,0]))
        self.assertLess(speed[0],speed.max()*.05)
        self.assertLess(speed[-1],speed.max()*.05)
        self.assertLessEqual(speed.max(),.012)
        self.assertTrue(np.array_equal(path[-1],q[0].target))
        self.assertIsNone(smooth_path(q,np.full(6,10.)))

    def test_no_pseudo_view(self):
        m=Smooth(None,dict(side='push'),factory=recovery_test.Synthetic)
        g=m.g
        g.records=view(np.r_[np.linspace(.14,.115,10),np.full(21,.102)],{15,20,25})
        s=NS(tcp=.102,tick=30)
        self.assertIsNone(g.choose(s))
        g.current_fit=True
        anchor,route=g.choose(s)
        self.assertGreater(anchor.clearance,.110)
        self.assertFalse(anchor.measured)
        self.assertEqual(g.source,'prior_FK_multiview')


if __name__=='__main__':
    unittest.main()
