"""Contract tests. No simulation results and no network access."""
import unittest
import ast
from pathlib import Path
import numpy as np
from sup_core import Adapter, visible, revoked, retreat, S


class Case:
    def __init__(self, variant):
        self.ctrl = Adapter(variant,np.r_[np.zeros(22),.05],np.r_[np.ones(22),.05],
                            np.ones(4), lambda q:np.array([q[0],0,0]))
        self.tick = 0
        self.previous = np.r_[np.zeros(8), .6].astype('f')
        for _ in range(15):
            self.sense()
        self.ctrl.arm_start(self.previous)
        for i in range(6):
            self.previous[2] += .01
            self.ctrl.armed_step(self.previous)
            self.sense()

    def sense(self,x=0.,handle=.4,jaw=.08,noise=0):
        p = np.zeros(52)
        p[16:22] = self.previous[2:8]
        p[22], p[48] = jaw,-1.
        t = self.tick
        obs = dict(p=p,prev=np.r_[np.zeros(16),self.previous[2:]],executor=(),
                   time=.02*t,image=() if t%5==0 else None,image_t=.02*(t-t%5),
                   oracle=noise,phase=noise,expert=noise,teacher_phase=noise,
                   failure=noise,success=noise,tick=noise)
        e = np.array([x,0.,0.,1.,handle,0.,0.,0.])
        result = self.ctrl.read(t,visible(obs),e,True,.001,self.previous if t else None)
        self.tick += 1
        return result

    def move(self,first=False,**opts):
        s = self.sense(**opts)
        if first:
            self.ctrl.start(s)
        z = self.ctrl.branch(s)
        self.previous = np.array(z,'f')
        return z


class Tests(unittest.TestCase):
    def test_compile(self):
        ast.parse(Path(__file__).with_name('sup_native.py').read_text(encoding='utf8'))

    def test_threshold(self):
        self.assertFalse(revoked(True,3,[.014,0,0,1],True))
        self.assertTrue(revoked(True,2,[.0141,0,0,1],True))
        self.assertFalse(revoked(True,4,[.02,0,0,1],True))
        self.assertTrue(revoked(True,2,[0,0,0,1],False))

    def test_early_unknown(self):
        for kw in [dict(handle=.08),dict(jaw=.044)]:
            h = Case('remeasure')
            z = h.move(True,**kw)
            self.assertTrue(h.ctrl.locked)
            self.assertEqual(h.ctrl.h.state,S.LOAD_UNKNOWN)
            for _ in range(20):
                self.assertEqual(z,h.move())

    def test_held_or_cleared(self):
        for v in ['hold','remeasure','restation']:
            h = Case(v)
            before = tuple(h.previous[2:].tolist())
            self.assertEqual(h.move(True,x=.017),(0.,0.)+before)
            for _ in range(125):
                if h.ctrl.resumed:
                    break
                z = h.move()
                if v=='hold':
                    self.assertEqual(z,(0.,0.)+before)
                self.assertEqual(z[:2],(0.,0.))
            self.assertEqual(h.ctrl.resumed,v!='hold')
            self.assertEqual(h.ctrl.locked,v=='hold')

    def test_replan(self):
        for v in ['remeasure','restation']:
            h = Case(v)
            h.move(True,x=.017)
            for _ in range(70):
                z = h.move(x=.016)
            self.assertEqual(h.ctrl.station,int(v=='restation'))
            self.assertEqual(z[0]>0,v=='restation')

    def test_hidden(self):
        one, two = Case('restation'), Case('restation')
        for k in range(70):
            self.assertEqual(one.move(k==0,x=.011,noise=None),
                             two.move(k==0,x=.011,noise={'oracle':1e12,'future':object()}))
        self.assertEqual(one.ctrl.events,two.ctrl.events)

    def test_route(self):
        self.assertIsNone(retreat([[0.]*6,[.03]*6]))
        self.assertIsNone(retreat([[0.]*6,[float('nan')]*6]))
        route = retreat(np.linspace(np.zeros(6),np.ones(6)*.5,201))
        self.assertLess(len(route),50)
        self.assertTrue(np.array_equal(route[-1],np.zeros(6)))

    def test_no_ack(self):
        h = Case('remeasure')
        h.move(True,x=.015)
        for _ in range(25):
            if h.ctrl.pending is not None:
                break
            h.move()
        self.assertIsNotNone(h.ctrl.pending)
        h.previous[2] += .001
        self.assertRaises(ValueError,h.move)


if __name__=='__main__':
    unittest.main()
