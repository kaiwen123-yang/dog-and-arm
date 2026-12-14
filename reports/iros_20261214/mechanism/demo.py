"""Synthetic algebra checks only. Does not test any door or physical actuator."""
import json
import unittest
import numpy as np
from operators import (arm_reserve, joint_reserve, by_cuts, incidence, projector,
                       cycle_attention, coupling, jacobian, clipped_gradient)


def fixture():
    # Toy start and finish residuals in dimensionless units. b takes effect late.
    # |0.8+a|, |-1.2+a+b| and |b| must be <= 1-r.
    A=np.array([[1],[-1],[1],[-1],[0],[0]],float)
    D=np.array([[0],[0],[1],[-1],[1],[-1]],float)
    w=np.ones(6)
    h=np.array([.2,1.8,2.2,-.2,1.,1.])
    return A,D,w,h,[(-.6,.6)],[(-1.,1.)]


def fd(fun,x):
    eye=np.eye(len(x))
    d=1e-5
    return np.asarray([(fun(x+d*e)-fun(x-d*e))/(2*d) for e in eye]).T


class Checks(unittest.TestCase):
    def test_conditional_cut(self):
        A,D,w,h,ba,bb=fixture()
        _,r,g,_=arm_reserve(A,D,w,h,ba,[.22])
        for b in np.linspace(-1,1,21):
            _,r2,_,_=arm_reserve(A,D,w,h,ba,[b])
            self.assertLessEqual(r2,r+g[0]*(b-.22)+1e-8)

    def test_two_solvers(self):
        x,r=joint_reserve(*fixture())
        y,r2,k=by_cuts(*fixture(),[0.])
        self.assertAlmostEqual(r,1./3.)
        self.assertAlmostEqual(r2,r)
        np.testing.assert_allclose(x,y,atol=1e-9)

    def test_multiple_constraints(self):
        rng=np.random.default_rng(21)
        for _ in range(12):
            A=rng.normal(size=(10,3));D=rng.normal(size=(10,2))
            args=(A,D,np.ones(10),rng.normal(size=10),[(-1,1)]*3,[(-.5,.5)]*2)
            x,r=joint_reserve(*args)
            y,s,_=by_cuts(*args,[0.,0.])
            self.assertAlmostEqual(r,s,places=7)

    def test_infeasible_does_not_pass(self):
        A,D,w,h,ba,bb=fixture()
        h[0]=-5;w[0]=0.
        with self.assertRaises(ValueError):
            by_cuts(A,D,w,h,ba,bb,[0.])

    def test_tree(self):
        m=np.array([[1,0],[1,1]],bool)
        p=np.array([.1,.5,.4])
        np.testing.assert_allclose(coupling(m,p,[1,2,-5]),p)
        np.testing.assert_allclose(projector(incidence(m)),0,atol=1e-10)

    def test_cycle_not_rectangle(self):
        m=np.array([[1,1,0],[0,1,1],[1,0,1]],bool)
        B=incidence(m);P=projector(B)
        self.assertAlmostEqual(np.trace(P),1.)
        p=np.ones(6)/6
        v=coupling(m,p,[.3,0,0,.3,0,.9])
        self.assertGreater(np.linalg.norm(v-p),1e-3)
        np.testing.assert_allclose(B@p,B@v,atol=1e-10)

    def test_no_leak(self):
        B=incidence(np.ones((2,3),bool));rng=np.random.default_rng(8)
        Q=rng.normal(size=(6,4));K=rng.normal(size=(7,4));V=rng.normal(size=(7,3))
        use=np.arange(7)<4
        ref=cycle_attention(B,Q,K,V,use)
        self.assertGreater(np.linalg.norm(ref),1.e-6)
        K[4:]+=99.;V[4:]-=43.
        out=cycle_attention(B,Q+B.T@rng.normal(size=(5,4)),K,V,use)
        np.testing.assert_allclose(out,ref,atol=1e-10)
        np.testing.assert_allclose(B@out,0,atol=1e-10)
        np.testing.assert_allclose(cycle_attention(B,Q,K,V,~np.ones(7,bool)),0)

    def test_additive_gauge(self):
        m=np.ones((2,3),bool);B=incidence(m)
        z=np.arange(6)**2/10
        b=np.ones(6)/6
        p=coupling(m,b,z)
        u=coupling(m,b,z+B.T@np.array([.3,-.4,.5,-.8,1.]))
        np.testing.assert_allclose(p,u,atol=1e-10)
        np.testing.assert_allclose(B@p,B@b,atol=1e-10)

    def test_jacobian(self):
        for m in [np.array([[1,1,1],[1,0,1],[0,1,1]],bool),
                  np.eye(3,dtype=bool),np.ones((2,2),bool)]:
            base=np.arange(1,m.sum()+1,dtype=float);base/=base.sum()
            z=np.sin(np.arange(m.sum()));B=incidence(m)
            f=lambda u:coupling(m,base,u,temperature=.7)
            J=jacobian(B,f(z),.7)
            np.testing.assert_allclose(J,fd(f,z),atol=1e-7)
            np.testing.assert_allclose(B@J,0,atol=1e-9)

    def test_ppo_clipping_and_mask(self):
        m=np.ones((2,2),bool);old=np.ones(4)/4.
        z=np.array([.6,-.3,.1,.9])
        use=[True,True,True,True,False]
        f=lambda s:clipped_gradient(m,old,s,old,[0,1,2,3,-1],[2.,-2.,3.,-1.,1e5],use)
        _,g=f(z)
        self.assertGreater(np.linalg.norm(g),1e-6)
        np.testing.assert_allclose(g,fd(lambda x:f(x)[0],z),atol=1e-7)
        _,frozen=clipped_gradient(m,old,z,old,[0,1],[2.,-2.],[True,True])
        np.testing.assert_allclose(frozen,0,atol=1e-9)
        empty=clipped_gradient(m,old,z,old,[-1],[9.],[False])
        self.assertEqual(empty[0],0.)
        np.testing.assert_array_equal(empty[1],0.)

    def test_mixed_does_not_imply_both_required(self):
        observed=np.array([1.,0.,1.,1.])
        change=np.array([1.,-1.,-1.,1.])
        self.assertEqual(change@observed,1.)
        self.assertEqual(observed[3]-observed[:3].max(),0.)
        self.assertEqual(change@np.array([1.,2.,3.,4.]),0.)


if __name__=="__main__":
    a=fixture()
    point,joint=joint_reserve(*a)
    _,fixed,_,_=arm_reserve(*a[:-1],[0.])
    print(json.dumps(dict(example="dimensionless_synthetic",arm_only=fixed,joint=joint,
                          plan=point.tolist(),cut_iterations=by_cuts(*a,[0.])[2],
                          robot_rollouts=0,training_steps=0)))
    unittest.main()

