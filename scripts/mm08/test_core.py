import unittest,numpy as np
from scripts.mm08.control import *
from scripts.mm08.runtime import *
class Core(unittest.TestCase):
    def test_local(self):
        rng=np.random.default_rng(1801)
        q=rng.uniform(-1,1,(500,6));z=rng.normal(0,2,q.shape);s=np.array([2.62,1.57,1.48,2.35,1.56,2.96])
        out=local(q,z,s)
        self.assertTrue((abs(out)<=1).all() and (abs(out-q)<=.0500001).all() and (abs(out-q)*s<=.0280001).all())
        np.testing.assert_allclose(local(q,encode_local(q,out,s)[0],s),out,atol=1e-7)
        np.testing.assert_equal(local(q,q*0,s),q)
    def test_alignment(self):
        for c in (.08,.105):
            g=np.array([0.,0.,c,0.,0.,0.]);self.assertAlmostEqual(near_target(g,c,0,.02,0)[0],c-.00054)
            for lead in (.001,.003,.005):
                x,v=near_target(g,c-.02,lead,.02,0)
                self.assertTrue(c-lead<=x<=c)
            g[0]=.011;self.assertEqual(near_target(g,c,.003,.02,.02),(c,0.))
    def test_watermark(self):
        s=dict(file=80*G,inactive_file=70*G,file_dirty=G,file_writeback=0,shmem=5*G)
        m=dict(current=115*G,limit=120*G,stat=s,full10=0.)
        self.assertTrue(admit(m,3*G)[0])
        self.assertFalse(admit(dict(m,full10=3.),3*G)[0])
        self.assertFalse(admit(dict(m,stat=dict(s,inactive_file=0)),3*G)[0])
    def test_unmodified(self):
        self.assertEqual(sha(REPO/REG["formal"]["judge_path"]),REG["formal"]["judge_sha256"])
        self.assertEqual(REG["formal"]["events"],12)
if __name__=="__main__":unittest.main()

