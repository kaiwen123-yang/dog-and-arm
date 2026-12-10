"""CPU contract tests. All fake panels and optimizer smoke data are confined to a temporary directory."""
from scripts.mm08.pipeline import *
from scripts.mm08.downstream import fit_delta,load_delta
from scripts.mm08 import sequence
from unittest.mock import patch
import tempfile,unittest
class GateTests(unittest.TestCase):
    def group(self):
        return [dict(task=t,draw=str(i)+t,actor_sha="h",terminal=True,assisted=False,inherited=2,new_grip=i<26,events=4,full_from_start=False) for t in TASKS for i in range(32)]
    def test_g3_thresholds(self):
        a=self.group();a[1]["new_grip"]=False
        self.assertTrue(qualifies(a,"G3"))
        a[2]["new_grip"]=False;self.assertFalse(qualifies(a,"G3"))
        a=self.group()
        for x in a:x["new_grip"]=True
        for x in a[:11]:x["new_grip"]=False
        self.assertFalse(qualifies(a,"G3"))
    def test_exclusions(self):
        for k,bad in [("terminal",False),("assisted",True),("inherited",3),("actor_sha","b")]:
            a=self.group();a[0][k]=bad;self.assertFalse(qualifies(a,"G3"))
        a=self.group();a[0]["draw"]=a[1]["draw"];self.assertFalse(qualifies(a,"G3"))
        self.assertFalse(qualifies(a[:127],"G3"))
    def test_g4(self):
        a=self.group()
        for i,x in enumerate(a):x.update(inherited=0,full_from_start=i%2==0,events=12 if i%2==0 else 2)
        self.assertTrue(qualifies(a,"G4"))
        a[1]["events"]=a[3]["events"]=1
        self.assertFalse(qualifies(a,"G4"))
    def test_plateau(self):
        a=[dict(cohort="c",n=128,grip=0,reach=0,progress=i) for i in range(3)]
        self.assertTrue(plateau(a));a[2]["reach"]=4
        self.assertFalse(plateau(a));a[2]["reach"]=0;a[0]["cohort"]="d"
        self.assertFalse(plateau(a))
    def test_confirmation_cannot_be_rebound(self):
        with tempfile.TemporaryDirectory() as t,patch.object(sequence,"A",Path(t)):
            jobs=[dict(name="test",panel="G3",i=0,split="confirmation",actor_sha="one")]
            reserve_panel("once",jobs);reserve_panel("once",jobs)
            jobs[0]["actor_sha"]="two"
            with self.assertRaises(ValueError):reserve_panel("once",jobs)
    def test_rl_training_and_wm_validation(self):
        torch.set_num_threads(1);rng=np.random.default_rng(17)
        with tempfile.TemporaryDirectory() as t:
            folder0=Path(t);paths=[]
            for i in range(10):
                p=folder0/str(i)/"test.npy";p.parent.mkdir()
                a=rng.normal(0,.01,(9,135)).astype("f");a[:,134]=1;a[:,133]=0;a[-1,133]=1
                np.save(p,a);paths.append(p)
            ck=fit_delta(folder0/"td3",paths,"parent",False,steps=4,device="cpu")
            j=dict(actor_sha="parent",residual=str(ck),residual_sha=sha(ck))
            self.assertEqual(load_delta(j)(np.zeros(120,"f")).shape,(9,))
            np.testing.assert_array_equal(load_delta(dict(residual="zero"))(np.zeros(120)),np.zeros(9))
            fit_delta(folder0/"model",paths,"parent",True,steps=4,device="cpu")
            self.assertTrue((folder0/"model/world-validation.json").exists())
if __name__=="__main__":unittest.main()
