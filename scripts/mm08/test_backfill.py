"""Exercise the actual dispatcher admission loop with a saturated capture queue."""
import tempfile,unittest
from unittest.mock import patch
from scripts.mm08 import dispatch as mod
from scripts.mm08.io8 import read,write,Path

class StopLoop(Exception):pass
class Scheduling(unittest.TestCase):
    def simulate(self,pressure=False,free=92000):
        with tempfile.TemporaryDirectory() as t:
            r=Path(t);(r/"logs").mkdir()
            jobs=[dict(name=f"qual-{i:03}",role="L2") for i in range(120)]+[dict(name=f"view-{i:04}",role="L4_L5_shared") for i in range(100)]
            write(r/"plans/initial.json",jobs)
            write(r/"ledger/budget.json",dict(active={},roles={}))
            spawned=[];ticks=[]
            def launch(*a,**kw):
                from types import SimpleNamespace
                spawned.append(a[0]);return SimpleNamespace(pid=10000+len(spawned),poll=lambda:None)
            def tick(*args):
                ticks.append(1)
                if len(ticks)==8:raise StopLoop
            m=mod.memory();m.update(current=22*mod.G,full10=4 if pressure else 0.)
            with patch.object(mod,"R",r),patch.object(mod,"recover"),patch.object(mod,"memory",return_value=m),patch.object(mod,"gpu",return_value={"free_MiB":free,"utilization":8}),patch.object(mod,"live",return_value=True),patch.object(mod,"proc",return_value={}),patch.object(mod,"start",return_value=1),patch.object(mod.os,"sched_getaffinity",return_value=set(range(25))),patch.object(mod.subprocess,"Popen",side_effect=launch),patch.object(mod.time,"sleep",side_effect=tick):
                with self.assertRaises(StopLoop):mod.main()
            return read(r/"queue/live.json"),spawned
    def test_use_idle_capacity(self):
        q,jobs=self.simulate()
        self.assertGreaterEqual(len(jobs),20)
        self.assertLessEqual(len(jobs),23)
        self.assertEqual(len({x[2] for x in jobs}),len(jobs))
        self.assertGreaterEqual(sum('qual-' in x[-1] for x in jobs),6)
        self.assertGreaterEqual(sum('view-' in x[-1] for x in jobs),10)
    def test_wait_does_not_consume_slot(self):
        q,jobs=self.simulate(pressure=True)
        self.assertEqual(jobs,[])
        self.assertTrue(q["waiting"])
    def test_no_render_under_gpu_pressure(self):
        q,jobs=self.simulate(free=1400)
        self.assertFalse(any("view-" in x[-1] for x in jobs))
        self.assertTrue(any("qual-" in x[-1] for x in jobs))
    def test_no_progress_is_not_running(self):
        q,jobs=self.simulate()
        self.assertFalse(any(v["state"]=="running" for v in q["running"].values()))
if __name__=="__main__":unittest.main()
