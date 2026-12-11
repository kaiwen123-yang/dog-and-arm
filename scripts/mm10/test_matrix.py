import unittest
from scripts.mm10.matrix import grid,Job,next_jobs,summary,FITS,A,B
from scripts.mm10.run import dispatchable
from scripts.mm10.bridge import Gate,factors,published
from dataclasses import asdict

def fiction(pass_all):
    done={}
    while True:
        jobs=list(grid())+list(next_jobs(done))
        assert len(jobs)==len({j.key for j in jobs})
        if len(jobs)==len(done):return done
        for j in jobs:
            hit=pass_all and j.trial not in ('repeat1','repeat2')
            done[j.key]=dict(spec=asdict(j),new_grip=hit,events=4 if hit else j.stage,vision={'armed':True})
class ProbeTests(unittest.TestCase):
    def test_census(self):
        jobs=list(grid())
        self.assertEqual(len(jobs),776)
        self.assertEqual(sum(j.bound for j in jobs if j.lane=='fit'),131072)
        self.assertTrue(all(j.i%4<2 for j in jobs if j.lane=='pull'))
        self.assertEqual(len({j.key for j in jobs}),len(jobs))
    def test_on_failure(self):
        a=fiction(False)
        self.assertEqual(len(a),1992)
        self.assertIn(Job('vision','oracle_xy',31).key,a)
        self.assertIn(Job('arm','paired',63,A[1],'handoff',2).key,a)
        self.assertFalse(any('_dev_' in k for k in a))
    def test_on_success(self):
        a=fiction(True)
        self.assertEqual(len(a),3848)
        self.assertIn(Job('vision','guard',127).key,a)
        self.assertIn(Job('eval','dev',127,FITS[0],'hold',2).key,a)
        self.assertFalse(any('oracle_xy' in k for k in a))
    def test_no_incomplete(self):
        self.assertFalse(list(next_jobs({})))
        self.assertFalse(list(next_jobs({Job('vision','guard',0).key:dict(events=2)})))
    def test_counts(self):
        r=dict(spec=asdict(Job('grip','paired',0,B[0],'hold',3)),inherited=3,events=4,assisted=False,new_grip=True,
               full_from_start=False,nearest_tcp_m=.002,failure=None)
        s=next(iter(summary({'x':r}).values()))
        self.assertEqual((s['reach_new'],s['grips'],s['full']),(0,1,0))
    def test_resources(self):
        jobs=list(grid())
        self.assertEqual(len(dispatchable(jobs,[],22,3,96,320,90000)),22)
        self.assertFalse(dispatchable(jobs,[],22,3,96,100,90000))
        self.assertFalse(dispatchable(jobs,[],22,3,8,320,90000))
        self.assertTrue(all(j.lane!='fit' for j in dispatchable(jobs,[],22,3,96,320,0)))
        self.assertEqual(sum(j.lane=='fit' for j in dispatchable(jobs,[],22,3,96,320,90000)),3)
    def test_guard(self):
        g=Gate();p=[0.]*52
        for i in range(50):
            g.read(i%5==0,True);g.step(p,[0,0,0,1],15,0)
        self.assertEqual(g.stage,0)
        g.read(False,False)
        for i in range(51):
            g.read(i%5==0,True);g.step(p,[0,0,0,1],15,0)
        self.assertEqual(g.stage,1)
        h=Gate()
        for i in range(100):
            h.read(True,True);h.step(p,[.007,0,0,1],15,0)
        self.assertEqual(h.stage,0)
    def test_ramp(self):
        self.assertEqual(factors(.22,'both'),(.65,.8))
        self.assertEqual(factors(2,'both'),(1.,1.))
        self.assertEqual(factors(.3,'nominal'),(1.,1.))
    def test_inputs(self):
        r=published()
        for model in A+B:self.assertEqual(r[model]['actor_sha'],r[model]['files']['deploy.pt'])
        for n,pre,snap in [(64,'clean','s03.zst'),(64,'clean','s02.zst'),(128,'entry','s02.zst')]:
            for i in range(n):self.assertIn(snap,r[f'{pre}-{i:04}']['files'])
        for k in ('dart','dagger'):
            rows=[v for name,v in r.items() if name.startswith(k+'-') and v['inherited'] in (2,3) and v['valid'] and (k=='dagger' or v['pulses'])]
            self.assertEqual(len(rows),128 if k=='dagger' else 64)
            self.assertEqual(set(x['split'] for x in rows),{'train'})

class ResumeTests(unittest.TestCase):
    def test_duplicate_and_corruption(self):
        from unittest.mock import patch
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from scripts.mm10 import run
        j=Job('teacher','engineering',0)
        def fake(job,d,cost):
            cost['paid']=3
            (d/'motion.npz').write_bytes(b'fixture')
            return {'physical_commands':0}
        with TemporaryDirectory() as loc, patch.object(run,'NEW',Path(loc)),patch.object(run,'simulate',side_effect=fake) as simulate:
            first=run.invoke(j)
            self.assertEqual(run.invoke(j),first)
            self.assertEqual(simulate.call_count,1)
            (Path(loc)/'jobs'/j.key/'motion.npz').write_bytes(b'corrupt')
            with self.assertRaises(ValueError):run.invoke(j)
            self.assertEqual(simulate.call_count,1)

    def test_uncertain_not_replayed(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from unittest.mock import patch
        from scripts.mm10 import run
        j=Job('teacher','engineering',1)
        with TemporaryDirectory() as loc, patch.object(run,'NEW',Path(loc)),patch.object(run,'simulate') as simulate:
            d=Path(loc)/'jobs'/j.key
            d.mkdir(parents=True)
            (d/'started.json').write_text('{}')
            r=run.invoke(j)
            self.assertIn('isolated',r['error'])
            self.assertEqual(r['reserved'],j.bound)
            simulate.assert_not_called()

    def test_journal(self):
        from scripts.mm10.journal import update
        from tempfile import TemporaryDirectory
        from pathlib import Path
        j=Job('grip','paired',4,B[0],'hold',3)
        row=dict(at='2026-12-11T23:58:00+08:00',spec=asdict(j),cost={'paid':8},inherited=3,events=4,
                 new_grip=True,full_from_start=False,assisted=False,nearest_tcp_m=.002,failure='force')
        done={j.key:row}
        l=dict(at='2026-12-12T00:01:00+08:00',state='running',active=[],ready=1,complete=1,total=2,
               actual_paid={'native':8,'optimizer':0},results=summary(done))
        with TemporaryDirectory() as loc:
            root=Path(loc)/'reports'/'auto'
            update(loc,l,done,{})
            update(loc,l,done,{})
            self.assertIn('force 1',(root/'latest.md').read_text())
            self.assertEqual((root/'daily/2026-12-11.md').read_text().count('force 1'),1)
            self.assertNotIn('force 1',(root/'daily/2026-12-12.md').read_text())
