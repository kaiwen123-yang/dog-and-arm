"""Boundary tests for the actual D54 launcher, SDK-free ledger and nomination paths."""
import unittest,tempfile,json,hashlib
from pathlib import Path
from unittest.mock import patch
from scripts.mm09 import common, routes
from scripts.mm09.ledger import Ledger
class TestRuntime(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.q=Ledger(self.root/'test.db',dict(confirm=4000000,warp=5000,rl=8,io=0))
        self.addCleanup(self.q.close)
        self.q.db.executescript('create table aux(token text primary key,pool text,held integer,paid integer);create table openings(name text primary key,manifest text);')
    def test_atomic_two_pool(self):
        q=self.q;q.register('ppo','warp',3200,dict(aux=['rl',4]))
        token=q.claim('ppo','owner');q.register('other','warp',100,dict(aux=['rl',5]))
        with self.assertRaises(ValueError):q.claim('other','owner2')
        self.assertEqual(q.balance('warp'),(5000,0,3200))
        with self.assertRaises(ValueError):q.settle(token,3200,'done','a'*64,5)
        self.assertEqual(q.balance('rl'),(8,0,4))
        q.settle(token,3200,'done','a'*64,4);q.settle(token,3200,'done','a'*64,4)
        self.assertEqual(q.balance('warp'),(5000,3200,0));self.assertEqual(q.balance('rl'),(8,4,0))
    def test_empty_cmdline(self):
        empty=hashlib.sha256(b'').hexdigest()
        with patch.object(common,'sha',side_effect=[empty,empty,'c'*64]):
            identity=common.ident()
        self.assertEqual(identity['cmd'],'c'*64)
    def test_single_seal(self):
        with patch.object(routes,'R',self.root):
            common.write(self.root/'lock.json',dict(splits={'checkG3':'d'*64}))
            g=routes.Graph(self.q);actors=[dict(actor_sha=str(i)*64,seed=i) for i in (1,2,3)]
            self.assertIsNone(g.permit('G3',actors[:1],9702,'candidate'))
            a=g.permit('G3',actors[:2],9702,'candidate')
            self.assertTrue(a);self.assertEqual(a,g.permit('G3',actors[:2],9702,'candidate'))
            self.assertIsNone(g.permit('G3',actors[1:],9702,'alternate'))
            self.assertEqual(self.q.db.execute('select count(*) from openings').fetchone()[0],1)
    def test_confirmation_whole_panel(self):
        with patch.object(routes,'R',self.root):
            common.write(self.root/'lock.json',dict(splits={'checkG4':'d'*64}))
            g=routes.Graph(self.q)
            q=self.q;q.register('old','confirm',2000000,{})
            q.settle(q.claim('old','other'),2000000,'done','f'*64)
            self.assertIsNone(g.permit('G4',[dict(actor_sha=str(i)*64,seed=i) for i in (1,2)],9702,'candidate'))
            self.assertFalse((self.root/'seals/checkG4').exists())
    def test_gate_balance(self):
        cases=[dict(draw=str(i),actor_sha='e'*64,task=common.TASKS[i%4],inherited=2,
                    physical_commands=0,events=4,new_grip=i<103,full_from_start=False) for i in range(128)]
        self.assertTrue(routes.panel(cases)['G3'])
        self.assertFalse(routes.panel(cases)['G4'])
        for r in cases:r['new_grip']=int(r['draw'])%4!=3 or int(r['draw'])<84
        self.assertFalse(routes.panel(cases)['G3'])
        cases[-1]['draw']='0'
        with self.assertRaises(AssertionError):routes.panel(cases)
    def test_memory_guard(self):
        from scripts.mm09.coordinator import admission
        from scripts.mm08.runtime import G
        mem=dict(full10=.01,current=112*G,limit=120*G,stat=dict(anon=20*G,inactive_file=18*G,file=90*G,shmem=0,file_dirty=0,file_writeback=0))
        self.assertTrue(admission(mem,2*G));mem['full10']=4.;self.assertFalse(admission(mem,2*G))
if __name__=='__main__':unittest.main()
