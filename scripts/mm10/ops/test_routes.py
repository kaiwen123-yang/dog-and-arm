"""Synthetic control-flow coverage, strictly outside all experiment ledgers."""
from scripts.mm10 import graph10 as g
from scripts.mm10.revisions.live import Graph
from unittest.mock import patch
from collections import Counter
from pathlib import Path
import unittest,tempfile
class Fake(Graph):
    def __init__(self,mode):
        self.mode=mode;self.notes={};self.state={};self.jobs={};self.rows={};self.pin={'old':{}};self.run='synthetic'
        self.q=self
    def balance(self,p):return 8000000,2000000,0
    def add(self,k,lane,kind,bound=0,priority=20,parents=(),**opts):
        if k in self.jobs:return k
        if parents and not self.all(parents):return k
        self.jobs[k]=dict(lane=lane,kind=kind,bound=bound,parents=parents,**opts)
        ok=self.mode=='pass'
        self.state[k]='done'
        if self.mode=='isolated' and k=='rl-0-native-1901-262144':self.state[k]='failed'
        if self.mode=='one' and '1903' in k:ok=True
        if self.mode=='drop' and 'panel-' in k:ok=True
        credit=1 if ok else 0
        self.rows[k]=dict(i=opts.get('i',0),outcome='pass' if ok else 'fail',full_from_start=bool(ok and not opts.get('stage')),new_reach=credit,
            new_grip=credit,grip_ms=credit,angle_deg=credit,nearest_tcp_m=.1,dwell5_ms=1,station_min=.01,
            head=opts.get('head'),seed=opts.get('seed'),early=False,revoked=0,frames=4,mean=[4.,7.],method=opts.get('method'),
            trajectories=512,task=str(opts.get('i',0)%4),valid=24,actor_sha='a'*64,id=k,passed=14,
            peak=1.,contact=1,events=3 if ok else 2,vision={'armed':True},snapshots=11,
            at_angle={'0.2':2. if opts.get('mode')==1 else 4.})
        if kind=='rl_eval' and not opts.get('model'):self.rows[k]['outcome']='fail'
        if kind=='b2' and self.mode=='drop' and opts.get('estimated'):self.rows[k]['new_grip']=False
        return k
    def note(self,k,**values):
        if k not in self.notes:self.notes[k]=values
        return self.notes[k]
    def count(self,kind):return sum(r['kind']==kind for r in self.jobs.values())
    def probe(self):
        self.add('accept-real-transition','L6','rl_eval')
        self.add('bank-g0','L3','dataset')
        self.note('codec-v2',passed={'K':32,'Bcmd':32})
        self.note('visual-select',model=self.add('vis','L5','visual_fit',seed=1901,method='temporal'))
        return self
class Test(unittest.TestCase):
    def run_graph(self,mode):
        f=Fake(mode).probe()
        with patch.object(g,'row',side_effect=f.rows.__getitem__):
            for _ in range(4):f.l3();f.l6()
        return f
    def test_pass(self):
        f=self.run_graph('pass')
        self.assertEqual(f.count('b2'),256)
        self.assertEqual(f.count('rl_train'),30)
        self.assertEqual(sum(t['bound'] for t in f.jobs.values() if t['kind']=='rl_train'),9437184)
        self.assertEqual(f.count('rl_eval')-1,576+2112+768+96)
        self.assertEqual(sum(t['bound'] for t in f.jobs.values() if t['kind']=='rl_eval'),3556416)
        self.assertEqual(sum(t['bound'] for t in f.jobs.values() if t.get('first')),12388608)
        self.assertEqual(sum(t['bound'] for t in f.jobs.values() if t.get('b2')),822912)
        self.assertEqual(len([k for k in f.jobs if k.startswith('split-')]),2)
    def test_plateau(self):
        f=self.run_graph('fail')
        self.assertEqual(f.count('dagger'),2592)
        self.assertEqual(f.count('rl_train'),12)
        self.assertEqual(f.count('rl_eval')-1,576)
        self.assertEqual(len([k for k in f.notes if k.startswith('family-stop')]),3)
        self.assertFalse(any(k.startswith('b2-') for k in f.jobs))
    def test_one_survivor(self):
        f=self.run_graph('one')
        for h in g.HEADS:
            self.assertIn(f'gru-{h}-1903-g0-u131072',f.jobs)
            self.assertNotIn(f'gru-{h}-1902-g0-u65536',f.jobs)
    def test_infra(self):
        f=self.run_graph('isolated')
        self.assertEqual(f.count('rl_train'),12)
        self.assertFalse(any(k.startswith('test-rl-0-native-1901') for k in f.jobs))
        self.assertTrue(any(k.startswith('test-rl-1-native-1901') for k in f.jobs))
    def test_other_lanes(self):
        for mode in ['pass','fail']:
            f=Fake(mode)
            with patch.object(g,'row',side_effect=f.rows.__getitem__),patch('scripts.mm10.revisions.live.row',side_effect=f.rows.__getitem__),patch.object(g,'seal'),patch.object(g,'read',return_value={'models':{'panels/A/1702/u524288/final':'a'*64}}):
                f.legacy();f.l1();f.l2();f.l2();f.l45()
            self.assertEqual(f.count('history'),256)
            self.assertEqual(f.count('suffix'),2112)
            self.assertEqual(f.count('snapshots'),64)
            self.assertEqual(f.count('codec'),160)
            self.assertEqual(f.count('visual_fit'),12 if mode=='pass' else 13)
            self.assertEqual(sum(k.startswith('confirm-') for k in f.jobs),1024 if mode=='pass' else 0)
            self.assertEqual(sum(k.startswith('truth-') for k in f.jobs),0 if mode=='pass' else 512)
            self.assertEqual(sum(k.startswith('view-') for k in f.jobs),512)
            self.assertEqual(sum(k.startswith('b1-') and t['kind']=='b1' and 'confirm' not in k for k,t in f.jobs.items()),512)
if __name__=='__main__':unittest.main()
