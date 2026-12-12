"""Local protocol and summarization tests. Test fixtures never enter the execution ledger."""
import unittest
from collections import Counter
from mech_plan import TASKS, LOAD, SITES, SRC, PIN, sha, design, csv_rows, candidates
from mech_report import compare

def fixture(load,site,full,peak):
    return dict(job=load+'-'+site,arm='RZ',root='fixture',load=load,full=full,
                opening=dict(peak_N=peak),slots=[dict(site=site)],events=12 if full else 4)

class Mechanics(unittest.TestCase):
    def test_balance_and_inputs(self):
        self.assertTrue(all(sha(SRC/f)==s for f,s in PIN.items()))
        plan=design()
        jobs=plan['jobs']
        self.assertEqual(len(jobs),960)
        self.assertEqual(len({j['job'] for j in jobs}),960)
        self.assertEqual(len({s['cell'] for j in jobs for s in j['slots']}),960)
        self.assertEqual(Counter(j['batch'] for j in jobs),Counter({b:120 for b in range(8)}))
        self.assertEqual(len({j['root'] for j in jobs}),32)
        self.assertFalse(plan['rejected'])
        for root in {j['root'] for j in jobs}:
            group=[j for j in jobs if j['root']==root]
            self.assertEqual(len({j['i'] for j in group}),1)
            self.assertEqual(len({tuple(j['alignment_bias']) for j in group}),1)
            self.assertEqual(len({(j['arm'],j['load'],tuple(j['pose'])) for j in group}),30)

    def test_geometry(self):
        grid=csv_rows('stance_grid.csv')
        expected=([5,10,1],[5,10,0],[10,5,-1],[-5,-5,1])
        for t,p in zip(TASKS,expected):
            self.assertEqual(candidates(grid,t)['robust_arc']['pose'],p)
            with self.assertRaises(ValueError):
                candidates([dict(r,complete='0') for r in grid],t)
            with self.assertRaises(ValueError):
                candidates(grid+grid,t)

    def test_conditional_opportunity(self):
        rows=[fixture('low','original',True,1.4),fixture('low','robust_arc',False,4.5),
              fixture('high','original',False,5.1),fixture('high','robust_arc',True,1.5)]
        r=compare(rows)
        self.assertEqual(len(r['strict_reversals']),1)
        self.assertFalse(r['oracle_complete_sets_only'])
        self.assertFalse(r['peak_order_switches_E12_only'])
        self.assertEqual(r['paired_vs_original']['RZ/low/robust_arc']['lost'],1)
        self.assertEqual(r['paired_vs_original']['RZ/high/robust_arc']['rescued'],1)
        for site in set(SITES)-{'original','robust_arc'}:
            rows.append(fixture('high',site,False,1.2))
        self.assertEqual(compare(rows)['oracle_complete_sets_only']['RZ/high']['oracle_extra'],1)
        for r in rows:
            r.update(full=True,events=12)
        self.assertEqual(len(compare(rows)['peak_order_switches_E12_only']),1)
        self.assertFalse(compare(rows)['strict_reversals'])
        with self.assertRaises(ValueError):
            compare(rows+[rows[0]])

if __name__=='__main__':
    unittest.main()
