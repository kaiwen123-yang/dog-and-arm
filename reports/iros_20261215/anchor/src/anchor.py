"""One deterministic paired test of the longitudinal reference origin only.
No training. Judge and grip rules use the SAME moving path as follow.py.
"""
from follow import *

class AtGrasp(Tracking):
    def wheels(self,drive,d,state,target,yaw):
        axis=np.array([math.cos(yaw),math.sin(yaw)])
        if not hasattr(self,'correction'):
            self.correction=float((state['xy']-target)@axis)+self.refpoint
            self.shift_from_settle=(state['xy']-target).tolist()
        return super().wheels(drive,d,state,target+self.correction*axis,yaw)
    def finalize(self,row,save_trace):
        r=super().finalize(row,save_trace)
        r.update(origin_offset_m=self.correction)
        return r

def one_factor():
    assert ROOT==Path('/root/autodl-tmp/iros-anchor-20261215')
    old=ROOT.parent/'iros-follow-20261215'
    assert (old/'HOLD').exists() and (ROOT.parent/'iros-fit-20261215/HOLD').exists()
    with restrict():
        for f,h in load(old/'delivery/move.plan.json')['sources'].items():assert sha(Path(f).read_bytes())==h
        for l in Path('sources.sha256').read_text().splitlines():
            h,k=l.split(None,1)
            assert sha((Path('shadow')/k).read_bytes())==h
        install()
        engine.Driver=AtGrasp
        cases=[dict(j,group='anchor') for j in design()['move']]
        results=runset('anchor',cases,['src/follow.py','src/anchor.py','src/anchor.sh','shadow/scripts/p6_single_door.py'])
        for r in results:
            b=load(old/'receipts'/(r['id'].replace('anchor-','move-')+'.json'))
            assert (r['initial'],r['prefix'],r['opening'])==(b['initial'],b['prefix'],b['opening'])
        save('delivery/anchor.check.json',dict(verified=True,count=len(results),completed=now()))
if __name__=='__main__':one_factor()
