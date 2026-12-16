"""Restore continuity from grasp to open. Independent output IDs, unchanged P6 judgement."""
from seating import *
class ContinuousSeat(Seated):
    def goal(self,phase,xy,yaw,theta,goal):
        r=super().goal(phase,xy,yaw,theta,goal)
        if phase in ('pregrasp','approach_arm','grasp'):self.pre=self.z0
        return r
def validate(r):
    check(r)
    a=read('receipts/'+r['id'].replace('entry','seat')+'.json')
    assert r['prefix']==a['prefix'] and r['opening']==a['opening']
    assert all(r['case'][f]==a['case'][f]for f in ['env','style','hand','reserve_mm'])
def make():
    return {name.replace('seat','entry'):[dict(c,group=c['group'].replace('seat','entry'))for c in jobs]for name,jobs in design().items()}
if __name__=='__main__':
    while not P('delivery/seatA.verified.json').exists():time.sleep(5)
    lane('entry',ContinuousSeat,make(),['seating','entry'],4,validate)
