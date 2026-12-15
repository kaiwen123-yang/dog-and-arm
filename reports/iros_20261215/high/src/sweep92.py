"""Separate engineering panel for tracking a planned heading, retaining the 2 deg tracking bound.
The raw yaw relative to original parking is also reported, not counted as the old stationary task.
"""
from fresh92 import *
import inspect
YAW=FRESH+['src/sweep92.py']
class Yaw(Release):
    target_yaw=0.
    def goal(self,phase,xy,yaw,theta,goal):
        moved=super().goal(phase,xy,yaw,theta,goal)
        self.target_yaw=self.turn if self.rolling else 0.
        return moved
    def wheels(self,drive,d,state,target,yaw):
        return super().wheels(drive,d,state,target,yaw-self.target_yaw)
def boot_yaw():
    p6=engine.pilot.configure(ROOT/'shadow')
    raw=inspect.getsource(p6.run)
    mark="heading = yaw if at_parking else ref_yaw"
    # Inject the path heading AFTER follow.install's call to integrator.goal.
    add="            drift = float(np.linalg.norm(state['xy'] - destination))"
    assert raw.count(mark)==1 and raw.count(add)==1
    prior=inspect.getsource
    def instrument(obj):
        text=prior(obj)
        if obj is p6.run:
            assert text==raw
            text=text.replace(add,'            heading += integrator.target_yaw\n'+add)
        return text
    with patch.object(inspect,'getsource',instrument):
        boot(Yaw)
if __name__=='__main__':
    with restrict():
        boot_yaw()
        variants={'arc0':0.,'arcNeg':-4.,'arcPos':4.}
        jobs=[chosen(k,i,style='smooth',release=LIGHT,path=dict(length=-.1,first=.22,yaw=ang,steer=True))
              for k,ang in variants.items() for i in (92,93)]
        rows=test('arc',jobs,YAW[len(SOURCES):])
        for r in rows:
            if r['group']=='arc0':
                base=load('receipts/'+r['id'].replace('arc0-','longer-')+'.json')
                assert base['digest']==r['digest'] and r['low_at'] is None
        save('delivery/arc.verified.json',dict(at=now(),same_zero_yaw=True))
