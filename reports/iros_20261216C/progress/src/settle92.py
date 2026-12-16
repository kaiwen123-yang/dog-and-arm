"""Guard against intermittent unloading. Nominal 2ms and width/force criteria unchanged."""
from normal92 import *
SETTLE=NORMAL+['src/settle92.py']
def panel(name,opts,ids,ctrl=test):
    return ctrl(name,[task(k,i,o,o.get('motion')) for k,o in opts.items() for i in ids],SETTLE[len(SOURCES):])
def fair(r):
    return r['pass_strict'] and r['open_steps']==r['both_steps'] and min(r['finger_min'])>.01
if __name__=='__main__':
    with restrict():
        boot(Project)
        trials={'gripA':dict(B,press=1.6,relax=2.),
                'gripB':dict(C,press=2.,half=.42),
                'gripC':dict(C,press=2.4,relax=2.,half=.50),
                'gripD':dict(B,press=1.4,renew=2.55,extra=.8,relax=2.5),
                'gripE':dict(C,press=1.5,extra=1.4,half=.45,relax=3.),
                'gripF':dict(C,press=1.8,extra=1.2,half=.45,pinch=3.8,relax=3.)}
        first=panel('contact',trials,[93])
        good={r['group']+'x':r['case']['opts'] for r in first if fair(r)}
        save('delivery/contact.next.json',dict(good=good,at=now()))
        if good:panel('cross',good,[92])

