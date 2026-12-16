"""Ablations differ only by allowed motion axes or use of net progress."""
from lanes import *
from progress import Progress
GROUPS=[('geom','full',False),('roll','roll',True),('yaw','yaw',True),('lift','height',True),('all','full',True)]
def design():
    def group(c):
        return [dict(c,group='body'+name,body='whole',wheels=True,posture=True,hand='proposed',
            authority=auth,progress=prog)for name,auth,prog in GROUPS]
    def seen(i,p):return group(getold('pull60',i,p)['case'])
    panels={'bodyA':sum([seen(906,'sustain'),seen(908,'release'),seen(908,'sustain')],[]),
        'bodyB':sum([seen(i,'sustain')for i in (901,902,903,904,905,907)],[])}
    panels['bodyC']=sum([seen(i,p)for i in range(901,909) for p in ['quiet','release','reverse'] if (i,p)!=(908,'release')],[])
    for j in range(8):
        c=randomize(getold('pull60',906,'quiet')['case'],1201+j,
            [1.87,4.77,3.36,6.12,2.07,4.08,5.12,3.72][j],[1.14,1.56,1.83,1.95,1.26,2.15,2.31,1.70][j])
        jobs=sum([group(dict(c,profile=p))for p in PROFILES],[])
        Random(2198626+j).shuffle(jobs);panels['body%02d'%j]=jobs
    return panels
def check(r):
    commoncheck(r)
    z=r['progress_control']
    assert len(z['trace'])==r['allocation']['ticks']
    n={'roll':1,'yaw':2,'height':3,'full':4}[z['authority']]
    assert not any(r['allocation']['max_request'][n:])
    assert z['authority']==r['case']['authority']
if __name__=='__main__':lane('body',Progress,design(),['progress','body'],6,check)
