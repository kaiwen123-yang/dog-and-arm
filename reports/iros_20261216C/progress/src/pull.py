"""First focus on signed regrasp. Identical allocation across this stratum."""
from lanes import *
from recover import Recovery,params,PARAM
def design():
    def case(i,p,n):
        c=getold('pull60',i,p)['case']
        return dict(c,hand='depth',recovery=params(n),group='grip'+n)
    def runs(pairs):return [case(i,p,n)for i,p in pairs for n in PARAM]
    return dict(gripA=runs([(906,'sustain'),(908,'sustain'),(908,'release')]),
                gripB=runs([(i,'sustain')for i in [903,901,904,902,905,907]]),
                gripC=runs([(i,p)for i in [906,908]for p in ['quiet','reverse']]+[(906,'release')]))
if __name__=='__main__':lane('grip',Recovery,design(),['recover','pull'],5)
