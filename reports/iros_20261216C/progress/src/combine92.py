"""Combine both signs of depth error. Never select by scene identifier."""
from steer92 import *
COMBINED=STEER+['src/combine92.py']
LIGHT=dict(pinch=2.,slow=1.5)
def entry(i,style='drift',group=None,task0=None):
    j=chosen(group or 'unified',i,style=style,release=LIGHT)
    if task0:j['task']=task0
    return j
def compare(group,jobs,extra=()):
    rows=test(group,jobs,COMBINED[len(SOURCES):]+list(extra))
    return rows
if __name__=='__main__':
    with restrict():
        boot(Release)
        jobs=[entry(i)for i in (93,92,111,112,90,91)]+[entry(40),entry(40,task0='push25')]
        rows=compare('unified',jobs)
        for r in rows:
            if r['env'] in (90,92,93,112):
                earlier=load('receipts/'+r['id'].replace('unified-','drift-')+'.json')
                if r['low_at'] is None:assert earlier['digest']==r['digest']
        print(now(),'same-rule development completed')

