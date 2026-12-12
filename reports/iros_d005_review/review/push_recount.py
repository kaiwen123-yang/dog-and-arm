"""Supplementary push25 comparisons only. Do not pool with third development panel."""
from causal_joint import *
def pair(left,base,right,policy):
 k,b=merge(left,base);r,x=merge(right,policy)
 assert k['from_zero']and r['from_zero']and k['root']==r['root']and k['task']==r['task']=='push25'
 for key in ('friction','damping','params','scene','phase','root','arm','scale'):
  assert get(F/'jobs'/left/'native_plan.json')[key]==get(F/'jobs'/right/'native_plan.json')[key]
 assert np.array_equal(x['image_sha'],b['image_sha'])
 z=check_summary(r,x)
 return dict(candidate=policy,source=right,load=k['load'],K=check_summary(k,b),new=z,delta=compare(x,b),force=force(x,r),
             estimate=r['detail']['band_measurement'],trigger=r['detail']['band_trigger'],profile=r['cfg'])
def main():
 old=[pair(f'phase{i}_hi','K',f'pushreplay{i}','P0')for i in (19,23)]
 fresh=[];wait=[]
 for i in (27,31,35,39):
  for m in ('lo','mid','hi'):
   k=f'push{i}_{m}';a=pair(k,'K',k,'P0')
   assert a['profile']==old[0]['profile']
   c,y=merge('fixed_'+k,'clock45')
   assert c['root']==a['new']['root'] and c['detail']['band_measurement']==4.5
   a['fixed_clock']=check_summary(c,y)
   fresh.append(a)
   if m=='hi' or i==31:
    b=pair('wait'+k,'waitK','wait'+k,'waitP0')
    assert b['new']['root']==a['new']['root']
    wait.append(b)
 assert len(set(v['new']['root']for v in fresh))==4
 prior={get(F/'jobs'/f'{k}{i:02}_lo'/'native_plan.json')['root']for j,k in enumerate(('new','stage','phase'))for i in range(j*8,j*8+8)}
 assert prior.isdisjoint(v['new']['root']for v in fresh)
 print(json.dumps(dict(retrospective=old,additional=fresh,wait=wait),allow_nan=False))
if __name__=='__main__':main()
