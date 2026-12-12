"""D005 1x replay of the independent third-panel recordings. No simulation or fitting."""
import movie5 as base
from movie5 import J,F,read,sha,np,Track,receipt,MODELS,FPS,W,H,Path,sys
def pair(name):
 job,candidate=name.split(':')
 assert job=='phase16_hi' and candidate=='refined'
 h=J/job
 r=receipt(job);m=r['meta'];scene=m['scene']
 assert m['source']==dict(index=16,load='hi') and r['mode']=='full'
 assert m['friction']==3.2 and m['damping']==.3
 assert r['spec_sha']==sha(h/'spec.json') and m==read(h/'native_plan.json')
 a,b=r['rows']
 assert a['id']=='K' and b['id']==candidate
 assert all(x['from_zero'] and x['origin']==0 and not x['truncated'] for x in (a,b))
 left=Track(h/'K','K baseline',scene,True)
 right=Track(h/candidate,'D005    Refined',scene,False)
 assert left.r==a and right.r==b
 assert np.array_equal(left.q[0],right.q[0]) and np.array_equal(left.v[0],right.v[0])
 model=F.parent/'mm09-20261210/B/native-models'/(scene['side']+'.mjb')
 assert sha(model)==MODELS[scene['side']]
 end=max(left.n,right.n);clocks=list(range(0,end,500//FPS))+[end]
 meta=dict(pair=name,source=m['source'],root=m['root'],task=m['task'],friction_Nm=m['friction'],
           model_sha=MODELS[scene['side']],left=left.meta,right=right.meta,
           controller=b['cfg'],fps=FPS,width=W,height=H,frames=len(clocks),speed=1,
           duration_s=end/500,encoded_duration_s=len(clocks)/FPS,script_sha=sha(Path(__file__)),
           render_sha=sha(Path(base.__file__)),sampling='25 fps from native traces. Failure stops that side, including its measured signals. No action interpolation or extrapolation.')
 return (left,right),model,clocks,meta
if __name__=='__main__':
 base.pair=pair
 base.main(sys.argv[1],Path(sys.argv[2]))
