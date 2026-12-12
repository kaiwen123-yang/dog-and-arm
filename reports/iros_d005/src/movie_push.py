"""Push task record replay. Load only the two verified full trajectories."""
import movie5 as base
from movie5 import J,F,read,sha,np,Track,receipt,MODELS,FPS,W,H,Path,sys,Image
def pair(name):
 assert name=='pushreplay19:P0'
 leftdir=J/'phase19_hi';rightdir=J/'pushreplay19'
 x,y=receipt(leftdir.name),receipt(rightdir.name)
 assert x['meta']==y['meta'] and x['mode']==y['mode']=='full'
 m=x['meta'];scene=m['scene']
 assert m['source']==dict(index=19,load='hi') and m['task']=='push25' and m['friction']==3.2
 left=Track(leftdir/'K','K baseline',scene,True)
 right=Track(rightdir/'P0','D005    P0 probe',scene,False)
 assert left.r==x['rows'][0] and right.r==y['rows'][0]
 assert np.array_equal(left.q[0],right.q[0]) and np.array_equal(left.v[0],right.v[0])
 model=F.parent/'mm09-20261210/B/native-models/push.mjb'
 assert sha(model)==MODELS['push']
 end=max(left.n,right.n);clocks=list(range(0,end,500//FPS))+[end]
 meta=dict(pair=name,source=m['source'],root=m['root'],task=m['task'],friction_Nm=m['friction'],
           model_sha=MODELS[scene['side']],left=left.meta,right=right.meta,
           controller=right.r['cfg'],fps=FPS,width=W,height=H,frames=len(clocks),speed=1,
           duration_s=end/500,encoded_duration_s=len(clocks)/FPS,script_sha=sha(Path(__file__)),
           render_sha=sha(Path(base.__file__)),sampling='25 fps true motion from replay of development probe. Not in locked primary comparisons.')
 return (left,right),model,clocks,meta
class PushCameras(base.Cameras):
 def view(self,renderer,center,angle,height,distance):
  if renderer is self.wide:return super().view(renderer,[1.65,.04,.67],148.,-22.,2.54)
  return super().view(renderer,center,133.,-22.,.49)
if __name__=='__main__':
 base.Cameras=PushCameras
 base.pair=pair
 base.main(sys.argv[1],Path(sys.argv[2]))
