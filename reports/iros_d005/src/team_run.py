"""A single controller routed solely by the commanded door side and target angle."""
import sys
from pathlib import Path
from steer_run import Adaptive
from flex import Flex
from native5_source import read
import native5_run
def build(w,s,params,arm,scale,cfg):
 if not cfg:return Flex(w,s,params,arm,scale,{})
 assert set(cfg)=={'pull15','pull25','push'}
 if s['side']=='push':
  assert cfg['push']=='K'
  return Flex(w,s,params,arm,scale,{})
 if s['goal']==15:return Adaptive(w,s,params,arm,scale,cfg['pull15'])
 assert s['goal']==25
 return Flex(w,s,params,arm,scale,cfg['pull25'])
if __name__=='__main__':
 n,d=sys.argv[1],Path(sys.argv[2])
 assert read(d/'spec.json')['mode']=='full'
 native5_run.ctrl5.build=build
 native5_run.main(n,d)
