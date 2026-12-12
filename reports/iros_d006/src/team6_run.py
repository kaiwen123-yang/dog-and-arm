"""Frozen routing by task command only. Full starts for regression and transfer."""
import sys
from pathlib import Path
from types import SimpleNamespace
import n6_run
from align6 import Align

def build(w,s,params,arm,scale,cfg):
 if 'routes' in cfg:
  route=cfg['routes']; assert list(sorted(route))==['pull15','pull25','push'] and route['push']=='K'
  cfg={} if s['side']=='push' else route['pull'+str(s['goal'])]
 return Align(w,s,params,arm,scale,cfg)
if __name__=='__main__':
 d=Path(sys.argv[2]);assert n6_run.read(d/'spec.json')['mode']=='full'
 n6_run.act6=SimpleNamespace(build=build)
 n6_run.execute(sys.argv[1],d)
