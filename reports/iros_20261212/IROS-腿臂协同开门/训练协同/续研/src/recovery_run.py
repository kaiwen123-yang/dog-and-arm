from runner import *
import argparse
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('--name',default='rec220')
 p.add_argument('--fault',type=int,default=220)
 p.add_argument('--width',type=int,default=4)
 p.add_argument('--module',default='recovery_rz')
 p.add_argument('--extra',nargs='*',default=[])
 args=p.parse_args();name=args.name
 if name=='rec220':scenes=make_scenes(name)
 else:
  scenes=read(V/'rec220/scenes.json')
  dest=V/name;dest.mkdir(exist_ok=True);seal(dest/'scenes.json',scenes)
 jobs={k+'_'+mode:dict(controller=mode,mode=mode,module=args.module,scene=k,load='lo',fault=args.fault or None) for k in scenes for mode in ('hold','recover')}
 files=['recovery_run.py','recovery_logic.py','recovery_rz.py',*args.extra]
 plan=plan_for(name,scenes,jobs,files,'Fixed original, same D001 GEO+RZ with matched camera. One post-filter body-x +22mm pulse on the prescribed reach tick, relative to first permit, never after grasp. 0 means natural. Unknown load holds. Clearance = verified fixed-base return to a previously measured viewing pose, never permission to drive. 100 ticks original recovery limit. No new station.')
 plan['dependencies']={f:rt.sha(T/'src'/f) for f in ['sup_core.py','handoff_supervisor.py']}
 issue(name,plan,[list(jobs)],args.width)
