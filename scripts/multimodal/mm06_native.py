"""MM06 native workers. The original judge still decides every event and failure."""
import os
import sys
import subprocess
import time
from pathlib import Path
import numpy as np
from scripts.multimodal.mm03_c_native import send,receive
from scripts.multimodal.mm06_reward import ROOT,potential,risk_row
from scripts.multimodal.mm05_common import REPO,read,write

class Pool:
    def __init__(self,count):
        if not 1<=count<=18:raise ValueError(count)
        cmd=[str(Path("/root/autodl-tmp/dog-and-arm-mm04/.venv/bin/python")),"-u","-m","scripts.multimodal.mm06_native"]
        self.procs=[subprocess.Popen(cmd,cwd=REPO,stdin=subprocess.PIPE,stdout=subprocess.PIPE) for _ in range(count)]
        self.timing={"rpc_s":0.,"send_s":0.,"receive_s":0.}
    def submit(self,msg):
        start=time.perf_counter()
        for k,m in msg.items():send(self.procs[k].stdin,m)
        self.timing["send_s"]+=time.perf_counter()-start
    def receive(self,keys):
        start=time.perf_counter();out={k:receive(self.procs[k].stdout) for k in keys}
        self.timing["receive_s"]+=time.perf_counter()-start;return out
    def rpc(self,msg):
        start=time.perf_counter();self.submit(msg);out=self.receive(msg)
        self.timing["rpc_s"]+=time.perf_counter()-start;return out
    def close(self):
        for p in self.procs:
            if p.poll() is None:
                try:send(p.stdin,None)
                except BrokenPipeError:pass
        for p in self.procs:
            p.stdin.close();p.stdout.close();p.wait()
    def __enter__(self):return self
    def __exit__(self,*exc):self.close()

def world_type():
    from scripts.multimodal import mm05_native as legacy
    legacy.ROOT=ROOT
    class World(legacy.World):
        def __init__(self,job):
            super().__init__(job)
            self.writer.meta["run"]="MM06"
            self.legal_angle=0.;self.samples=[];self.render_s=0.;self.native_s=0.
            original=self.j.observe
            def observe(d,q,v,contact=None,**unused):
                phase=self.j.i
                c=original(d,q,v,contact=contact,return_wheel_slip=True)
                j=self.j;s=j.last
                slip=float(np.hypot(np.nan_to_num(c.slip_long),np.nan_to_num(c.slip_lat)).max())
                net=float(np.linalg.norm(c.door_force));tcp=float(s["tcp_handle_m"])
                self.samples.append([net,tcp,*map(float,c.supported),slip,phase])
                low,high=self.cfg["grasp_width_range_m"]
                if (phase in (3,4,5) and not j.failure and c.both and low<=s["jaw_m"]<=high
                    and s["station_error_m"]<=self.cfg["position_tol_m"]
                    and s["heading_error_deg"]<=self.cfg["heading_tol_deg"] and tcp<=self.cfg["grasp_error_m"]
                    and net<=self.cfg["grip_net_force_limit_n"] and c.supported.all()
                    and slip<=self.cfg["park_slip_limit_m_s"]):
                    self.legal_angle=max(self.legal_angle,float(s["hinge_deg"]))
                return c
            self.j.observe=observe

        def enrich(self,o):
            j=self.j;d=self.d;w,x,y,z=d.qpos[3:7]
            yaw=np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
            heading=abs(np.rad2deg(np.arctan2(np.sin(yaw-j.yaw),np.cos(yaw-j.yaw))))
            rz=np.array([2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)])
            yaw_speed=abs(np.rad2deg(rz@d.qvel[3:6]));obj=o["object"];tcp=np.linalg.norm(obj[2:5])
            o["phi"]=potential(j.i,o["xy"],j.station,j.parking,heading,np.linalg.norm(d.qvel[:2]),yaw_speed,tcp,np.rad2deg(obj[0]),j.goal)
            # Privileged values live only in the asymmetric training critic.
            o["priv"]=np.r_[d.qpos,d.qvel,j.station,j.parking,obj,np.sin(j.yaw),np.cos(j.yaw),j.goal/25.,
                j.i/12.,j.steps*.002,(j.steps-j.phase_start)*.002,j.ready*.002,j.unloaded*.002,j.lost*.002,j.sliding*.002,
                np.asarray(j.saturated)*.002,self.wheel,self.force,j.last.get("net_door_n",0.),self.legal_angle/25.].astype("f")
            o["net_door_n"]=float(j.last.get("net_door_n",0.))
            o["tcp_error_m"]=float(tcp);o["peak_legal_deg"]=self.legal_angle
            o["tick"]=self.ticks
            return o

        def observe(self):
            start=time.perf_counter();o=super().observe();self.render_s+=time.perf_counter()-start
            return self.enrich(o)

        def step(self,action):
            start=time.perf_counter();self.samples=[];r=self.render_s;o=super().step(action)
            data=np.asarray(self.samples,np.float32)
            if len(data)!=len(o["applied_ctrl"]):raise ValueError("Missing native substep risk")
            series=data.astype(np.float64);phase=series[:,7]
            net=series[:,0]/6.
            net=np.where((phase>=2)&(phase<=6),(net-.80)/.20,net)
            tcp=np.where((phase==4)|(phase==5),(series[:,1]/.005-.85)/.15,0.)
            rates=np.stack((net,tcp,1-series[:,2:6].mean(1),series[:,6]/self.cfg["park_slip_limit_m_s"]),axis=1)
            o["risk_s"]=.002*np.clip(rates,0.,1.).sum(0)
            o["risk_substeps"]=data
            o["render_observe_s"]=self.render_s-r
            o["native_step_s"]=time.perf_counter()-start-o["render_observe_s"];self.native_s+=o["native_step_s"]
            return o

        def snapshot(self):
            p=super().snapshot();p.update(mm06_abi="native-v1",legal_angle=self.legal_angle)
            return p

        def restore(self,s,as_start=False):
            if not as_start and s.get("mm06_abi")!="native-v1":raise ValueError("Foreign native resume ABI")
            if s.get("teacher") is None:self.teacher=None
            self.legal_angle=float(s.get("legal_angle",0.));o=super().restore(s,as_start)
            o=self.enrich(o);self.obs=o;return o

        def finish(self,path,retain,truncated):
            path=Path(path)
            if self.job["role"]=="train" and self.job.get("origin","frame0")!="frame0" and self.prior_snapshot:
                # Suffixes repeatedly share a long immutable teacher/student prefix. Save the
                # final native delta against the previous capture, including terminal raw data.
                def save_suffix(_unused,success,failure,*,extra):
                    final=self.snapshot();final["writer_parent"]=self.prior_snapshot
                    final["arrays"]={k:v[self.prior_lengths.get(k,0):] for k,v in final["arrays"].items()}
                    dest=path/"terminal.pkl.zst";legacy.write_snapshot(dest,final)
                    write(path/"suffix.json",dict(snapshot=str(dest),parent=final["writer_parent"],
                        decoder="scripts.multimodal.mm05_native.read_snapshot",prefix_ticks=self.job["prefix_ticks"],
                        paid_controls=self.ticks-self.job["prefix_ticks"],frame0_success=False,
                        complete_trajectory="lossless native snapshot chain including original prefix and terminal arrays"))
                self.writer.save=save_suffix
                retain=True
            r=super().finish(path,retain,truncated);r["constraint_valid_grip_open_deg"]=self.legal_angle
            r["native_step_s"]=self.native_s;r["render_observe_s"]=self.render_s
            write(path/"result.json",r);return r
    return World

def World(job):
    return world_type()(job)

def serve():
    from scripts.multimodal import mm05_native,mm05_cpu
    from scripts.multimodal.mm06_reward import OLD
    mm05_native.World=world_type()
    mm05_cpu.CONFIG=ROOT/"F/cpu-pool.json"
    mm05_native.serve()

if __name__=="__main__":serve()
