"""Sample a finite number of real H06 inference calls and separate transfer directions."""
from collections import defaultdict
from pathlib import Path
import torch
from scripts.multimodal.mm05_common import read,write
from scripts.multimodal.mm06_policy import ROOT

def duration_us(evt):
    if hasattr(evt,"time_range"):return float(evt.time_range.end-evt.time_range.start)
    return float(evt.device_time_total)
def direction(name):
    name=name.lower().replace(" ","")
    if not ("memcpy" in name or "copy" in name):return None
    if "htod" in name or "h2d" in name or "hosttodevice" in name:return "H2D"
    if "dtoh" in name or "d2h" in name or "devicetohost" in name:return "D2H"
    return None

class TransferWindow:
    def __init__(self,method,seed):
        self.path=ROOT/f"F/performance/transfer-{method}-{seed}.json"
        self.record=read(self.path) if self.path.exists() else dict(method=method,seed=seed,extra_native_steps=0,extra_optimizer_steps=0,windows={})
    def call(self,key,operation,fixed):
        if key in self.record["windows"]:return operation()
        # Graph captures are already complete for this real call. No profiling
        # region spans an optimizer, native environment step, or second process.
        prof=None;output=None
        try:
            from torch.profiler import ProfilerActivity,profile
            prof=profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA])
            prof.__enter__()
        except (RuntimeError,AttributeError,ImportError) as err:
            prof=None;failure=type(err).__name__+": "+str(err)
        if prof is not None:
            try:output=operation()
            except BaseException:
                import sys
                prof.__exit__(*sys.exc_info());raise
            try:
                prof.__exit__(None,None,None)
                groups={"H2D":defaultdict(list),"D2H":defaultdict(list)}
                for evt in prof.events():
                    way=direction(evt.name)
                    if way and "CUDA" in str(evt.device_type).upper():
                        groups[way][evt.name].append(duration_us(evt))
                if all(groups.values()):
                    report={k:dict(count=sum(map(len,c.values())),total_cuda_us=sum(sum(v) for v in c.values()),
                              by_activity={name:dict(count=len(v),cuda_us=sum(v)) for name,v in c.items()}) for k,c in groups.items()}
                    self.save(key,dict(measurement="CUPTI GPU activities inside one actual production call",directions=report))
                    return output
                failure="CUPTI returned no directional device events for one or both directions"
            except (RuntimeError,AttributeError,ValueError) as err:
                failure=type(err).__name__+": "+str(err)
        else:output=operation()
        # The real production call above runs exactly once. Measure separate
        # scratch copies of the same actual buffers if CUPTI is unavailable.
        start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
        inputs=[fixed.cmd_host] if key=="exploration-command" else [fixed.xhost]+(fixed.host_image if key=="wrist-exposure" else [])
        destinations=[torch.empty_like(v,device=fixed.g.device) for v in inputs]
        start.record()
        for gpu,host in zip(destinations,inputs):gpu.copy_(host,non_blocking=True)
        end.record();end.synchronize();h2d=start.elapsed_time(end)*1000.
        source=fixed.cmd_graph.out if key=="exploration-command" else fixed.graph.out[0]
        start.record();copy=source.cpu();end.record();end.synchronize();d2h=start.elapsed_time(end)*1000.
        self.save(key,dict(measurement="separate CUDA-event component copies of live pinned H2D input(s) and identical pageable D2H output; excludes auxiliary index transfers and staging",
              reason=failure,H2D_cuda_us=h2d,D2H_cuda_us=d2h,H2D_bytes=sum(v.numel()*v.element_size() for v in inputs),
              D2H_bytes=copy.numel()*copy.element_size()))
        return output
    def save(self,key,row):
        self.record["windows"][key]=row
        write(self.path,self.record)

