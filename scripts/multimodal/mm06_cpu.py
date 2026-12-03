"""Select D54's distinct NUMA-local CPU cores for native simulation and learning."""
import os
from pathlib import Path
import subprocess
import psutil
from scripts.multimodal.mm05_common import write,read
from scripts.multimodal.mm06_account import F
CONFIG=F/'cpu-pool.json'
def configure():
    if CONFIG.exists():return read(CONFIG)
    bus=subprocess.check_output(['nvidia-smi','--query-gpu=pci.bus_id','--format=csv,noheader'],text=True).strip().lower()
    node=int((Path('/sys/bus/pci/devices')/bus[-12:]/'numa_node').read_text())
    cpus=Path(f'/sys/devices/system/node/node{node}/cpulist').read_text().strip()
    local=set()
    for span in cpus.split(','):
        pair=list(map(int,span.split('-')));local.update(range(pair[0],pair[-1]+1))
    util=psutil.cpu_percent(interval=1.,percpu=True)
    ids={}
    for c in sorted(local & os.sched_getaffinity(0),key=lambda x:(util[x],x)):
        t=Path(f'/sys/devices/system/cpu/cpu{c}/topology')
        key=tuple(int((t/v).read_text()) for v in ['physical_package_id','core_id'])
        ids.setdefault(key,c)
    cores=list(ids.values())[:25]
    if len(cores)!=25:raise ValueError('Insufficient distinct local CPU cores for the registered allocation')
    spec=dict(native_cpus=sorted(cores[:18]),learner_coordinator_io_cpus=sorted(cores[18:]),node=node,
              gpu_pci=bus,cgroup_cpu_max=Path('/sys/fs/cgroup/cpu.max').read_text().strip(),
              cgroup_memory_max=int(Path('/sys/fs/cgroup/memory.max').read_text()),
              scope='Only child processes of MM06 are bound. GPU tasks and native admission follow queue reservations.')
    write(CONFIG,spec)
    return spec
if __name__=='__main__':print(configure())
