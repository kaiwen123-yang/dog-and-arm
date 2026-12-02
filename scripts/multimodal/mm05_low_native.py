"""Persistent native L16 requests and responses. No optimizer in a physics worker."""
import sys
import numpy as np
from scripts.multimodal.mm03_c_native import send, receive
from scripts.multimodal.mm05_common import ROOT

def native():
    import os
    os.environ["MM04_CONTACT_ROOT"]=str(ROOT)
    from scripts.multimodal.mm05_cpu import bind
    bind()
    from scripts.multimodal.mm04_b_native import case,run
    src,dst=sys.stdin.buffer,sys.stdout.buffer
    sys.stdout=sys.stderr
    while True:
        job=receive(src)
        if job is None:return
        desc=case(job["index"],job["split"])
        desc.update(mm05=True,decision_limit=job["limit"],reference_version="v2.1")
        def policy(x,cmd,rng):
            send(dst,("action",x,cmd))
            return receive(src)
        data,summary,_=run(desc,policy,np.random.default_rng(job["seed"]),collector_root=str(ROOT))
        send(dst,("end",data,summary))


if __name__=="__main__":native()
