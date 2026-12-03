"""One recurrent batcher per ABI, with independent causal histories on each native lane."""
import os
import collections
from multiprocessing.connection import Listener,Client,wait
from pathlib import Path
import selectors
import socket
import time
import numpy as np
import torch
from scripts.mm07.common import ROOT, ABI, digest, now, write
from scripts.mm07.policy import load_actor
from scripts.multimodal.obs_actor import Policy

SOCKET=str(ROOT/"resources/oracle.sock")
def client():return Client(SOCKET,family="AF_UNIX")
def serve():
    import fcntl
    lock=(ROOT/"resources/inference.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if os.path.exists(SOCKET):os.unlink(SOCKET)
    listener=Listener(SOCKET,family="AF_UNIX",backlog=40)
    listen_socket=listener._listener._socket
    device="cpu";torch.set_num_threads(1)
    clients={};models=collections.OrderedDict();calls=0;batches=0;max_batch=0;elapsed=0.
    with torch.inference_mode():
        while True:
            ready=wait([listen_socket,*clients],timeout=1)
            if listen_socket in ready:
                ready.remove(listen_socket);c=listener.accept();clients[c]=None
            by=collections.defaultdict(list)
            for c in ready:
                try:
                    msg=c.recv()
                    if msg[0]=="init":
                        _,path,sealed,prefix=msg
                        if path not in models:
                            if digest(path)!=sealed:raise ValueError("Unmatched inference SHA")
                            pkg=torch.load(path,map_location=device,weights_only=False)
                            if pkg["abi"]==ABI:net,pkg=load_actor(path,device)
                            else:
                                net=Policy(pkg["spec"],pkg["mean"],pkg["std"],pkg["label_scale"]).to(device).eval()
                                net.load_state_dict(pkg["model"])
                            models[path]=(net,pkg["abi"]==ABI)
                            live={s[0] for s in clients.values() if s}
                            for stale in list(models):
                                if len(models)<=16:break
                                if stale!=path and stale not in live:models.pop(stale)
                        h=torch.zeros(1,1,128)
                        for start in range(0,len(prefix),512):
                            _,h=models[path][0].recurrent(torch.as_tensor(prefix[start:start+512])[None],h)
                        clients[c]=(path,h);c.send(True)
                    elif msg[0]=="act":by[clients[c][0]].append((c,msg[1]))
                    elif msg[0]=="state":c.send(clients[c][1].numpy().copy())
                    else:raise ValueError(msg[0])
                except (EOFError,ConnectionResetError,BrokenPipeError):c.close();clients.pop(c,None)
                except Exception as exc:
                    c.send(dict(error=repr(exc)));c.close();clients.pop(c,None)
            for path,group in by.items():
                t=time.perf_counter();net,new=models[path];x=torch.from_numpy(np.stack([v for _,v in group]))[:,None]
                h=torch.cat([clients[c][1] for c,_ in group],1)
                y,h=net.recurrent(x,h)
                a=net.decode(y[:,0],x[:,0])[:,0] if new else net.actions(y[:,0])
                for j,(c,_) in enumerate(group):
                    clients[c]=(path,h[:,j:j+1].clone())
                    try:c.send(a[j].numpy())
                    except (BrokenPipeError,ConnectionResetError):c.close();clients.pop(c,None)
                prev=calls;calls+=len(group);batches+=1;max_batch=max(max_batch,len(group));elapsed+=time.perf_counter()-t
                if calls//1024!=prev//1024 or prev==0:write(ROOT/"resources/inference.json",dict(at=now(),requests=calls,batches=batches,max_batch=max_batch,
                    cpu_seconds=elapsed,device=device,models=len(models)))
if __name__=="__main__":serve()
