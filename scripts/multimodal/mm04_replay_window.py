"""Device-resident immutable demonstrations and the same 64-episode chronological replay window."""
from collections import deque
import numpy as np
import torch

Q_FIELDS=("state","base","act","reward","discount","next","next_base")
BC_FIELDS=("state","base","label")

def storage_device(device,nbytes):
    device=torch.device(device)
    if device.type!="cuda":return device
    free,_=torch.cuda.mem_get_info(device)
    return device if nbytes<=768*1024**2 and nbytes+12*1024**3<free else torch.device("cpu")

class FixedBC:
    def __init__(self,source,device):
        self.device=torch.device(device)
        target=storage_device(device,sum(source[k].nbytes for k in BC_FIELDS))
        self.columns={k:torch.as_tensor(source[k],device=target) for k in BC_FIELDS}
        self.target=target

    def sample(self,ids):
        idx=torch.as_tensor(ids,dtype=torch.long,device=self.target)
        return {k:v.index_select(0,idx).to(self.device) for k,v in self.columns.items()}

class ReplayWindow:
    """The static rows precede a circular buffer. A single index vector addresses both halves."""
    def __init__(self,offline,device):
        self.device=torch.device(device)
        self.base=len(offline["state"])
        self.lengths=deque()
        self.first=self.size=self.capacity=0
        self.columns={k:torch.as_tensor(offline[k]) for k in Q_FIELDS}
        self.row_bytes=sum(x.element_size()*x[0].numel() for x in self.columns.values())
        self._grow(4096)

    def _grow(self,capacity):
        target=storage_device(self.device,(self.base+capacity)*self.row_bytes)
        restored={}
        for k,old in self.columns.items():
            new=torch.empty((self.base+capacity,*old.shape[1:]),device=target,dtype=old.dtype)
            new[:self.base].copy_(old[:self.base])
            n=min(self.size,self.capacity-self.first)
            if n:new[self.base:self.base+n].copy_(old[self.base+self.first:self.base+self.first+n])
            if self.size>n:new[self.base+n:self.base+self.size].copy_(old[self.base:self.base+self.size-n])
            restored[k]=new
        self.first,self.capacity,self.columns,self.target=0,capacity,restored,target

    def append(self,episode):
        n=len(episode["state"])
        if len(self.lengths)==64:
            drop=self.lengths.popleft()
            self.first=(self.first+drop)%self.capacity
            self.size-=drop
        if self.size+n>self.capacity:self._grow(max(self.capacity*2,self.size+n))
        dest=(self.first+self.size)%self.capacity
        contiguous=min(n,self.capacity-dest)
        for k,table in self.columns.items():
            src=torch.as_tensor(episode[k])
            if contiguous:table[self.base+dest:self.base+dest+contiguous].copy_(src[:contiguous])
            if n>contiguous:table[self.base:self.base+n-contiguous].copy_(src[contiguous:])
        self.size+=n
        self.lengths.append(n)

    def sample(self,offline_ids,online_ids=None):
        if online_ids is not None:
            actual=self.base+(self.first+online_ids)%self.capacity
            ids=np.concatenate((offline_ids,actual))
        else:ids=offline_ids
        idx=torch.as_tensor(ids,dtype=torch.long,device=self.target)
        return {k:table.index_select(0,idx).to(self.device) for k,table in self.columns.items()}
