"""Read-only reuse of immutable curriculum prefixes. Every live world has its own writable history."""
from collections import OrderedDict,defaultdict
from copy import deepcopy
from pathlib import Path
import os
import numpy as np

_STARTS=OrderedDict()
_CHARGE=0
_IMAGES=OrderedDict()


def start(path,read_snapshot):
    global _CHARGE
    p=Path(path);st=p.stat();key=(str(p),st.st_mtime_ns,st.st_size)
    if key not in _STARTS:
        snap=read_snapshot(p)
        # Count array payload and list/object overhead. This per-worker bound applies only to restored lanes.
        weight=sum(sum(getattr(v,"nbytes",8)+176 for v in values) for values in snap["arrays"].values())+262144
        limit=768*2**20
        while _STARTS and _CHARGE+weight>limit:
            _,(_,n)=_STARTS.popitem(last=False);_CHARGE-=n
        if weight<=limit:
            _STARTS[key]=(snap,weight);_CHARGE+=weight
    else:
        _STARTS.move_to_end(key);snap=_STARTS[key][0]
    # The immutable prefix's array elements belong to already completed physics intervals.
    # Writers only change freshly appended action/substep rows. Dynamic judge and teacher state never alias.
    clone={k:deepcopy(v) for k,v in snap.items() if k not in ("arrays","last_image")}
    clone["arrays"]=defaultdict(list,{k:list(vals) for k,vals in snap["arrays"].items()})
    clone["last_image"]=snap["last_image"]
    return clone


def frame_zero(writer,data,scene_identity):
    t=float(data.time)
    key=(scene_identity,data.qpos.tobytes(),data.qvel.tobytes())
    saved=_IMAGES.get(key)
    if saved and saved[1]:
        _IMAGES.move_to_end(key)
        return writer.boundary(t,data.qpos,data.qvel,image=saved[0])
    p,image=writer.boundary(t,data.qpos,data.qvel)
    if saved:
        if all(a.dtype==b.dtype and np.array_equal(a,b) for a,b in zip(image,saved[0],strict=True)):
            _IMAGES[key]=(saved[0],True)
        else:_IMAGES.pop(key,None)
    else:
        if len(_IMAGES)>=32:_IMAGES.popitem(last=False)
        _IMAGES[key]=(tuple(x.copy() for x in image),False)
    return p,image
