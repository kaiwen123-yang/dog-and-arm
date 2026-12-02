"""Read the solved Warp fields used by the original CPU P6 teacher in a single group transfer."""
import numpy as np
import torch
import warp as wp
import mujoco as mj
from mujoco_warp._src.types import ContactType
from mujoco_warp._src.io import CONTACT_EXCLUDE_PASSIVE,CONTACT_EXCLUDE_INCLUDE


# These are the inputs consumed by P6 before/after, ContactMeter, mj_contactForce and mj_objectVelocity.
FIELDS=("time","qpos","qvel","qfrc_bias","actuator_force","site_xpos","xpos","xmat","xipos","ximat","xaxis","subtree_com","cvel","ne","nf","nl","nefc")
CONTACT=("worldid","type","efc_address","dim","geom","dist","pos","frame","friction","adhesion")
EXPORT=int(ContactType.CONSTRAINT|ContactType.PASSIVE)


class TeacherReadback:
    def __init__(self,model,data):
        if model.opt.cone!=mj.mjtCone.mjCONE_ELLIPTIC or model.nflex:
            raise ValueError("Bulk P6 readback is qualified only for the complete registered elliptic rigid plant")
        self.d=data;self.m=model
        views={k:wp.to_torch(getattr(data,k)) for k in FIELDS}
        views.update({"contact."+k:wp.to_torch(getattr(data.contact,k)) for k in CONTACT})
        views["efc_force"]=wp.to_torch(data.efc.force)
        self.views=views
        self.host={k:torch.empty(v.shape,dtype=v.dtype,pin_memory=True) for k,v in views.items()}
        self.ar={k:t.numpy() for k,t in self.host.items()}
        self.nacon=wp.to_torch(data.nacon)
        self.ready=torch.cuda.Event()

    def capture(self):
        n=min(int(self.nacon[0].item()),self.d.naconmax)
        for key,v in self.views.items():
            if key.startswith("contact."):
                self.host[key][:n].copy_(v[:n],non_blocking=True)
            else:self.host[key].copy_(v,non_blocking=True)
        self.ready.record();self.ready.synchronize()
        self.n=n
        ids=self.ar["contact.worldid"][:n];types=self.ar["contact.type"][:n]
        self.contact_world=np.where((types&EXPORT)!=0,ids,-1)

    def fill(self,out,k):
        a=self.ar
        for key in ("qpos","qvel","qfrc_bias","actuator_force","site_xpos","xpos","xipos","xaxis","subtree_com","cvel","xmat","ximat"):
            field=getattr(out,key);field[:]=a[key][k].reshape(field.shape)
        out.time=float(a["time"][k])
        which=np.flatnonzero(self.contact_world==k)
        count=len(which);ne,nf,nl=(int(a[key][k]) for key in ("ne","nf","nl"))
        nefc=min(int(a["nefc"][k]),self.d.njmax)
        if out.ncon!=count or out.nefc!=nefc:
            mj._functions._realloc_con_efc(out,ncon=count,nefc=nefc,nJ=nefc*self.m.nv)
        out.ncon=count;out.ne=ne;out.nf=nf;out.nl=nl
        contacts=out.contact
        for key in ("dim","geom","dist","pos","frame","friction","adhesion"):
            dst=getattr(contacts,key)[:count];dst[:]=a["contact."+key][which].reshape(dst.shape)
        passive=(a["contact.type"][which]&int(ContactType.PASSIVE))!=0
        contacts.exclude[:count]=np.where(passive,CONTACT_EXCLUDE_PASSIVE,CONTACT_EXCLUDE_INCLUDE)
        dims=a["contact.dim"][which].astype(np.intp,copy=False)
        addresses=a["contact.efc_address"][which]
        base=ne+nf+nl
        if base:out.efc_force[:base]=a["efc_force"][k,:base]
        if not count:return
        valid=addresses[:,0]>=0
        widths=np.where(valid,dims,0)
        offsets=base+np.cumsum(widths)-widths
        contacts.efc_address[:count]=np.where(valid,offsets,-1)
        # Restore the same contact ordering as mujoco_warp.get_data_into.
        mask=np.arange(addresses.shape[1])[None,:]<widths[:,None]
        ordered=addresses[mask]
        if base+len(ordered)>nefc:raise ValueError("Warp constraint overflow during P6 readback")
        if len(ordered):out.efc_force[base:base+len(ordered)]=a["efc_force"][k,ordered]
