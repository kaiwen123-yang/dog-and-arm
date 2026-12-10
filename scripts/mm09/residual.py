"""Bound to MM09-only training trajectories and physical debits."""
from scripts.mm09.common import *
import torch
def fit(j,d,cost):
    from scripts.mm08 import downstream as td
    td.R=R
    files=[locked(k,'transitions.npy') for k in j['sources']]
    assert all(result(k)['split']=='train' for k in j['sources'])
    path=td.fit_delta(d,files,j['parent_sha'],j['imagined'],steps=4096)
    if not path:
        cost['paid']=4096
        return dict(withheld=True,reason=read(d/'withheld.json')['reason'])
    ck=torch.load(path,map_location='cpu',weights_only=False)
    cost['paid']=ck['updates']+(ck['updates']+1)//2+ck['world_updates']
    return dict(withheld=False,weights=sha(path),imagined=ck['imagined_samples'],real=ck['real_transitions'])
def load_delta(k):
    from scripts.mm08.downstream import load_delta as load
    if k=='zero':return load(dict(residual='zero'))
    p=locked(k,'residual.pt')
    return load(dict(residual=str(p),residual_sha=sha(p),actor_sha=read(dst(k)/'job.json')['parent_sha']))
