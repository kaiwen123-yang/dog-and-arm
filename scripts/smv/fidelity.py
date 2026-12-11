"""Finite *forward* probes for an independently trained return model.
Each direction is a unit vector in normalized action-sequence coordinates.
No simulator gradients and no implied permission to actuate hardware.
"""
import math
from itertools import combinations
from statistics import median


def projected_cosine(probes, noise_floor, min_directions=8):
    """Compare projections, never the cosine of two scalars.
    Vectors, independent directions and matched physical starts are audited upstream.
    """
    if not math.isfinite(noise_floor) or noise_floor<0 or min_directions<2:
        raise ValueError("invalid noise policy")
    used=set()
    xs,ys=[],[]
    nonsmooth=0
    for p in probes:
        if p["direction"] in used:
            raise ValueError("duplicated direction")
        used.add(p["direction"])
        e,m,u,v = (p[k] for k in ("epsilon","model_directional","native_plus","native_minus"))
        if not all(map(math.isfinite,(e,m,u,v))) or e<=0:
            raise ValueError("invalid probe")
        if not all(p[k] is True for k in ("same_mode","unclipped","full_window","identical_parent")):
            nonsmooth+=1
            continue
        xs.append(m)
        ys.append((u-v)/(2*e))
    a=math.hypot(*xs)
    b=math.hypot(*ys)
    valid=len(xs)>=min_directions and a>noise_floor and b>noise_floor
    return dict(total=len(used),smooth=len(xs),separate=nonsmooth,eligible=valid,
                cosine=sum(x*y for x,y in zip(xs,ys))/(a*b) if valid else None)


def summary(anchors):
    values=[r["cosine"] for r in anchors if r["eligible"]]
    return dict(n=len(anchors),eligible=len(values),median=median(values) if values else None)


def contrast_four(pred, native, tie=0.0):
    """One predesignated reference and three alternatives, higher return is better."""
    if (len(pred)!=4 or len(native)!=4 or tie<0 or
        not all(map(math.isfinite,(*pred,*native,tie)))):
        raise ValueError("need four finite values")
    def sign(x):
        return 0 if abs(x)<=tie else (1 if x>0 else -1)
    def top(v):
        order=sorted(range(4),key=v.__getitem__,reverse=True)
        return order[0] if v[order[0]]-v[order[1]]>tie else None
    dots=xx=yy=0
    for i,j in combinations(range(4),2):
        x,y=sign(pred[i]-pred[j]),sign(native[i]-native[j])
        dots+=x*y
        xx+=x*x
        yy+=y*y
    a,b=top(pred),top(native)
    return dict(gain_mae=sum(abs((pred[k]-pred[0])-(native[k]-native[0])) for k in range(1,4))/3,
                tau_b=dots/math.sqrt(xx*yy) if xx and yy else None,
                top_correct=(a==b) if a is not None and b is not None else None,
                chosen_over_parent=native[a]-native[0] if a is not None else None)
