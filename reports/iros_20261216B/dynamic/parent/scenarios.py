"""Development-only P6 push pilot. Physics profiles are inputs to the plant, never to the feedback law."""
import itertools
import random

SEED=20261214
PROFILES=("quiet","resist","release","assist")
LAWS=("p6","arm","body","both")
DT=.002


def design():
    rows=[]
    for i in range(8):
        r=random.Random(SEED*100+i)
        outer=i>=4
        def draw(x,y):
            return round(r.uniform(x,y),7)
        def outside(lo,hi):
            return (1 if i%2 else -1)*draw(lo,hi)
        # Disjoint *ranges* for inertia and injected feedback-channel delay.
        # Same draw and exogenous forcing times for all variants of one root.
        scale=draw(.72,1.30) if not outer else (draw(.48,.65) if i%2==0 else draw(1.60,2.05))
        mu=draw(.18,.95) if not outer else draw(.90,1.65)
        row=dict(slot=i,split="shift" if outer else "inner",mass_scale=scale,
                 friction_Nm=mu,damping_Nms=draw(.18,.48) if not outer else draw(.5,.72),
                 wheel_mu=draw(.82,1.18) if not outer else draw(.68,.81),
                 finger_mu=draw(.86,1.15) if not outer else draw(.72,.85),
                 dx=draw(-.018,.018),dy=draw(-.018,.018),
                 yaw_deg=outside(2.1,3.8) if outer else draw(-2.,2.),
                 torque_Nm=draw(1.35,2.85) if not outer else draw(2.35,3.7),
                 onset=10*r.randint(55,180),ramp=10*r.randint(4,17),
                 duration=10*r.randint(62,155),slow_fall=10*r.randint(55,140),
                 delay= r.randint(0,1) if not outer else r.randint(2,3),
                 blind_sensor_seed=SEED*1000+i,sigma_N=draw(.02,.06) if not outer else draw(.07,.12),
                 bias_N=draw(-.08,.08) if not outer else outside(.1,.22))
        rows.append(row)
    return rows


def cases():
    return [dict(env=row,profile=p,law=l)
            for row,p,l in itertools.product(design(),PROFILES,LAWS)]


def torque(row,profile,k):
    """Positive rotates the passive leaf in the opening direction.
    'resist' tapers down, 'release' drops to zero within one 2 ms step.
    Matching prefixes end at onset+ramp+duration, including the full plateau.
    """
    if profile not in PROFILES:
        raise ValueError(profile)
    if profile=="quiet" or k<row["onset"]:
        return 0.
    j=k-row["onset"]
    end=row["ramp"]+row["duration"]
    if j<row["ramp"]:
        v=(j+1)/row["ramp"]
    elif j<end:
        v=1.
    elif profile=="resist":
        v=max(0.,1-(j-end+1)/row["slow_fall"])
    else:
        v=0.
    return (1 if profile=="assist" else -1)*row["torque_Nm"]*v


if __name__=="__main__":
    import json
    print(json.dumps(dict(seed=SEED,roots=design(),profiles=PROFILES,laws=LAWS,
                          scope="P6 pilot, no training, not a blind test"),indent=2))

