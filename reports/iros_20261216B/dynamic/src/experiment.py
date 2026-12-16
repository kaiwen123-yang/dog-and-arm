"""Inputs to the plant and evaluator. No scenario ids or future events reach the new policy."""
from scenarios import design,torque,DT
from random import Random

def roots():
    envs={i:e for i,e in enumerate(design())}
    # Fit dynamics residuals on distinct simulated initial conditions.
    for i in [*range(20,28),*range(40,48),*range(60,64),*range(90,94)]:
        g=Random(12142026+i)
        u=lambda a,b: round(g.uniform(a,b),7)
        fit=i<30
        hard=i in (44,45,46,47,62,63)
        e=dict(slot=i,split='fit' if fit else ('shift' if hard else 'new'),
            mass_scale=u(.7,1.6) if not hard else u(1.65,2.15),
            friction_Nm=u(.18,1.28) if not hard else u(1.35,1.66),
            damping_Nms=u(.18,.52) if not hard else u(.55,.8),
            wheel_mu=u(.72,1.15),finger_mu=u(.78,1.18),
            dx=u(-.018,.018),dy=u(-.018,.018),yaw_deg=u(-3,3),
            torque_Nm=u(1.45,3.45),onset=10*g.randint(55,125),
            ramp=10*g.randint(5,16),duration=10*g.randint(55,130),
            slow_fall=10*g.randint(55,110),delay=g.randint(0,3),
            blind_sensor_seed=4710000+i,sigma_N=u(.02,.12),bias_N=u(-.18,.18))
        envs[i]=e
    envs[83]=dict(envs[0],slot=83,mass_scale=1.,friction_Nm=1.5,damping_Nms=.3,
                   wheel_mu=1.,finger_mu=1.,dx=0.,dy=0.,yaw_deg=0.,delay=0,sigma_N=0.,bias_N=0.)
    return envs

def domain(e,kind):
    d=dict(e)
    if kind in ('nominal','sensor'):
        d.update(mass_scale=1.,friction_Nm=.1,damping_Nms=.3,wheel_mu=1.,finger_mu=1.,dx=0.,dy=0.,yaw_deg=0.)
    if kind in ('nominal','physics'):
        d.update(delay=0,sigma_N=0.,bias_N=0.)
    if kind not in ('nominal','physics','sensor','both'):raise ValueError(kind)
    return d

def external(e,profile,k):
    if profile not in ('sustain','reverse','constant'):
        return torque(e,profile,k)
    cut=e["onset"]+e["ramp"]+e["duration"]
    if k<cut:return torque(e,'release',k)
    # A three-second plateau then a gentle fall keeps final release physically meaningful.
    j=k-cut
    if profile=='constant':return -e['torque_Nm']
    sign=1 if profile=='reverse' else -1
    return sign*e['torque_Nm']*max(0.,1-max(0,j-1499)/e['slow_fall'])

