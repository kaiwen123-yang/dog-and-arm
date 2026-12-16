"""Summarize the archived kinematic screens. No GitHub, simulation or training."""
from hashlib import sha256
from pathlib import Path as P
import json
import csv
import numpy as np
from scipy.stats import rankdata
from selector import conflict

run=json.loads(P('run.json').read_bytes())
timing=json.loads(P('timing.json').read_bytes())
for name,h in {**run['files'],**timing['files']}.items():
    assert sha256(P(name).read_bytes()).hexdigest()==h,name
poses=list(csv.DictReader(open('poses.csv')))
actions=run['actions']
task,study,profile,group=[np.array([r[k] for r in poses]) for k in ('task','study','profile','group')]
angle=np.array([int(r['angle']) for r in poses])
slot=np.array([int(r['slot']) for r in poses])
gain=np.array([float(r['next_500ms_gain_deg'] or 'nan') for r in poses])
checked=np.load('checked.npz')
observed=checked['observed'][:,0]
assert np.array_equal(np.isfinite(observed),np.isfinite(gain))


def pct(x):
    return np.percentile(x,[5,50,95]).tolist()


def corr(a,b):
    if len(a)<3 or min(np.ptp(a),np.ptp(b))==0:
        return None
    return float(np.corrcoef(rankdata(a),rankdata(b))[0,1])


def auc(a,b):
    if not b.any() or b.all():
        return None
    n=int(b.sum())
    return float((rankdata(a)[b].sum()-n*(n+1)/2)/(n*(len(b)-n)))


def compare_motion(d,idx):
    """No future input, demand probe with body held still, evaluated on parked records."""
    ok=idx&np.isfinite(gain)&np.isin(group,['devStation','refStill','newStill'])
    actual=observed[ok]
    stalled=gain[ok]<.25
    out=dict(n=len(actual),slow=int(stalled.sum()))
    features={'angle':angle[ok], 'small_margin':-d['initial'][ok], 'required_rate':d['pred'][ok,0],
              'axis_alignment':abs(d['rho'][ok])}
    for name,x in features.items():
        out[name]=dict(speed_corr=corr(x,actual),slow_auc=auc(x,stalled))
    return out


def score(d,q,correct,table,idx,subset):
    all_ids=np.flatnonzero(idx)
    n=len(all_ids)
    loc=np.arange(n)
    truth=d['req'][idx,:subset]
    pred=d['pred'][idx,:subset]
    margin=d['margin'][idx,:subset]
    revised=correct[idx,:subset]
    opt=truth.min(1)
    out=dict(n=n,roots=len(set(slot[idx])),rates={},methods={})
    assert d['good'][idx,:subset].all() and (d['mmin'][idx,:subset]>=0).all()
    for lim in (.15,.20,.25,.30,.40):
        out['rates'][lim]=dict(all_unsafe=int(sum(opt>lim)),
            any_unsafe=int(sum(truth.max(1)>lim)),mixed=int(sum((opt<=lim)&(truth.max(1)>lim))))
    for method,index in [('park',np.zeros(n,int)),('roll',np.ones(n,int)),
                         ('angle_table',table[idx]),('margin',margin.argmax(1)),('direction',pred.argmin(1)),
                         ('refined',revised.argmin(1))]:
        value=truth[loc,index]
        ratio=value/opt
        info=dict(near_2pct=int(sum(ratio<=1.02)),best=int(sum(abs(value-opt)<1e-9)),p50=float(np.median(value)),
                  over_025=int(sum(value>.25)),regret_ratio_q05_q50_q95=pct(ratio-1.))
        if method in ('direction','refined'):
            model=pred if method=='direction' else revised
            chosen=model[loc,index]
            info.update(false_safe=int(sum((chosen<=.25)&(value>.25))),
                 false_block=int(sum((chosen>.25)&(value<=.25))),
                 error_q95=float(np.percentile(abs(model-truth),95)),max_abs=float(np.max(abs(model-truth))),
                 method_chosen={k:int(sum(index==j)) for j,k in enumerate(actions) if (index==j).any()})
        out['methods'][method]=info
    return out


def rounded(x):
    if isinstance(x,dict):
        return {k:rounded(v) for k,v in x.items()}
    if isinstance(x,list):
        return [rounded(v) for v in x]
    if isinstance(x,float):
        return round(x,8)
    return x


def compact_csv(name,rows):
    with open(name,'w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows([rounded(r) for r in rows])


def summarize():
    summary={}
    angles=[]
    cases=[]
    for j in [0,1]:
        d={k:a for k,a in np.load(f'result{j+1}.npz').items()}
        correct=checked['required'][j]
        for name in ['push15','push25','pull60','transfer']:
            if j and name.startswith('push'):
                continue
            base='pull60' if name=='transfer' else name
            idx=(task==name)&(study=='load') if name!='transfer' else study=='transfer'
            # Fixed table: from first four external-load roots per task, one action per angle.
            fit=(study=='load')&(task==base)&((slot-601)%8<4)
            hold=idx&~fit
            mode=name+'_'+str(j+1)
            info=dict(measured=compare_motion(d,idx)) if not j else {}
            for subset in (11,13):
                table=np.zeros(len(poses),int)
                for a in sorted(set(angle[idx])):
                    mask=fit&(angle==a)
                    assert mask.any()
                    table[angle==a]=np.median(d['req'][mask,:subset],axis=0).argmin()
                info[str(subset)]=dict(all=score(d,j,correct,table,idx,subset),
                                         disjoint=score(d,j,correct,table,hold,subset))
            summary[mode]=info
            for a in sorted(set(angle[idx])):
                sub=idx&(angle==a)
                z=d['req'][sub]
                s=correct[sub]
                rho=d['rho'][sub]
                sine=np.sqrt(np.maximum(0.,1-rho**2))
                limit=np.maximum(0.,abs(rho)*1.75-sine*np.sqrt(5.**2-1.75**2))
                pick=lambda score:actions[int(np.bincount(score.argmin(1)).argmax())]
                median=lambda x:float(np.median(x))
                angles.append(dict(panel=mode,angle_deg=int(a),poses=len(z),roots=len(set(slot[sub])),
                    forward_projection=median(d['proj'][sub]),axis_projection=median(rho),
                    radial_room_at_5mm=median(5*sine),min_arc_cost_at_1p75mm=median(limit),
                    park=median(z[:,0]),roll=median(z[:,1]),best_no_yaw=median(z[:,:11].min(1)),
                    best=median(z.min(1)),min_angle=median(z[np.arange(len(z)),d['margin'][sub].argmax(1)]),
                    frequent_no_yaw=pick(s[:,:11]),frequent=pick(s),angle_table=actions[table[sub][0]],
                    best_above_025=int(sum(z.min(1)>.25)),q_margin_deg=median(np.degrees(d['initial'][sub]))))
            ex=idx&((np.isin(slot,[601,612,617,623,624])&np.isin(group,['devStation','devFixed'])&
                     np.isin(profile,['quiet','reverse']))|((slot==709)&np.isin(group,['newMoving','newStill'])))
            for i in np.flatnonzero(ex&np.isin(angle,[2,12,20,24,35,40,58])):
                rec=poses[i]
                cases.append(dict(id=rec['id'],mode=mode,actual_angle=float(rec['angle_actual']),
                    open_seconds=float(rec['t']),sample_step=int(rec['sample_step']),rho=float(d['rho'][i]),
                    projection=float(d['proj'][i]),rank=actions[correct[i].argmin()],
                    pure_margin=actions[d['margin'][i].argmax()],min_arm_deg=float(np.degrees(d['initial'][i])),
                    measured_future_half_s_deg=float(rec['next_500ms_gain_deg']) if rec['next_500ms_gain_deg'] else None,
                    recorded_full=rec['full'],**{k:float(v) for k,v in zip(actions,d['req'][i])}))
    P('summary.json').write_text(json.dumps(rounded(summary),ensure_ascii=False,separators=(',',':'),allow_nan=False))
    compact_csv('angles.csv',angles)
    compact_csv('cases.csv',cases)
    print(len(summary),len(angles),len(cases))


if __name__=='__main__':
    summarize()
