"""Recompute the fixed historical contrasts, never issue a physical job.
Run from a full clone with the D005 commit or use --evidence <local D005 evidence dir>.
Only existing data are used. No network or model inference.
"""
import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
EXEC = "686562f2a25ce3cb04f872b9d9ea509d5f6ab101"
IDS = {
    "fresh2_precision": "92d0a65d3929ee4366474a77482905291b4c6c8e",
    "fresh3_ablation": "750ad62ef9b71e84de5af09325abafdd0208a516",
    "fresh3_check": "824511ecdbb0bf1a701aa1bc1b7bfc3f6d8383d5",
    "native": "1a9a5c9c2db4b08acb401636b61621e4774f9e46",
}
ORDER = ("arm", "no_leg", "no_wheel", "joint")


def obj(name, directory):
    if name == "native":
        blob = (HERE.parent/"native.json").read_bytes()
    elif directory:
        blob = (directory/(name+".json")).read_bytes()
    else:
        spec = EXEC+":reports/iros_d005/evidence/"+name+".json"
        blob = subprocess.check_output(["git", "show", spec], cwd=HERE,
                                       env=dict(os.environ, GIT_NO_LAZY_FETCH="1"))
    actual = hashlib.sha1(b"blob "+str(len(blob)).encode()+b"\0"+blob).hexdigest()
    if actual != IDS[name]:
        raise ValueError(f"Unexpected input {name}: {actual}")
    return json.loads(blob)


def contrast(outcomes):
    a, w, p, j = outcomes
    return dict(cells=outcomes, mixed=j-w-p+a, unique_joint=bool(j and not any([a,w,p])),
                best_single=max(a,w,p), wheel_after_pose=j-p)


def add(key, root, task, load, cells):
    assert len(cells)==4 and len({v['early'] for v in cells})==1
    raw=[int(v['full']) for v in cells]
    clean=[int(v['full'] and not v['early']) for v in cells]
    return dict(key=key, root=root, task=task, load=load, early=cells[0]['early'],
                raw=contrast(raw), clean=contrast(clean), traces=[v['trace'] for v in cells])


def old(directory, dataset, tag):
    d=obj(dataset,directory)
    assert d["verified_complete"] and not d["missing"] and not d["invalid"]
    out=[]
    for row in d['primary_rows']:
        if row['side']!='pull':
            continue
        task=row['task']
        methods=d['method_table'][task] if tag=="team" else dict(
            d['method_table'],refined=obj("fresh3_check",directory)['method'])
        variants={}
        for branch in d['ablation_rows']:
            m=branch['ablation']
            if (branch['root'],branch['load'])!=(row['root'],row['load']) or m not in ORDER:
                continue
            assert branch[tag]['trace']==row[tag]['trace'] and branch['task']==task
            assert m not in variants
            variants[m]=branch['control']
            aa=methods[tag][task]
            bb=methods[m][task]
            diff={x for x in set(aa)|set(bb) if aa.get(x)!=bb.get(x)}
            assert diff==dict(arm={'vx','wz','height','pitch'},no_leg={'height','pitch'},
                              no_wheel={'vx','wz'})[m]
        cells=[variants[k] for k in ORDER[:3]]+[row[tag]]
        assert all(v['from_zero'] for v in cells)
        out.append(add(row['key'],row['root'],task,row['load'],cells))
    return out


def recent(rows):
    data={(r['job'],r['method']):r for r in rows}
    out=[]
    for n in (41,45):
        for load in ('lo','mid','hi'):
            end=str(n)+'_'+load
            cells=[data['cut'+end,m] for m in ORDER[:3]]+[data['panel'+end,'policy']]
            assert len({(x['root'],x['start'],x['load'],x['time_to_permit_ms']) for x in cells})==1
            assert all(x['task']=='pull25' and not x['early'] for x in cells)
            row=add('panel'+end,cells[0]['root'],'pull25',load,
                    [dict(v,full=v['success'],trace=v['hash']) for v in cells])
            for field in ('tcp_max_mm','loaded_N','zone_mm','E'):
                row[field]=[x[field] for x in cells]
            out.append(row)
    return out


def diagnostic(rows):
    # These use future outcomes to bound retrospective coverage, never to select an online command.
    jobs=collections.defaultdict(dict)
    for r in rows:
        if r['job'].startswith('dom'):
            jobs[r['job']][r['method']]=r
    assert len(jobs)==24 and all(set(v)=={'refined','policy'} for v in jobs.values())
    out=collections.defaultdict(collections.Counter)
    for row in jobs.values():
        a,b=row['refined'],row['policy']
        assert a['root']==b['root'] and a['start']==b['start']
        d=out[a['root']]
        d['D005']+=int(a['clean'])
        d['D006']+=int(b['clean'])
        d['either']+=int(a['clean'] or b['clean'])
        d['neither']+=int(not (a['clean'] or b['clean']))
    return dict(by_root=out,oracle_by_root=sum(max(d['D005'],d['D006']) for d in out.values()),
                oracle_by_condition=sum(d['either'] for d in out.values()),
                both_fail=[k for k,r in jobs.items() if not any(i['clean'] for i in r.values())],
                noncausal=True)


def run(directory=None):
    rows=obj("native",directory)
    out={"cell_order":ORDER,"D005_commit":EXEC,"inputs":IDS,"panels":{},"domain":diagnostic(rows)}
    for name,panel in [("Team",old(directory,'fresh2_precision','team')),
                       ("Refined",old(directory,'fresh3_ablation','refined')),
                       ("D006",recent(rows))]:
        assert len(panel)==(6 if name=='D006' else 12)
        counts={}
        for k in ('raw','clean'):
            counts[k]=dict(sums=[sum(r[k]['cells'][i] for r in panel) for i in range(4)],
                           exclusive=[r['key'] for r in panel if r[k]['unique_joint']],
                           positive=[r['key'] for r in panel if r[k]['mixed']>0],
                           negative=[r['key'] for r in panel if r[k]['mixed']<0])
        out['panels'][name]=dict(roots=len({r['root'] for r in panel}),counts=counts,rows=panel)
    return out


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Keep Python assertions enabled")
    p=argparse.ArgumentParser()
    p.add_argument('--evidence',type=Path)
    print(json.dumps(run(p.parse_args().evidence),indent=1,ensure_ascii=False))


