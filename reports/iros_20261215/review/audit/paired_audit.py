"""Read the published P6 trials from a local Git object database. No simulation.

python -B paired_audit.py path/to/checkout-or-bare-repo > paired_audit.json
Requires Git, NumPy, and the pinned evidence commit, including its data blobs.
"""
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from math import comb
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

COMMIT = "a5f0952e902685eb34f3a678d927ac465cc48936"
REPORTS = "reports/iros_20261215"
DT = 0.002
# Piper H joint ranges in rad, sim/scenes/assembly_preview.xml SHA256
# 8bad8d66283f9b450822a2ff5edf61fe4c4d167aea08d3f2970fdd10d04ec1af
LOW = np.array([-2.6179938, 0., -2.9670597, -2.3561944, -1.5620696, -2.9670597])
HIGH = np.array([2.6179938, 3.1415926, 0., 2.3561944, 1.5620696, 2.9670597])


def read(path):
    proc.stdin.write(f"{COMMIT}:{path}\n".encode())
    proc.stdin.flush()
    line = proc.stdout.readline().split()
    if len(line) != 3 or line[1] != b'blob':
        raise ValueError(f"Missing local evidence blob at {COMMIT}:{path}")
    b = proc.stdout.read(int(line[2]))
    assert proc.stdout.read(1) == b'\n'
    return b


def arrays(path, keys, sha):
    with np.load(BytesIO(read(path)), allow_pickle=False) as f:
        values = [f[k] for k in keys]
    assert sha256(b''.join(v.tobytes() for v in values)).hexdigest() == sha
    return values[-1]


def first(deg, threshold):
    ix = np.flatnonzero(deg >= threshold)
    return round(int(ix[0])*DT, 3) if len(ix) else None


def exact(a, b):
    """Two-sided conditional binomial test. Discard tied pairs."""
    n = a+b
    return min(1., 2*sum(comb(n, k) for k in range(min(a,b)+1))/2**n)


def describe(rows):
    x = np.asarray(rows)
    plus, minus = int(sum(x > 0)), int(sum(x < 0))
    return dict(n=len(x), positive=plus, negative=minus, median=float(np.median(x)),
                min=float(min(x)), max=float(max(x)), p_sign_exploratory=exact(plus, minus))


def measure(r, paths):
    d = arrays(paths[0], ['x', 'door'], r['trace_sha'])[:r['open_steps']]
    assert np.array_equal(d[:, 0], np.arange(r['open_steps']))
    t = np.degrees(d[:, 1])
    out = dict(id=r['id'], pass_full=int(r['pass_strict']),
               pass_both=int(r['pass_strict'] and r['open_steps']==r['both_steps']),
               t_open=round(len(d)*DT, 3), max_deg=float(t.max()), final_deg=r['door_deg'],
               peak_open_N=float(d[:,3].max()), peak_net_N=r['peak_N'], gap_mm=r['tcp_mm'],
               pulses=r.get('refresh_count',0), score_X_N=r['observed_X_N'],
               slip_mm_s=1000*r['slip_wheel_xy_z_peak'][0])
    for a in [30,35,40,45,55,58,59.55]:
        out[f't{a}'] = first(t, a)
    for start, end in [(35,40), (30,45), (58,59.55)]:
        if out[f't{end}'] is not None:
            out[f'sec_{start}_{end}'] = round(out[f't{end}']-out[f't{start}'], 3)
    y = arrays(paths[1], ['sample'], r['physical_sha'])
    op = y[y[:,65]>0].astype(float)
    deg = np.degrees(op[:,32])
    assert np.allclose(t[op[:,0].astype(int)-r['opening']], deg, atol=1.e-5, rtol=0.)
    q = op[:,24:30]
    margin = np.degrees(np.minimum(q-LOW, HIGH-q))
    out['arm_min_deg'] = float(margin.min())
    out['limiting_joint'] = 1+int(np.argmin(margin)%6)
    mid = (deg >= 35) & (deg < 40)
    if np.any(mid):
        out['arm_min_35_40_deg'] = float(margin[mid].min())
    if 'contact_trace_sha' in r:
        a = arrays(f"{REPORTS}/high/contacts/{r['id']}.npz", ['sample'], r['contact_trace_sha'])
        assert np.array_equal(a[:,0],d[:,0])
        assert np.allclose(a[:,8],t,atol=1.e-5,rtol=0.)
        miss = np.flatnonzero(a[:,7]==0)
        assert len(miss)==len(a)-r['both_steps']
        assert np.array_equal(a[:,7], (a[:,5]>.01) & (a[:,6]>.01))
        pulses = np.diff((a[:,2]>0).astype(int))
        onset = np.flatnonzero(pulses==1)  # last zero, before positive depth
        end = np.flatnonzero(pulses==-1)+1  # first zero after positive depth
        assert len(onset)==out['pulses']
        if len(end):
            out['last_zero_s'] = round(float(end[-1]*DT), 3)
            out['z_at_last_zero_mm'] = float(a[end[-1],1])
            out['end_s_z_mm_fingers_N'] = [round(int(a[-1,0])*DT,3), *map(float,a[-1,[1,5,6]])]
        out['missing'] = len(miss)
        if len(miss):
            dt = (miss-onset[np.searchsorted(onset,miss)-1])*DT
            out['drop'] = dict(steps=miss.tolist(), min_deg=float(t[miss].min()),
                max_deg=float(t[miss].max()), after_pulse_s=[float(dt.min()),float(dt.max())],
                f1_zero=int(sum(a[miss,5]==0)), f2_min_N=float(a[miss,6].min()),
                all_isolated=bool(np.all(np.diff(miss)>1)),
                peak_coincides=bool(np.argmax(d[:,3]) in miss),
                overlap=int(sum((a[miss,2]>.05)&(a[miss,4]>.05))))
    return out


def compare(A, B, n):
    pairs = [(f'{A}-pull60-{i}-both-quiet-p6',f'{B}-pull60-{i}-both-quiet-p6') for i in range(n,n+12)]
    assert len({records[a]['prefix'] for a,b in pairs})==len(pairs)
    for a,b in pairs:
        ra, rb = records[a],records[b]
        for k in ('prefix','initial','opening','task','profile'):
            assert ra[k]==rb[k]
        assert ra['case']['env']==rb['case']['env']
        edits = dict(balance=.4) if n==501 else dict(wheels=True,posture=True)
        assert dict(ra['case'],group=B,**edits)==rb['case']
    out = {'A':A,'B':B}
    for key in ['pass_full','pass_both']:
        gain = [records[b]['env'] for a,b in pairs if metrics[b][key]>metrics[a][key]]
        loss = [records[b]['env'] for a,b in pairs if metrics[b][key]<metrics[a][key]]
        out[key] = dict(A=sum(metrics[a][key] for a,b in pairs),B=sum(metrics[b][key] for a,b in pairs),
                        gain=gain,loss=loss,p_exact=exact(len(gain),len(loss)))
    shared = [(metrics[a],metrics[b]) for a,b in pairs if metrics[a]['pass_full'] and metrics[b]['pass_full']]
    keys = ['t_open','sec_35_40','sec_30_45','sec_58_59.55','arm_min_deg','arm_min_35_40_deg',
            'peak_net_N','peak_open_N','gap_mm','slip_mm_s','pulses']
    out['both_succeeded_B_minus_A'] = {k:describe([round(b[k]-a[k],9) for a,b in shared]) for k in keys}
    out['common_stage_B_minus_A'] = {}
    for key in ['sec_35_40','t58','arm_min_35_40_deg']:
        out['common_stage_B_minus_A'][key] = describe([round(metrics[b][key]-metrics[a][key],9)
              for a,b in pairs if metrics[b].get(key) is not None and metrics[a].get(key) is not None])
    return out


def summary():
    sizes = {}
    for name in ['pull90','high']:
        root = f'{REPORTS}/{name}'
        index = json.loads(read(root+'/index.json'))['rows']
        for k,passed,failure,steps,obs,poses in index:
            r = json.loads(read(root+'/receipts/'+k+'.json'))
            assert [r['id'],r['pass_strict'],r['failure'],r['steps']]==[k,passed,failure,steps]
            assert k not in records
            assert r['prefix'] and r['digest']
            assert r['pass_strict']==(r['pass_p6'] and r['arm_min_rad']>=0)
            assert r['profile']=='quiet' and r['applied_peak_Nm']==0
            records[k] = r
            if 'contact_trace_sha' in r or r['group'] in ('armcontrol','final','armhigh','frozenhigh'):
                metrics[k] = measure(r,[obs,poses])
        sizes[name]=len(index)
    stats = [compare('armcontrol','final',201),compare('armhigh','frozenhigh',401),
             compare('simultaneous','coordinated',501)]
    contact = [x for x in metrics.values() if 'missing' in x]
    bad = [x['drop'] for x in contact if x['missing']]
    counts = dict(runs=len(contact),with_loss=len(bad),
                  lost_samples=sum(len(x['steps']) for x in bad),
                  finger1_zero=sum(x['f1_zero'] for x in bad), min_finger2_N=min(x['f2_min_N'] for x in bad),
                  at_open_peak=sum(x['peak_coincides'] for x in bad),
                  all_isolated=all(x['all_isolated'] for x in bad),
                  simultaneous_return_press=sum(x['overlap'] for x in bad),
                  angles_deg=[min(x['min_deg'] for x in bad),max(x['max_deg'] for x in bad)],
                  after_trigger_s=[min(x['after_pulse_s'][0] for x in bad),max(x['after_pulse_s'][1] for x in bad)])
    prefixes = Counter(r['prefix'] for r in records.values())
    most = [dict(count=count, runs=sorted({r['task']+'-'+str(r['env']) for r in records.values()
                                      if r['prefix']==p})) for p,count in prefixes.most_common(3)]
    return dict(commit=COMMIT, runs=sizes, unique_digests=len({r['digest'] for r in records.values()}),
                unique_prefixes=len({r['prefix'] for r in records.values()}),
                total_steps=sum(r['steps'] for r in records.values()),
                most_used=most, variants_per_prefix=sorted(prefixes.values(),reverse=True),
                pairs=stats,dense=counts,samples=metrics)


if __name__ == '__main__':
    assert __debug__, 'Enable assertions to check evidence integrity.'
    records,metrics = {},{}
    path = Path(sys.argv[1])
    env = dict(os.environ,GIT_NO_LAZY_FETCH='1',GIT_ALLOW_PROTOCOL='',GIT_TERMINAL_PROMPT='0')
    with subprocess.Popen(['git','-C',str(path),'cat-file','--batch'], env=env,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        result = summary()
    print(json.dumps(result,indent=1,allow_nan=False))
