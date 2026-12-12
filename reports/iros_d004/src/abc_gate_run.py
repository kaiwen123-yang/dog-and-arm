"""D004 read-only re-score, fixed candidate selection and conditional-pair report."""
from collections import Counter
from unittest.mock import patch

from compare import sha, read, raw, same
import candidate_gate as gate
import abc_check as check
from abc_run import R, SRC, JOBS, ARMS, K, LOADS, st, baseline, inputs


def authenticated(name):
    d = JOBS / name
    receipt = read(R / 'receipts' / (name+'.json'))
    assert receipt['issued_sha'] == sha(d / 'issued.json')
    assert receipt['result_sha'] == sha(d / 'result.json')
    issued = read(d / 'issued.json')
    row = read(d / 'result.json')
    assert issued['decision'] == row['decision_sha'] == sha(SRC / 'decision.json')
    assert issued['source']['abc_run.py'] == sha(SRC / 'abc_run.py')
    if name.startswith('abc_fresh_'):
        assert issued['source']['abc_fresh_run.py'] == sha(SRC / 'abc_fresh_run.py')
        assert str(SRC / 'abc_fresh_run.py') in issued['command']
        inactive = name.endswith('_selected') and row['task']=='push15'
        assert row['detail'].get('inactive_push15',False) == inactive
    assert row['audit_sha'] == sha(SRC / 'abc_check.py')
    plan, parent = inputs(name)
    assert plan == read(d / 'abc_plan.json')
    native = read(d / 'native.json')
    assert all(row[k] == v for k,v in native.items())
    actual = check.verify(d, parent)
    assert actual == row['audit']
    return dict(actual,key=name,result_sha=receipt['result_sha'],failure=row['failure'])


def fresh_scenes():
    # Exclude all earlier physical sources and all currently registered domain roots.
    from domain_run import split_roots
    roots, _, _ = split_roots(SRC/'domain_design.csv')
    old = set(st.known()) | {st.fingerprint(v) for v in roots.values()}
    for key in ('geo1','geo2','sup2'):
        group = read(st.T/key/'plan.json')['scenes']
        old.update(map(st.fingerprint,group.values() if isinstance(group,dict) else group))
    for root in (st.V,st.W):
        for path in root.glob('*/scenes.json'):
            old.update(map(st.fingerprint,read(path).values()))
    scenes = list(st.fresh('d004-abc-fresh',{'dev':8},old).values())
    fingerprints = {st.fingerprint(x) for x in scenes}
    assert len(fingerprints)==8 and not fingerprints.intersection(old)
    assert Counter(x['side']+str(x['goal']) for x in scenes) == dict(pull15=2,pull25=2,push15=2,push25=2)
    return scenes


def summary(rr):
    return dict(n=len(rr), roots=len({r['root'] for r in rr}),
                E12=sum(r['full'] for r in rr), K_E12=sum(r['K_full'] for r in rr),
                gains=sum(r['full'] and not r['K_full'] for r in rr),
                losses=sum(r['K_full'] and not r['full'] for r in rr),
                early=sum(r['early'] for r in rr),
                new_adverse=sum(bool(set(r['violations'])-set(r['K_violations'])) or
                                (r['early'] and not r['K_early']) for r in rr),
                changed=sum(r['changed_applied'] for r in rr),
                first_failures=dict(Counter(v for r in rr for v in r['violations'])),
                reached={str(i):sum(r['E']>=i for r in rr) for i in (4,5,6,7,12)})


def edges(index):
    # Isolate switch-specific authority within compound arms. If the actor has
    # already failed before its nominal intervention, this stays a no-change pair.
    _,_,parent = baseline(index)
    arrays = {'':raw(parent)}
    for arm in ARMS:
        arrays[arm] = raw(JOBS / ('abc_%02d_%s' % (index,arm)))
    out = []
    for arm in ARMS:
        for switch in arm:
            off = arm.replace(switch,'')
            a,b = arrays[arm],arrays[off]
            n = min(len(a['applied']),len(b['applied']))
            delta = a['applied'][:n]-b['applied'][:n]
            first = check.first((delta!=0).any(axis=1))
            stop = first if first is not None else n
            for key,num in [('qpos',stop+1),('qvel',stop+1),('sensor',stop+1),('signals',stop*10)]:
                assert same(a[key][:num],b[key][:num]),(arm,off,index,key,first)
            template = check.first(a['control'][:,3]==4)
            if first is not None:
                assert template is not None and first >= template
                assert (delta[first,2:8]!=0).any()
            out.append(dict(index=index,switch=switch,off=off or 'K',on=arm,
                            tick=first,after_start_ms=None if first is None else 20*(first-template),
                            first_abs_delta=None if first is None else float(abs(delta[first,2:8]).max())))
    return out


def screen(d):
    assert sha(SRC/'candidate_gate.py')=='349f495f6b125418629fe3c0a7f59f36b21ef98b0aea596f29c3cce0ab114944'
    assert sha(SRC/'d002.json')==sha(st.V/'verified.json')
    assert gate.CONTROL == ARMS
    rows, contrasts = [], []
    for i in range(12):
        rows.extend(authenticated('abc_%02d_%s'%(i,a)) for a in ARMS)
        contrasts.extend(edges(i))
        st.put(d/'progress.json',dict(rows=len(rows),physics_steps=0,training_updates=0))
    assert len(rows)==84 and len(contrasts)==144
    # Keep the original score logic. Supply the SHA-checked table through
    # the same dictionary interface as the workstation-only frozen() loader.
    frozen = {(r['root'],r['task'],r['load']):r for r in K}
    assert len(frozen)==12 and sum(r['full'] for r in K)==6
    with patch.object(gate,'frozen',lambda:frozen):
        selected = gate.select(rows, paused=False)
    assert selected['decision'] in ('conditional_panel','no_candidate')
    by_arm = {a:summary([r for r in rows if r['arm']==a]) for a in ARMS}
    for arm, score in selected['scores'].items():
        agg = by_arm[arm]
        assert (agg['gains'],agg['losses'],agg['new_adverse'],agg['changed']) == (
            score['saved'],score['lost'],score['new_adverse'],score['changed'])
    return dict(selected=selected['selected'],decision=selected['decision'],scores=selected['scores'],
                summary=by_arm,rows=rows,contrasts=contrasts,scenes=fresh_scenes() if selected['selected'] else [],
                conditions=12,independent_roots=4,source=sha(SRC/'candidate_gate.py'),
                comparison='development screen vs previously counted K; 84 attempts, not independent trials')


def evaluate(name,d):
    if name=='abc_gate':
        return screen(d)
    assert name=='abc_report'
    prior = JOBS/'abc_gate/result.json'
    assert sha(prior)==read(R/'receipts/abc_gate.json')['result_sha']
    g = read(prior)
    assert g['selected'] in ARMS
    rows = []
    for i in range(24):
        ref = authenticated('abc_fresh_%02d_K'%i)
        row = authenticated('abc_fresh_%02d_selected'%i)
        assert ref['trace']==row['K_trace'] and row['arm']==g['selected']
        assert row['root']==ref['root'] and row['load']==ref['load']==LOADS[i%3]
        assert row['K_full']==ref['full'] and row['K_violations']==ref['violations']
        if ref['task'].startswith('push'):
            assert not row['changed_applied'] and row['full']==ref['full']
            kdir = JOBS / ref['key']
            sdir = JOBS / row['key']
            kv, sv = raw(kdir),raw(sdir)
            for k in ('drive_2ms','applied','control','signals','exposure','sensor','qpos','qvel','image_sha'):
                assert same(kv[k],sv[k]),(i,k)
        rows.append(row)
    assert len(set(v['root'] for v in rows))==8
    return dict(selected=g['selected'], parent=sha(prior), summary=summary(rows),rows=rows,
                by_task={t:summary([v for v in rows if v['task']==t]) for t in ('pull15','pull25','push15','push25')},
                by_load={t:summary([v for v in rows if v['load']==t]) for t in LOADS},
                comparison='development only; 24 pairs on eight fresh roots. Push is a no-intervention control.')
