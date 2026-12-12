"""IROS-D001 separate diagnostic, four paired frame-zero runs per root.

source env_cpu.sh first. Use --plan-only before dispatch. No automatic replay
of a previously issued job with a missing or inconsistent result.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
import fcntl
import hashlib
import os
from pathlib import Path
import time
import traceback
import numpy as np
from learn import T, c, rt, now, put, read, seal
from contact_probe import n, vn, rev, mj
from native_jobs import fresh, fingerprint, trace, ceiling
from sup_core import Adapter, visible, revoked, VARIANTS
from learning.multimodal.judge import PHASES

SRC = Path(__file__).resolve().parent
EST = 'vis-geometric-1901-40960'
STREAM = 'sup-dev-early-v2'
TASKS = ['pull15', 'pull25', 'push15', 'push25']


def prepare(count):
    assert __debug__ and os.environ['CUDA_VISIBLE_DEVICES'] == ''
    assert os.environ['MUJOCO_GL'] == os.environ['PYOPENGL_PLATFORM'] == 'osmesa'
    assert os.environ['LP_NUM_THREADS'] == '1' and len(PHASES) == 12
    assert rt.source() == 'c1d3351b59ea55b14e01d37d569c40f1f4812d3fbbcf39da977ed39015b45dcd'
    d = read(SRC/'D001.json')
    assert d['source_commit'] == rev and d['decision_id'] == 'IROS-D001'
    assert rt.sha(SRC/'handoff_supervisor.py') == d['baseline_files_sha256']['handoff_supervisor.py']
    lock = read(rt.OLD9/'lock.json')
    assert rt.sha(c.E0) == lock['e0']
    assert rt.sha(rt.OLD9/'A/kinematic.json') == lock['kinematic']
    models = {k:rt.sha(rt.OLD9/f'B/native-models/{k}.mjb') for k in ('pull','push')}
    assert all(lock['models'][k]==v for k,v in models.items())
    record, job = rt.row(EST), read(rt.path(EST)/'job.json')
    weight = rt.sha(rt.locked(EST,'deploy.pt'))
    assert (record['actor_sha']==weight and record['reloaded'] and
            record['code']==job['code']==rt.source() and record['id']==job['identity']
            and job['kind']=='visual_fit' and job['method']=='geometric' and job['seed']==1901)
    _, pkg = vn.load_model(rt.locked(EST,'deploy.pt'))
    assert pkg['seed']==1901 and pkg['updates']==40960 and pkg['method']=='geometric'
    templates = []
    for i in range(4):
        folder = vn.sensors.OLD/f'B/full/{i:04}/episode'
        templates.append({k:rt.sha(folder/k) for k in ('high9_applied.npy','judge_phase.npy')})
    from geo_rz import known
    other = set(known()) | {fingerprint(x) for x in read(T/'geo1/plan.json')['scenes'].values()}
    for root in ['native1','mech']:
        p = T/root/'plan.json'
        if p.exists():
            scenes = read(p).get('scenes',{})
            for s in scenes.values() if isinstance(scenes,dict) else scenes:
                if isinstance(s,dict) and 'perturbation' in s:
                    other.add(fingerprint(s))
    roots = list(fresh(STREAM, {'pilot':count}, others=other).values())
    assert [s['side']+str(s['goal']) for s in roots] == TASKS*(count//4)
    files = ['sup_core.py','sup_early.py','sup_test.py','handoff_supervisor.py',
             'D001.json','env_cpu.sh','contact_probe.py','learn.py','native_jobs.py']
    return dict(version='IROS-D001-sup-early-v2', base=rev, mm10=rt.source(), mujoco=mj.__version__,
                src={k:rt.sha(SRC/k) for k in files}, models=models, e0=lock['e0'],
                estimator=EST, estimator_sha=weight, templates=templates,
                tasks=TASKS, scenes=roots, variants=list(VARIANTS), count=count,
                input='MM10 geometric wrist RGBD servo, synthetic 128x128 at 10Hz, 0 delay, odometry and applied feedback',
                scope='Early fault pilot, separate from natural triggers and F3/F4. One post-filter +22 mm body-x station perturbation, one tick at 155 ticks after first permit. Conditioning uses only controller state. No labels. No sensor change otherwise.',
                proxy='encoder jaw/tracking plus visual FK distance. No force or calibrated load classifier.',
                travel='last pre-reach applied arm target, not home. One retry, station offset -6mm longitudinal.',
                hardware=False, oracle=False, training=False, initial='frame0', bound=9702,
                thresholds=dict(events=12, tcp_m=.005, net_grip_N=6, dt_s=.002))


def vanilla(nav, public, e, ok):
    """Run the frozen controller exactly once, with the already sampled estimate."""
    assert 'estimate' not in vars(nav)
    nav.estimate = lambda _: (e, ok)
    try:
        return nav.control(public)[0]
    finally:
        del nav.estimate


def one(folder, i, variant, plan, estimator_factory=None):
    start = time.monotonic()
    draw = plan['scenes'][i]
    spec = dict(i=i, group='servo', estimator=EST, oracle=False)
    w = n.World(rt.OLD9, draw)
    nav = None
    cost, signals, sensor, starts, triggers = Counter(), [], [], [], []
    try:
        n.enable(w,.003)
        assert (w.cfg['grasp_error_m']==.005 and w.cfg['grip_net_force_limit_n']==6
                and w.m.opt.timestep==.002 and not w.tick and not w.j.steps)
        nav = vn.Feedback(w, spec)
        refine = estimator_factory() if estimator_factory else None
        score = mj.MjData(w.m)
        coverage = []
        mp = w.writer.mapping
        assert nav.obs.nav.extra is None and np.argmax(nav.tag)==i%4
        adapter = Adapter(variant, mp.offset, mp.scale, nav.obs.nav.coefs,
                          lambda arm: nav.wrist.pose(arm)[0])
        observe = w.j.observe
        def meter(*a,**kw):
            z = observe(*a,**kw)
            m = w.j.last
            signals.append([m['net_door_n'], m['tcp_handle_m'], m['station_error_m'],
                            m['heading_error_deg'], m['jaw_m'], m['base_speed_m_s'],
                            float(z.supported.all()), float(z.force_norm_sum), m['both']])
            return z
        w.j.observe = meter
        o = w.observe()
        arr = w.writer.arrays
        images = hashlib.sha256()
        frames, resume_next = 0, False
        injected = None
        while not o['done']:
            k = w.tick
            assert k < plan['bound']
            public = visible(o)
            if public['image'] is not None:
                assert k==frames*5
                frames += 1
                if not triggers:
                    for array in public['image']:
                        images.update(array.tobytes())
            e, ok = nav.estimate(public)
            if refine is not None:
                e, ok = refine(public, e.copy(), bool(ok))
                assert np.shape(e)==(8,) and np.isfinite(e).all()
                ok = bool(ok)
            if starts and k-starts[0] == 155 and not triggers and nav.obs.armed:
                e=e.copy(); e[0]+=.022; injected=k
            applied = arr['high9_applied'][-1] if k else None
            s = adapter.read(k,public,e,ok,nav.uncertainty,applied)
            a = nav.obs
            before = bool(a.armed)
            phase = nav.phases[min(a.cursor,len(nav.phases)-1)]
            hit = (not adapter.recovery and not adapter.locked and revoked(before, phase, e, ok))
            if hit:
                triggers.append(k)
                if variant!='raw':
                    adapter.start(s)
            controlled = adapter.recovery or adapter.locked
            if controlled:
                cmd = np.array(adapter.branch(s))
                if not adapter.recovery and adapter.resumed and not adapter.locked:
                    resume_next = True
                    a.cursor, nav.near = a.switch, 0
                if hit:
                    assert np.array_equal(cmd, np.r_[0.,0.,applied[2:]])
            else:
                old_count = nav.revoked
                cmd = vanilla(nav, public, e, ok)
                assert nav.revoked-old_count == int(hit)
                if resume_next:
                    # Never send a jump if the travel posture cannot join the reference.
                    if (max(abs(cmd[2:8]-applied[2:8])) > .025 or
                            abs(cmd[8]-applied[8]) > .02 or
                            not s.free or not s.tracking or not s.valid):
                        adapter.locked = True
                        adapter.log(k,'resume_discontinuity_or_unverified')
                        cmd = np.r_[0.,0.,applied[2:]]
                    else:
                        adapter.log(k,'retry_started')
                    resume_next = False
                if a.armed and not before:
                    starts.append(k)
                    adapter.arm_start(applied)
            cmd = np.clip(cmd, -n.SCALE,n.SCALE)
            if public['image'] is not None:
                # Independent post-command scoring scratch, never fed to navigation.
                score.qpos[:] = w.d.qpos
                score.qvel[:] = w.d.qvel
                mj.mj_forward(w.m,score)
                _, depth, mask = public['image']
                vis = vn.coverage(w.m,score,draw['side'],w.j.handle,depth,mask)
                truth = o['oracle']
                coverage.append([k, int(vis['center_visible']), int(vis['verified_sample_count']),
                                 float(mask.mean()), *truth[:4], *truth[6:9]])
            sensor.append([k, s.stamp if s.stamp is not None else -1, ok, *e, nav.uncertainty,
                           s.tcp, s.jaw, s.speed, s.gyro, s.free, s.tracking,
                           int(adapter.h.state.value) if controlled else 0, adapter.locked])
            o = n.record_step(w,o,cmd,'student',cost)
            if a.armed and not controlled:
                adapter.armed_step(arr['high9_applied'][-1])
            if w.tick%100==0:
                put(folder/'progress.json',dict(at=now(),pid=os.getpid(),steps=w.j.steps,
                     decisions=w.tick,frames=frames,triggers=triggers,locked=adapter.locked))
        steps, paid = w.j.steps, w.tick
        assert steps==len(signals)==cost['steps'] and paid==cost['paid']==len(sensor)
        assert w.j.failure or w.j.passed
        wave, x = np.asarray(signals), np.asarray(sensor)
        q,v,u = (np.asarray(arr[k]) for k in ('qpos','qvel','high9_applied'))
        req = np.asarray(arr['high9_requested'])
        assert len(q)==len(v)==paid+1 and len(u)==len(req)==paid
        k = triggers[0] if triggers else paid
        prefix = hashlib.sha256()
        for a0 in (q[:k+1],v[:k+1],req[:k],u[:k],wave[:10*k],x[:k+1,:18]):
            prefix.update(a0.tobytes())
        prefix.update(images.digest())
        cov = np.asarray(coverage)
        assert len(cov)==frames
        trace(folder, qpos=q,qvel=v,requested=req,applied=u,wave=wave,sensor=x,score_only=cov)
        entry = dict(first_armed=starts[0] if starts else None, authorizations=starts,
                     early=bool(starts and (len(w.j.events)<2 or w.j.events[1]['end_step']>starts[0]*10)),
                     first_trigger=triggers[0] if triggers else None, triggers=triggers)
        if triggers:
            after = wave[k*10:k*10+250]
            entry.update(first_arm_jump=float(max(abs(u[k,2:8]-u[k-1,2:8]))),
                         trigger_base=u[k,:2], first500_peak_N=float(after[:,0].max()),
                         first500_samples=len(after), first500_min_support=bool(after[:,6].all()),
                         trigger_in_zone=bool(after[0,2]<=.02 and after[0,3]<=2),
                         failed_500ms=bool(w.j.failure and steps-k*10<=250),
                         failed_2s=bool(w.j.failure and steps-k*10<=1000))
        flags = {t['reason'] for t in adapter.events}
        return dict(i=i,variant=variant,injected=injected,task=draw['side']+str(draw['goal']),root=fingerprint(draw),
                    scene=draw['id'],prefix=prefix.hexdigest(),elapsed=time.monotonic()-start,
                    frames=frames,steps=steps,decisions=paid,events=w.j.i,full=bool(w.j.passed),
                    failure=(w.j.failure or {}).get('reason'), first_failure=w.j.failure,
                    event_log=w.j.events, peak_N=w.j.peak_force, **entry,
                    free_proxy_on_contact_ticks=int(np.sum((x[:,16]>0)&
                         (wave[::10,7] > w.cfg['contact_threshold_n']))),
                    branch_log=adapter.events,locked=adapter.locked,
                    retract='approved_return_step' in flags, cleared='clear_and_detached' in flags,
                    reselected='new_plan' in flags, navigated='approved_approach' in flags,
                    accepted='station_accepted' in flags, retry='retry_started' in flags,
                    visibility_bins=np.bincount(cov[:,2].astype(int),minlength=6).tolist(),
                    hardware=False,oracle=False,estimator=EST if refine is None else plan['refiner'],
                    scope='unvalidated recovery proxy')
    finally:
        if nav is not None:
            nav.close()
        w.close()


def summary(rows, count):
    totals = {}
    for v in VARIANTS:
        arm = [r for r in rows if r['variant']==v]
        totals[v] = dict(n=len(arm),planned=count,full=sum(r['full'] for r in arm),
                         trigger=sum(bool(r['triggers']) for r in arm),
                         no_trigger=sum(not r['triggers'] for r in arm),
                         no_permission=sum(not r['authorizations'] for r in arm),
                         recovered=sum(r['full'] and bool(r['triggers']) for r in arm),
                         **{k:sum(r[k] for r in arm) for k in ('locked','cleared','reselected','retry')})
    groups = {}
    for row in rows:
        g = groups.setdefault(row['i'],{})
        assert row['variant'] not in g
        g[row['variant']] = row
        assert len({(r['root'],r['prefix'],r['first_trigger']) for r in g.values()})==1, 'prefix mismatch'
    return dict(arms=totals,paired_roots=sum(len(g)==4 for g in groups.values()),
                done=len(rows),planned=count*4,steps=sum(r['steps'] for r in rows),
                decisions=sum(r['decisions'] for r in rows),frames=sum(r['frames'] for r in rows),
                full=sum(r['full'] for r in rows),denominator=len(rows))


def worker(d,i,variant,plan,digest):
    put(d/'worker.json',dict(at=now(),pid=os.getpid()))
    try:
        r = one(d,i,variant,plan)
        r.update(plan=digest,pid=os.getpid(),key=d.name,at=now(),trace=rt.sha(d/'trace.npz'))
        put(d/'result.json',r)
        return r
    except BaseException:
        put(d/'error.json',dict(at=now(),pid=os.getpid(),error=traceback.format_exc()))
        raise


def main(args):
    folder = args.out.resolve()
    assert folder.parent==T.resolve() and folder.name.startswith('sup')
    assert args.count in (4,8,12,16) and (args.index is None or 0<=args.index<args.count)
    folder.mkdir(exist_ok=True)
    with open(folder/'writer.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        plan = prepare(args.count)
        seal(folder/'plan.json',plan)
        digest = rt.sha(folder/'plan.json')
        print('validated', digest, args.count, flush=True)
        if args.plan_only:
            return
        rows, done = [], set()
        def status(state,**extra):
            stamp = dict(at=now(),pid=os.getpid(),plan=digest,state=state,**summary(rows,args.count),**extra)
            put(folder/'state.json',stamp)
            print(state,len(rows),stamp['steps'],stamp['paired_roots'],extra,flush=True)
        try:
            for issued in sorted(folder.glob('*/issued.json')):
                d = issued.parent
                assert read(issued)['plan']==digest and (d/'result.json').exists(), ('unresolved',d)
                r = read(d/'result.json')
                assert r['plan']==digest and r['key']==d.name and rt.sha(d/'trace.npz')==r['trace']
                rows.append(r)
                done.add(d.name)
            status('started')
            with ProcessPoolExecutor(args.workers,mp_context=get_context('fork')) as pool:
                for i in range(args.count):
                    if args.index not in (None,i):
                        continue
                    wait = [v for v in VARIANTS if args.variant in (None,v) and f'{i:03}-{v}' not in done]
                    busy = {}
                    while wait or busy:
                        while wait and len(busy)<ceiling(args.workers):
                            variant = wait.pop(0)
                            key = f'{i:03}-{variant}'
                            d = folder/key
                            d.mkdir()
                            put(d/'issued.json',dict(at=now(),plan=digest,pid=os.getpid(),key=key))
                            busy[pool.submit(worker,d,i,variant,plan,digest)] = key
                            status('running',active=list(busy.values()))
                        f = next(as_completed(busy))
                        key = busy.pop(f)
                        rows.append(f.result())
                        status('settled',last=key,active=list(busy.values()))
            status('complete' if len(rows)==args.count*4 else 'partial')
        except BaseException:
            put(folder/'error.json',dict(at=now(),plan=digest,error=traceback.format_exc()))
            raise


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=T/'sup2')
    parser.add_argument('--count',type=int,default=4)
    parser.add_argument('--index',type=int)
    parser.add_argument('--workers',type=int,choices=range(1,5),default=1)
    parser.add_argument('--variant',choices=VARIANTS)
    parser.add_argument('--plan-only',action='store_true')
    main(parser.parse_args())
