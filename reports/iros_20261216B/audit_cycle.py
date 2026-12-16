"""Cross-check live receipts, commit-ready phase summaries and one final marker."""
import os,sys,collections,json,math,time,datetime,fcntl,subprocess as sub
from pathlib import Path as P
from preflight import read,verified,key,sha
from capture_close import sync
from statistics import median
R=P.cwd()
D=R/'delivery'
def store(path,data):
    path=P(path);q=path.with_suffix('.part')
    q.write_bytes((json.dumps(data,indent=1,ensure_ascii=False,allow_nan=False)+'\n').encode())
    q.replace(path)
def call(name,*a):
    sub.run([sys.executable,'-uB','src/'+name+'.py',*a],check=True)
def summaries():
    n=0;steps=0;parts={};done=set()
    for spec in sorted(D.glob('*.plan.json')):
        p=read(spec)
        phase=p['stage']
        assert p['build']==sha(json.dumps(p['sources'],sort_keys=True).encode())
        for k,v in p['sources'].items():assert sha(P(k).read_bytes())==v
        valid=0;good=0;skip=0
        for c in p['jobs']:
            k=key(c)
            assert k not in done
            done.add(k)
            path=R/'receipts'/(k+'.json')
            if path.exists():
                r=read(path)
                assert r['case']==c and r['id']==k and r['build']==p['build']
                assert r['pass_strict']==(r['pass_p6'] and r['arm_min_rad']>=0)
                n+=1;valid+=1;steps+=r['steps'];good+=int(r['pass_strict'])
        marker=D/(phase+'.verified.json')
        settled=marker.exists() and read(marker)['count']==valid==len(p['jobs'])
        parts[phase]=dict(planned=len(p['jobs']),received=valid,settled=settled,full=good)
    return dict(n=n,steps=steps,phases=parts)
def finish(info):
    assert info['n']==882 and all(v['settled']for v in info['phases'].values())
    assert len(list(P('receipts').glob('*.json')))==882
    assert read('analysis.json')['complete'] and read('extra/hand_report.json')['complete']
    ct=0
    for p in sorted(P('receipts').glob('*.json')):
        r=read(p);verified(R,r)
        if 'decision_sha' in r:
            assert sha((R/'decisions'/(r['id']+'.npz')).read_bytes())==r['decision_sha']
            ct+=1
    assert ct==780 and read(D/'second.done.json')['count']==96 and read(D/'program.done.json')['verified']==684
    info.update(decisions=ct,training=0,arrays=3*info['n'],at=datetime.datetime.now().isoformat(timespec='seconds'))
    store(D/'verified-open.json',info)
def main():
    last=0;last_close=-1
    while True:
        current=len(list(D.glob('*.verified.json')))+len(list(D.glob('*.done.json')))
        close=sync()
        complete=(D/'program.done.json').exists() and (D/'second.done.json').exists()
        if current!=last or close!=last_close or (complete and not (D/'verified-open.json').exists()):
            info=summaries()
            print(datetime.datetime.now().isoformat(timespec='seconds'),info['n'],close,flush=True)
            if current!=last or complete:
                call('new_audit',*(['--verify'] if complete else []))
                call('hand_audit',*(['--require-complete'] if complete else []))
                store('extra/waves.json',info)
            if P('src/dashboard.py').exists():
                call('dashboard')
            if complete and not (D/'verified-open.json').exists():finish(info)
            last=current;last_close=close
        if (D/'verified-open.json').exists() and (D/'close.checked.json').exists():
            meta=read(D/'verified-open.json')
            meta['closing']=read(D/'close.checked.json')
            if P('src/dashboard.py').exists():call('dashboard')
            store(D/'closed.json',meta)
            return
        time.sleep(20)
if __name__=='__main__':
    with P('auditor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
