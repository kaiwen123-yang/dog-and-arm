"""D54 CPU physics. Start only in the dedicated run directory. No training."""
import os,sys,time,shutil,json,random,fcntl,hashlib,multiprocessing as mp,datetime
from pathlib import Path as P
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
from preflight import read,sha,digest,key,verified
import pool54 as pool
import high92,guard92
from engine import ROOT
from pool54 import now,save
old=ROOT.parent/'iros-high-20261215'
plan=read('design.json')
prior=read(old/'delivery/held40.plan.json')['sources']
sources=sorted(prior)+['src/factor.py','src/preflight.py','design.json','run.sh']
def integrity():
    pool.check()
    assert ROOT==P('/root/autodl-tmp/iros-factor-20261216')==P.cwd()
    assert (old/'HOLD').is_file() and (ROOT.parent/'iros-pull90-20261215/HOLD').exists() and (ROOT.parent/'iros-fit-20261215/HOLD').exists()
    assert plan['expected_build']=='f1e56b07b52c1a9ee678fb7f048109c9f3efe7bc0eb9284d95a6c7cde45430b8'
    assert sha(json.dumps(prior,sort_keys=True).encode())==plan['expected_build']
    assert pool.stamp(list(prior))[0]==plan['expected_build']
    assert sha((old/'delivery/balance_plan.json').read_bytes())==plan['base_sha256']
    for l in P('sources.sha256').read_text().splitlines():
        h,f=l.split(None,1)
        assert sha((P('shadow')/f).read_bytes())==h
def boot(cls):
    high92.precheck=integrity
    high92.boot(cls)
def limit(prev,active):
    cur=pool.usage()
    quota,period=(pool.C/'cpu.max').read_text().split()
    cpus=int(quota)/int(period)
    util=(cur[0]-prev[0])/max(.001,cur[1]-prev[1])
    free=shutil.disk_usage(ROOT).free/2**30
    psi=[float((pool.C/(n+'.pressure')).read_text().split()[1].split('=')[1]) for n in ('cpu','memory','io')]
    anon=int(dict(s.split() for s in (pool.C/'memory.stat').read_text().splitlines())['anon'])/2**30
    cap=max(0,min(20,int(cpus-4-max(0,util-active))))
    if psi[0]>12:cap=min(cap,6)
    if anon>90 or free<60 or psi[1]>.5 or psi[2]>3 or P('HOLD').exists():cap=0
    return cur,dict(cap=cap,used=round(util,2),anon=round(anon,2),free_GiB=round(free,2),pressure=psi)
def validate(r,c,version):
    assert r['id']==key(c) and r['case']==c and r['build']==version
    verified(ROOT,r)
    assert r['steps']>0
    if r['pass_strict']:assert len(r['events'])==13 and not r['failure']
def work(c,ver):
    pool.one(c,ver)
    r=read(P('receipts')/(key(c)+'.json'))
    validate(r,c,ver)
    return r['pass_strict'],r['failure'],r['steps']
def wave(name,jobs,files,callback):
    integrity()
    ver,h=pool.stamp(files)
    assert jobs and len({key(c) for c in jobs})==len(jobs)
    spec=dict(stage=name,build=ver,sources=h,jobs=jobs)
    dest=P('delivery')/(name+'.plan.json')
    if dest.exists():assert read(dest)==spec,'immutable plan mismatch'
    else:save(dest,spec)
    pending=[]; done={}
    for c in jobs:
        uid=key(c)
        f=P('receipts')/(uid+'.json')
        if f.exists():
            row=read(f);validate(row,c,ver);callback(row);done[uid]=row
        else:pending.append(c)
    print(now(),name,'resume',len(done),'pending',len(pending),flush=True)
    prev=pool.usage();active={}
    with ProcessPoolExecutor(max_workers=20,mp_context=mp.get_context('fork')) as workers:
        while pending or active:
            if active:
                finished,_=wait(active,timeout=2,return_when=FIRST_COMPLETED)
                for handle in finished:
                    c=active.pop(handle);uid=key(c)
                    passed,error,n=handle.result()
                    row=read(P('receipts')/(uid+'.json'));callback(row)
                    done[uid]=row
                    print(now(),name,uid,passed,error,n,flush=True)
            if time.monotonic()-prev[1]<.8:time.sleep(.85)
            prev,res=limit(prev,len(active))
            if pool.stamp(files)[0]!=ver:raise RuntimeError('frozen source changed')
            while pending and len(active)<res['cap']:
                c=pending.pop(0)
                active[workers.submit(work,c,ver)]=c
            save('status.json',dict(at=now(),stage=name,complete=len(done),total=len(jobs),pending=len(pending),
                active=list(map(key,active.values())),resource=res,hold=P('HOLD').exists()))
    assert len(done)==len(jobs)
    info=dict(stage=name,build=ver,at=now(),count=len(done),success=sum(r['pass_strict'] for r in done.values()),
        uninterrupted=sum(r['pass_strict'] and r['both_steps']==r['open_steps'] for r in done.values()),steps=sum(r['steps'] for r in done.values()))
    save('delivery/'+name+'.verified.json',info);print(info,flush=True)
    return done
def history(uid):return read(old/'receipts'/(uid+'.json'))
def same(r,b,fields):
    for k in fields:assert r[k]==b[k],(r['id'],k,r[k],b[k])
def check(r):
    uid=r['id']
    replay=uid in plan['replay_checks']
    orig=uid if replay else plan['cells'][uid]['base']
    same(r,history(orig),['initial','opening','prefix','task','profile'])
    assert r['applied_peak_Nm']==0 and r['prefix'] and r['opening']>0
    if replay:same(r,history(uid),['digest','physical_sha','trace_sha','contact_trace_sha','failure','pass_strict','steps'])
    if r['group'].startswith('cmp00') and 401<=r['env']<=412:
        a=('frozenhigh' if r['case']['wheels'] else 'armhigh')+'-'+uid.split('-',1)[1]
        same(r,history(a),['digest','physical_sha','trace_sha','failure','steps'])
def main():
    with pool.restrict():
        boot(guard92.Balance)
        oldcases={key(c):c for group in read(old/'delivery/balance_plan.json').values() for c in group}
        assert len(oldcases)==56
        for uid,c in oldcases.items():
            r=history(uid)
            assert r['case']==c and r['build']==plan['expected_build']
            verified(old,r)
        a=[];b=[]
        for uid,v in plan['cells'].items():
            if v['original']:continue
            c=dict(oldcases[v['base']],**v['changes'])
            assert key(c)==uid and digest(c)==v['expected_input_sha256']
            (a if v['base'] in plan['replay_checks'] else b).append(c)
        assert [len(a),len(b)]==[23,145]
        assert sha(('\n'.join(sorted(map(key,a+b)))+'\n').encode())==read('preflight.json')['id_digest']
        random.Random(16122026).shuffle(b)
        for name,cases in [('replay',[oldcases[u]for u in plan['replay_checks']]),('counterexamples',a),('regression',b)]:
            wave(name,cases,sources,check)
        save('delivery/factor.done.json',dict(at=now(),state='verified',new_cases=168,replication=6,reused=56,training=0))
if __name__=='__main__':main()
