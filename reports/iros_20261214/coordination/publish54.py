"""Single writer on the COORD-01 D54 execution branch. Does not change main.
Run only under the official AutoDL GitHub acceleration environment. An unsuccessful
push or readback keeps the pending commit and the local data intact for retry.
"""
from pathlib import Path
import os,sys,fcntl,hashlib,subprocess as sp,json,re,time,datetime
from collections import Counter
R=Path(__file__).resolve().parents[1]
BASE='a8a4e197176df95488ab37b2cf68f4db41e2b2af'
BR='refs/heads/codex/iros-coord-20261214'
OUT='reports/iros_20261214/coordination'
ST=R/'publish-state.json'
NEXT=R/'publish-pending.json'
LEDGER=R/'ledger.git'
def now():return datetime.datetime.now().isoformat(timespec='seconds')
def read(p):return json.loads(p.read_bytes())
def save(path,v):
    tmp=path.with_suffix('.new')
    with tmp.open('w') as f:
        json.dump(v,f,sort_keys=True,ensure_ascii=False,allow_nan=False)
        f.flush();os.fsync(f.fileno())
    tmp.replace(path)

def git(*args,b=None):
    r=sp.run(['git','-c','pack.threads=1','-c','pack.window=2','-C',str(LEDGER),*args],
        input=b,stdout=sp.PIPE,env=dict(os.environ,GIT_INDEX_FILE=str(R/'delivery.index'),GIT_TERMINAL_PROMPT='0'))
    if r.returncode:raise RuntimeError('git '+args[0]+' exit '+str(r.returncode))
    return r.stdout

def tip():
    line=git('ls-remote','origin',BR).split()
    return line[0].decode() if line else ''

def publish(state):
    sha=state['head']
    remote=tip()
    if remote!=sha:
        if remote!=state['previous']:raise RuntimeError('remote changed, refusing overwrite')
        git('push','--porcelain','origin',sha+':'+BR)
        if tip()!=sha:raise RuntimeError('readback')
    save(ST,state)
    NEXT.unlink()
    print(now(),'verified',sha,state['count'],state['finished'],flush=True)

def record(state,changed,journal,day):
    path='logs/daily/'+day+'.md'
    if day not in state['journal']:
        state['journal'][day]=(R/'parent/daily.md').read_text() if day=='2026-12-14' else '# '+day+' · D54 COORD 执行日志\n'
    state['journal'][day]+='\n## '+now()[11:]+' · D54 自动结算，累计 '+str(state['count'])+' 条物理记录\n\n'+'\n'.join(journal)+'\n'
    changed[path]=state['journal'][day].encode()
    git('read-tree',state['head'])
    index=[]
    for name,data in changed.items():
        if not name.startswith(OUT+'/') and name!=path:raise ValueError(name)
        if len(data)>5000000:raise ValueError('unexpected size '+name)
        h=git('hash-object','-w','--stdin',b=data).strip()
        check=hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
        if h.decode()!=check:raise ValueError('blob identity')
        index.append(b'100644 '+h+b'\t'+name.encode()+b'\0')
    git('update-index','-z','--index-info',b=b''.join(index))
    tree=git('write-tree','--missing-ok').strip().decode()
    msg='D54 COORD 逐案回执与日报 '+now()+' | '+str(state['count'])
    new=git('commit-tree',tree,'-p',state['head'],'-m',msg).strip().decode()
    state['previous']=state['head'] if ST.exists() else ''
    state['head']=new
    git('update-ref','refs/heads/staged',new)
    save(NEXT,state)
    publish(state)

def tick():
    if NEXT.exists():
        publish(read(NEXT))
        return False
    state=read(ST) if ST.exists() else dict(head=BASE,done=[],stages=[],journal={},count=0,finished=False)
    if state['finished']:return True
    changed={}
    journal=[]
    day=now()[:10]
    if not ST.exists():
        changed[OUT+'/publish54.py']=Path(__file__).read_bytes()
        journal.append('- 执行分支启用。基线 '+BASE+'。按文件提交本批结果和压缩观测。CPU SCHED_IDLE，原进程优先，关闭 CUDA。')
    done=set(state['done'])
    pending=[p for p in (R/'receipts').glob('*.json') if p.stem not in done]
    pending.sort(key=lambda p:p.stat().st_mtime)
    for p in pending[:32]:
        key=p.stem
        if not re.fullmatch('[A-Za-z0-9_-]+',key):raise ValueError('receipt name')
        r=read(p)
        if r['id']!=key:raise ValueError('id mismatch')
        trace=R/'snapshots'/(key+'.npz')
        if not trace.is_file():raise ValueError('missing trace '+key)
        if r['group'] not in ('fitdata','legacy','preflight','sensorcheck','recheck','recheck2'):
            changed[OUT+'/receipts/'+p.name]=p.read_bytes()
        changed[OUT+'/traces/'+trace.name]=trace.read_bytes()
        state['done'].append(key)
        state['count']+=1
        journal.append('- '+r['completed']+' · '+key+' · '+('通过' if r['pass_strict'] else str(r['failure'] or 'arm_margin'))+
           '，物理步 '+str(r['steps'])+'，终角 %.4f°，峰力 %.4f N，最大握持偏差 %.4f mm。'%(r['door_deg'],r['peak_N'],r['tcp_mm']))
    if len(pending)<=32:
        for p in sorted((R/'delivery').glob('*.json')):
            if p.name in state['stages']:continue
            if not re.fullmatch('[a-z0-9_-]+([.](gate|plan))?[.]json',p.name):raise ValueError('file name')
            if p.stem in ('probe_new','ablation','dr','transfer','additional','long_load'):
                # Already represented as immutable individual JSON receipts.
                state['stages'].append(p.name)
                continue
            if p.name in ('complete.json','failure.json'):continue
            data=read(p)
            if p.name.endswith('.gate.json') and 'table' in data:
                ids={x['id'] for x in read(p.with_name(p.name.replace('.gate','')))['rows']}
                if not ids.issubset(state['done']):continue
            changed[OUT+'/run/'+p.name]=p.read_bytes()
            state['stages'].append(p.name)
            journal.append('- '+p.name+' 已生成。'+('逐项通过 '+str(data['strict'])+'/'+str(data['count'])+'。' if 'table' in data else ''))
        final=R/'delivery/complete.json'
        problem=R/'delivery/failure.json'
        if problem.exists() and 'failure.json' not in state['stages']:
            changed[OUT+'/run/failure.json']=problem.read_bytes()
            state['stages'].append('failure.json')
            journal.append('- 运行异常，保留已有数据，等待检查。')
        if final.exists() and not state['finished']:
            n=sum(read(R/'delivery/matrix.json')['totals'].values())
            if state['count']==52+n and len([p for p in state['stages'] if p.endswith('.gate.json')])==11:
                state['finished']=True
                changed[OUT+'/run/complete.json']=final.read_bytes()
                journal.append('- 六阶段全部结算。COORD 开发矩阵 '+str(n)+' 条，另有采集、重放与开发预检共 52 条。')
    if changed:
        record(state,changed,journal,day)
    return state['finished']

if __name__=='__main__':
    assert Path.cwd()==R and R.name=='iros-coord-20261214-2026'
    assert os.sched_getscheduler(0)==os.SCHED_IDLE and os.environ['CUDA_VISIBLE_DEVICES']==''
    with (R/'publisher.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if git('rev-parse','input-v1').strip().decode()!=BASE:raise ValueError('base')
        if git('hash-object',str(R/'parent/daily.md')).strip()!=git('rev-parse',BASE+':logs/daily/2026-12-14.md').strip():raise ValueError('base journal')
        while True:
            try:
                if tick():break
                time.sleep(4)
            except Exception as exc:
                print(now(),type(exc).__name__,str(exc)[:180],flush=True)
                time.sleep(30)

