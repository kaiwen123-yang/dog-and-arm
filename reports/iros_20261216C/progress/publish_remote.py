"""D54 once per invocation. No jobs, no data deletion, no force-push.
D54 (run directory): python -B publish_remote.py [--offline | --info]
PC (optional relay): python -B publish_remote.py --relay <existing local Git repository>
The PC reads a pack over SSH, installs it into its existing object store and
pushes the exact D54 commit(s). There is no archive, checkout or main update.
"""
import argparse
import datetime as dt
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess as sp
import sys
from collections import Counter

ROOT = Path('/root/autodl-tmp/iros-progress-20261216')
LEDGER = ROOT.parent / 'iros-dynamic-20261216/.publish/factor.git'
BASE = '68708d4695efb8a2a7ba8cb0509e3ff780b02fbe'
BRANCH = 'refs/heads/codex/iros-progress-20261216'
OUT = 'reports/iros_20261216C/progress/'
STATE = ROOT / '.publish'
DB = STATE / 'factor.git'
BATCH = 24
FIELDS = [('snapshots','trace_sha'),('films','physical_sha'),('contacts','contact_trace_sha')]
COLS = ['id','pass','failure','steps','x_door_npz','motion_npz','contacts_npz','stage','build']
CLIENT = ['ssh','-T','-o','BatchMode=yes','d54']
CST = dt.timezone(dt.timedelta(hours=8))
MAX_BYTES = 48 * 1024**2
# Exclude inherited repository/index settings. Respect the original SSH config.
ENV = {k:v for k,v in os.environ.items() if k not in (
    'GIT_DIR','GIT_WORK_TREE','GIT_INDEX_FILE','GIT_COMMON_DIR','GIT_OBJECT_DIRECTORY',
    'GIT_ALTERNATE_OBJECT_DIRECTORIES')}
ENV.update(GIT_NO_LAZY_FETCH='1', GIT_TERMINAL_PROMPT='0', GIT_OPTIONAL_LOCKS='0',
           OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
def require(ok, message):
    if not ok:
        raise ValueError(message)

def hash40(s):
    require(re.fullmatch('[a-f0-9]{40}', s), 'invalid Git commit')
    return s

def sha(b):
    return hashlib.sha256(b).hexdigest()

def oid(b):
    return hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()

def encoded(v):
    return (json.dumps(v, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=1)+'\n').encode()

def write_atomic(path,b):
    tmp=path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        f.write(b)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)

def command(repo, *args):
    return ['git','-c','gc.auto=0','-c','pack.threads=1','-c','pack.window=2',
            '-C',str(repo),*args]

def git(*args, data=None, repo=None, network=False):
    cmd=command(repo or DB, *args)
    if network and repo is None:
        cmd=['bash','-c','source /etc/network_turbo >/dev/null && exec "$@"','factor',*cmd]
    return sp.check_output(cmd,input=data,env=ENV,timeout=360 if network else None)

def line(*a,**kw):
    return git(*a,**kw).decode().strip()

def check_origin(url):
    require(re.fullmatch(r'(?:ssh://git@ssh\.github\.com:443/|git@github\.com:|https://github\.com/)'
                         r'kaiwen123-yang/dog-and-arm(?:\.git)?',url), 'unexpected origin')

def initialize():
    # A private ref, index and object store keep the old execution repository read-only.
    if not (DB/'refs').exists():
        sp.check_call(['git','init','--quiet','--bare',str(DB)],env=ENV)
    alt=DB/'objects/info/alternates'
    content=(str(LEDGER/'objects')+'\n').encode()
    if not alt.exists():
        write_atomic(alt, content)
    require(alt.read_bytes()==content,'wrong object store')
    for k in ('remote.origin.url','core.sshCommand','user.name','user.email'):
        v=line('config','--get',k,repo=LEDGER)
        if k=='remote.origin.url':
            check_origin(v)
        git('config','--local',k,v)
    require(line('rev-parse',BASE+'^{commit}')==BASE,'wrong base')
    if not line('for-each-ref','--format=%(objectname)',BRANCH):
        git('update-ref',BRANCH,BASE,'0'*40)
    # Only this writer uses this private index. read-tree regenerates it at every commit.
    (DB/'index.lock').unlink(missing_ok=True)

def tip(repo=None):
    result=line('ls-remote','--heads','origin',BRANCH,repo=repo,network=True)
    if not result:
        return ''
    h,ref=result.split()
    require(ref==BRANCH,'unexpected branch')
    return hash40(h)

def pathkey(c):
    return '-'.join([c['group'],c['task'],str(c['env']['slot']),c['dr'],c['profile'],c['law']])

def safe_bytes(path):
    p=ROOT/path
    require(re.fullmatch(r'[A-Za-z0-9_./-]+',path) and not p.is_symlink() and p.resolve()==p and
            p.is_relative_to(ROOT) and '..' not in path and p.is_file(),'unsafe path '+path)
    before=p.stat()
    require(before.st_size<=MAX_BYTES,'oversize '+path)
    data=p.read_bytes()
    after=p.stat()
    require((before.st_ino,before.st_mtime_ns,before.st_size)==
            (after.st_ino,after.st_mtime_ns,len(data)),'changing input '+path)
    if not path.endswith('.npz'):
        require(not re.search(rb'[g]ithub_pat_[A-Za-z0-9]|gh[pousr]_[A-Za-z0-9]{20}|-----BEGI[N] [^-]*PRIVATE KEY'
                              rb'|https?://[^/\s]+:[^/\s]+@|code[x]://|[a-zA-Z]:[\\/]Users[\\/]',data),
                'review public text before publication '+path)
    return data

def tree(head, folder):
    out={}
    for x in git('ls-tree','-rz',head,'--',folder).split(b'\0'):
        if x:
            meta,path=x.split(b'\t',1)
            out[path.decode()]=meta.split()[2].decode()
    return out

def prior():
    # Read only the small receipts. The older branch can refer to earlier data by path.
    catalog={}
    for sub in ():
        prefix='reports/iros_20261215/'+sub+'/'
        idx=json.loads(git('show',BASE+':'+prefix+'index.json'))
        names=[prefix+'receipts/'+r[0]+'.json' for r in idx['rows']]
        stream=io.BytesIO(git('cat-file','--batch',data=''.join(BASE+':'+p+'\n' for p in names).encode()))
        for row in idx['rows']:
            h,t,n=stream.readline().split()
            body=stream.read(int(n))
            require(t==b'blob' and stream.read(1)==b'\n' and oid(body)==h.decode(),'archive receipt')
            r=json.loads(body)
            require(row[0]==r['id'],'old receipt id')
            paths=[*row[4:6],prefix+'contacts/'+r['id']+'.npz']
            for (folder,field),path in zip(FIELDS,paths):
                if field in r:
                    catalog.setdefault((folder,r[field]),path)
    prior_path='reports/iros_20261216B/dynamic/'
    prev=json.loads(git('show',BASE+':'+prior_path+'index.json'))['rows']
    stream=io.BytesIO(git('cat-file','--batch',data=''.join(BASE+':'+prior_path+'receipts/'+row[0]+'.json\n'for row in prev).encode()))
    for row in prev:
        h,t,n=stream.readline().split()
        buf=stream.read(int(n))
        require(t==b'blob' and stream.read(1)==b'\n' and oid(buf)==h.decode(),'previous receipt')
        body=json.loads(buf)
        for (folder,attr),path in zip(FIELDS,row[4:7]):
            if path:catalog[(folder,body[attr])]=path
    return catalog

def array_check(folder,b,r):
    import numpy as np
    attr=dict(FIELDS)[folder]
    with np.load(io.BytesIO(b),allow_pickle=False) as z:
        fields=['x','door'] if folder=='snapshots' else ['sample']
        require(set(z.files)==set(fields),'unexpected fields '+folder)
        data=[z[k] for k in fields]
    require(sha(b''.join(x.tobytes() for x in data))==r[attr],folder+' hash '+r['id'])
    if folder=='contacts':
        x=data[0]
        require(len(x)==r['open_steps'] and (not len(x) or
                (np.array_equal(x[:,0],np.arange(len(x))) and
                 np.count_nonzero(x[:,7])==r['both_steps'])), 'contact counts '+r['id'])

def inputs():
    # List receipts first so new arrivals belong to the next invocation.
    files=sorted((ROOT/'receipts').glob('*.json'), key=lambda p:(p.stat().st_mtime_ns,p.name))
    static={}
    names=['sources.sha256','design.json','preflight.json','publish_remote.py']
    names.extend(p.name for p in sorted(ROOT.glob('*.sh')))
    if (ROOT/'publisher-extra.json').is_file():
        extra=json.loads(safe_bytes('publisher-extra.json'))
        require(isinstance(extra,list) and all(re.fullmatch(r'src/[A-Za-z0-9_-]+[.]py',n)
                                              for n in extra),'invalid publisher-extra.json')
        names.extend(extra)
        names.append('publisher-extra.json')
    if (ROOT/'analysis.json').is_file() and (ROOT/'src/new_audit.py').is_file():
        names.append('src/new_audit.py')
    for name in names:
        static[name]=safe_bytes(name)
    json.loads(static['preflight.json'])
    json.loads(static['design.json'])
    manifests={}
    tail={}
    for p in sorted((ROOT/'delivery').glob('*.json')):
        name='delivery/'+p.name
        b=safe_bytes(name)
        obj=json.loads(b)
        if isinstance(obj,dict) and isinstance(obj.get('rows'),list) and obj['rows'] and all(
                isinstance(x,dict) and 'id' in x and 'trace_sha' in x for x in obj['rows']):
            continue
        if p.name.endswith('.plan.json') and isinstance(obj,dict) and 'jobs' in obj:
            stage=obj['stage']
            require(re.fullmatch(r'[A-Za-z0-9_-]+',stage) and name=='delivery/'+stage+'.plan.json','stage')
            require(sha(json.dumps(obj['sources'],sort_keys=True).encode())==obj['build'],'plan build '+stage)
            for f,h in obj['sources'].items():
                if f not in static:
                    static[f]=safe_bytes(f)
                require(sha(static[f])==h,'source changed '+f)
            for c in obj['jobs']:
                k=pathkey(c)
                require(k not in manifests,'duplicate job '+k)
                manifests[k]=(stage,obj['build'],c)
            static[name]=b
        else:
            tail[name]=b
    for name in ('analysis.json','cells.csv','analysis.md','result.html','delivery/load_report.md',
                 'delivery/load_cells.csv','followup.md'):
        if (ROOT/name).exists():
            tail[name]=safe_bytes(name)
            if name.endswith('.json'):
                json.loads(tail[name])
    for p in sorted((ROOT/'decisions').glob('*.npz')):
        if (ROOT/'receipts'/(p.stem+'.json')).is_file() and p.stem in manifests:
            r=json.loads(safe_bytes('receipts/'+p.stem+'.json'))
            if 'decision_sha' in r:
                data=safe_bytes('decisions/'+p.name)
                require(sha(data)==r['decision_sha'],'decision data')
                tail['decisions/'+p.name]=data
    for folder in ('extra',):
        for p in sorted((ROOT/folder).rglob('*')):
            if p.is_file() and p.suffix in ['.json','.txt','.csv','.npz','.md','.py','.mp4','.png','.sh']:
                path=p.relative_to(ROOT).as_posix()
                tail[path]=safe_bytes(path)
    return files,static,manifests,tail

def read_row(p,manifests):
    k=p.stem
    require(re.fullmatch(r'[A-Za-z0-9_-]+',k) and k in manifests,'unplanned receipt '+k)
    b=safe_bytes('receipts/'+p.name)
    r=json.loads(b)
    stage,version,case=manifests[k]
    require(r['id']==k and r['case']==case and r['build']==version and r['steps']>0,'receipt '+k)
    require(r['pass_strict']==(r['pass_p6'] and r['arm_min_rad']>=0),'pass flag '+k)
    if r['pass_strict']:
        require(len(r['events'])==13 and not r['failure'],'event sequence '+k)
    return r,b,stage

def describe(r,stage):
    result='通过' if r['pass_strict'] else str(r['failure'] or 'arm_margin')
    return (f"- {stage} · {r['id']} · {result}，{r['steps']} 步，终角 {r['door_deg']:.4f}°，"
            f"峰力 {r['peak_N']:.4f} N，最大夹偏 {r['tcp_mm']:.4f} mm，"
            f"开启双指 {r['both_steps']}/{r['open_steps']}。")

def commit(parent,updates,rows,notes):
    clock=dt.datetime.now(CST)
    day=clock.date().isoformat()
    log='logs/daily/'+day+'.md'
    before=(git('show',parent+':'+log) if tree(parent,log) else
            ('# '+day+' · D54 犬臂控制实验\n').encode())
    header=(f"\n## {clock:%H:%M:%S} · 增量结算 {len(notes)} 条，累计 {len(rows)} 条\n\n"
            f"输入提交 {parent}。执行分支 {BRANCH[11:]}。按计划、构建摘要、实测数组和接触计数校验。"
            "每项成败按原判保留，复演和同起点变体分列。提交验证取远端分支回读。\n\n")
    extra=[n[len(OUT):] for n in updates if not n.endswith('.npz') and '/receipts/' not in n]
    updates[log]=before+(header+'本批文件含 '+', '.join(sorted(extra))+'。\n\n'+'\n'.join(notes)+'\n').encode()
    git('read-tree',parent)
    index=[]
    for name,b in updates.items():
        require((name.startswith(OUT) or name==log) and len(b)<=MAX_BYTES,'invalid update '+name)
        h=line('hash-object','-w','--stdin',data=b)
        require(h==oid(b),'blob '+name)
        index.append(b'100644 '+h.encode()+b'\t'+name.encode()+b'\0')
    git('update-index','-z','--index-info',data=b''.join(index))
    root=line('write-tree','--missing-ok')
    diff=git('diff-tree','--no-renames','-r','--no-commit-id','--name-only','-z',parent,root)
    changed=set(diff.decode().rstrip('\0').split('\0'))
    require(changed<=set(updates) and log in changed and len(changed)>1,'unexpected Git changes')
    msg=f'D54 腿臂控制逐案结算与日报 {clock:%Y-%m-%d %H:%M:%S} · {len(rows)} 条'
    new=hash40(line('commit-tree',root,'-p',parent,'-m',msg))
    git('update-ref',BRANCH,new,parent)
    print('staged',new,len(notes),len(rows),flush=True)
    return new

def stage():
    parent=hash40(line('rev-parse',BRANCH))
    existing=tree(parent,OUT)
    index=OUT+'index.json'
    rows=json.loads(git('show',parent+':'+index))['rows'] if index in existing else []
    done={r[0] for r in rows}
    require(len(rows)==len(done),'duplicate index')
    files,static,manifests,tail=inputs()
    static['README.md']=('''# D54 犬臂控制实验原始记录

本分支从 68708d46 开始。design.json 为继承的历史版本识别依据，实际执行清单见 delivery 及对应的逐项回执。新增批次按计划的 stage 和 build 分组，回放、同起点干预和独立验证不能合并为单一成功率。

index.json 每一行对应一份 receipts/<id>.json。第 5–7 列是相对仓库根目录的轨迹、运动和接触 NPZ 路径。数组按类型和原始内容 SHA-256 复用，可能指向本分支继承的早期文件。读取时使用索引路径。校验方式见 publish_remote.py 内 array_check。首项通过是原裁判结果，连续双指承载另算。

随机闭门详见 extra/closing。前拉与腿部分配、整合控制由主索引记录。阶段汇总与分析结果可能晚于逐项回执。完整状态以 delivery 下的相应验证记录和当日日志为准。
''').encode()
    pending=[]
    for f in files:
        if f.stem in done:
            path='receipts/'+f.name
            require(oid(safe_bytes(path))==existing.get(OUT+path),'changed receipt '+path)
        else:
            pending.append(f)
    def delta(mapping):
        return {OUT+n:b for n,b in mapping.items() if oid(b)!=existing.get(OUT+n)}
    updates=delta(static)
    require(all(not n.endswith('.plan.json') or n not in existing for n in updates),'published plan changed')
    if not pending and not updates and not delta(tail):
        return parent,len(rows)
    known=prior() if pending else {}
    if pending and rows:
        previous=io.BytesIO(git('cat-file','--batch',data=''.join(parent+':'+OUT+'receipts/'+r[0]+'.json\n'
                            for r in rows).encode()))
    for row in rows if pending else []:
        h,t,n=previous.readline().split()
        raw=previous.read(int(n))
        require(oid(raw)==h.decode() and previous.read(1)==b'\n','old receipt hash')
        r=json.loads(raw)
        for (folder,field),name in zip(FIELDS,row[4:7]):
            if name is not None:
                known[(folder,r[field])]=name
    verified=set()
    for start in range(0,max(1,len(pending)),BATCH):
        notes=[]
        for f in pending[start:start+BATCH]:
            r,b,tag=read_row(f,manifests)
            updates[OUT+'receipts/'+f.name]=b
            refs=[]
            for folder,attr in FIELDS:
                rel=folder+'/'+f.stem+'.npz'
                if folder=='contacts' and not (ROOT/rel).exists() and r['open_steps']==0:
                    require(r['both_steps']==0 and r.get(attr,sha(b''))==sha(b''),'empty contacts')
                    refs.append(None)
                    continue
                buf=safe_bytes(rel)
                array_check(folder,buf,r)
                k=(folder,r[attr])
                if k not in known:
                    known[k]=OUT+rel
                    updates[known[k]]=buf
                elif k not in verified:
                    # The older data can be addressed outside this experiment.
                    name=known[k]
                    require(name.startswith('reports/iros_') and name.endswith('.npz'),'invalid reference')
                    array_check(folder,git('show',parent+':'+name),r)
                verified.add(k)
                refs.append(known[k])
            rows.append([r['id'],r['pass_strict'],r['failure'],r['steps'],*refs,tag,r['build']])
            notes.append(describe(r,tag))
        if start+BATCH>=len(pending):
            updates.update(delta(tail))
        updates[index]=encoded(dict(columns=COLS,rows=rows,stages=Counter(r[7] for r in rows)))
        parent=commit(parent,updates,rows,notes)
        updates={}
    return parent,len(rows)

def report(head,count,verified=None):
    p=STATE/'state.json'
    old=json.loads(p.read_bytes()).get('verified','') if p.exists() else ''
    state=dict(head=head,count=count,branch=BRANCH,base=BASE,verified=old if verified is None else verified)
    state['pending']=head!=state['verified'] and head!=BASE
    write_atomic(p,encoded(state))
    print(json.dumps(state),flush=True)

def chain(base,head,repo=None):
    # Only publish the single-parent commits this branch owns.
    hash40(base)
    hash40(head)
    revs=line('rev-list','--reverse','--first-parent','--parents',base+'..'+head,repo=repo)
    result=[]
    for row in revs.splitlines():
        pair=row.split()
        require(len(pair)==2 and pair[1]==base,'remote is outside local history')
        base=hash40(pair[0])
        result.append(base)
    require(base==head,'remote moved beyond local head')
    return result

def deliver(head,repo=None,ack=None):
    previous=tip(repo)
    if previous:
        chain(BASE,previous,repo)
    for h in chain(previous or BASE,head,repo):
        require(tip(repo)==previous,'concurrent remote change')
        git('push','--porcelain','--no-follow-tags','origin',h+':'+BRANCH,repo=repo,network=True)
        require(tip(repo)==h,'remote readback failed')
        previous=h
        if ack:
            ack(h)
        print('verified',h,flush=True)
    require(previous==head and tip(repo)==head,'wrong remote tip')

def pack(old,head):
    # A historical partial repository can lack thousands of untouched blobs.
    # Include commit, root tree, changed subtrees and blobs only. Never use a thin pack.
    chain(BASE,old)
    chain(head,line('rev-parse',BRANCH))
    objects=set()
    for h in chain(old,head):
        objects.update([h,hash40(line('rev-parse',h+'^{tree}'))])
        raw=git('diff-tree','--raw','--no-abbrev','--no-commit-id','--no-renames','-r','-t','-z',old,h)
        records=raw.rstrip(b'\0').split(b'\0')
        for info,path in zip(records[::2],records[1::2]):
            h2=hash40(info.split()[3].decode())
            require(h2!='0'*40,'deletion in transfer')
            objects.add(h2)
        old=h
    require(objects,'empty pack')
    sp.run(command(DB,'pack-objects','--stdout','--quiet'),
           input=('\n'.join(sorted(objects))+'\n').encode(),check=True,env=ENV)

def relay(repo):
    check_origin(line('remote','get-url','--push','origin',repo=repo))
    def remote(*args):
        cmd='cd '+str(ROOT)+' && /root/autodl-tmp/.mm04-py312/bin/python -B publish_remote.py'
        return CLIENT+[cmd+' '+' '.join(args)]
    info=json.loads(sp.check_output(remote('--info')))
    require(info['branch']==BRANCH and info['base']==BASE,'wrong D54 branch')
    h=hash40(info['head'])
    prev=tip(repo) or BASE
    require(h!=BASE,'nothing staged')
    # A previous D54 push may have succeeded without that commit being on the PC.
    # Rebase the pack boundary on the last locally available object in that case.
    prev_available=sp.run(command(repo,'cat-file','-e',prev+'^{commit}'),env=ENV,
                          stdout=sp.DEVNULL,stderr=sp.DEVNULL).returncode==0
    start=prev if prev_available else BASE
    require(line('rev-parse',BASE+'^{commit}',repo=repo)==BASE,'local Git repository needs the high base')
    if start!=h:
        # Stream through pipes so there is no persistent transfer archive.
        with sp.Popen(remote('--pack',start,h),stdout=sp.PIPE) as producer:
            try:
                sp.run(command(repo,'index-pack','--stdin'),stdin=producer.stdout,env=ENV,check=True)
            finally:
                producer.stdout.close()
            require(producer.wait()==0,'pack export failed')
    require(line('rev-parse',h+'^{commit}',repo=repo)==h,'head unavailable')
    chain(BASE,prev,repo)
    for rev in chain(prev,h,repo):
        names=git('diff-tree','-r','--no-renames','--no-commit-id','--name-only','-z',rev+'^',rev,repo=repo)
        require(all(n.startswith(OUT) or re.fullmatch(r'logs/daily/\d{4}-\d\d-\d\d\.md',n)
                    for n in names.decode().strip('\0').split('\0')), 'relay path out of scope')
    deliver(h,repo)
    sp.check_call(remote('--ack',h))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    flags=parser.add_mutually_exclusive_group()
    flags.add_argument('--offline',action='store_true')
    flags.add_argument('--info',action='store_true')
    flags.add_argument('--relay',metavar='LOCAL_GIT')
    flags.add_argument('--pack',nargs=2,help=argparse.SUPPRESS)
    flags.add_argument('--ack',help=argparse.SUPPRESS)
    a=parser.parse_args()
    if a.relay:
        return relay(a.relay)
    require(Path.cwd()==ROOT and (ROOT/'publish_remote.py').resolve()==Path(__file__).resolve(),
            'expected D54 run root')
    if a.info or a.pack:
        # Read the private branch, never depend on a stale status file after a crash.
        head=hash40(line('rev-parse',BRANCH))
        if a.pack:
            return pack(*a.pack)
        print(json.dumps(dict(head=head,base=BASE,branch=BRANCH)))
        return
    import fcntl
    os.umask(0o077)
    STATE.mkdir(exist_ok=True)
    with (STATE/'writer.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        initialize()
        if a.ack:
            head=hash40(line('rev-parse',BRANCH))
            chain(BASE,hash40(a.ack))
            chain(a.ack,head)
            rows=json.loads(git('show',head+':'+OUT+'index.json'))['rows']
            report(head,len(rows),a.ack)
            return
        head,count=stage()
        report(head,count)
        if a.offline:
            return
        try:
            deliver(head,ack=lambda h:report(head,count,h))
        except (sp.CalledProcessError,sp.TimeoutExpired):
            print('Git transport unavailable. Local commits retained for retry or --relay.',file=sys.stderr)
            return 75
        report(head,count,head)
    return 0

if __name__=='__main__':
    sys.exit(main())
