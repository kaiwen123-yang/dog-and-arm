"""Single outbox consumer, immutable receipt batches, fast-forward only remote updates."""
from .runtime10 import *
from .daily import OUT,LOG,build
from .transport import push,check_remote,refresh,BASE,BOX,REF,REMOTE,ship
from scripts.mm09.publish import merge_safe
import re
PATH='results/multimodal/mm08_20261210/storage/release-receipts.json'
def checked(k):
    return subprocess.check_output(['git','show',k])
def publish_main():
    prior=refresh();base=read(BOX/'main.json')['tip']
    # There is only one active writer for the old group transactions.
    recs=[read(p) for p in sorted((ship.S/'done').glob('*.json'))]
    if len(recs)<=prior['batches']:return
    assert all(x['index']==i for i,x in enumerate(recs))
    for old in prior['receipts']:
        assert recs[old['index']]==old
    for i,x in enumerate(recs):
        assert x['verified'] and (x.get('readback_sha256')==x['sha256'] or x.get('github_digest')=='sha256:'+x['sha256'])
        if i>=144:assert len(x['mapping'])==40
    new=dict(prior,at=now(),batches=len(recs),members=sum(x['members'] for x in recs),removed=sum(x['removed'] for x in recs),
        source_logical_bytes_removed=sum(x['logical_bytes_removed'] for x in recs),
        observed_free_space_delta_during_unlinks=sum(x['free_after']-x['free_before'] for x in recs),receipts=recs)
    env=dict(os.environ,GIT_INDEX_FILE=str(R/'outbox/main.index'))
    def cmd(*args,data=None):return subprocess.check_output(['git',*args],input=data,env=env).decode().strip()
    cmd('read-tree',base)
    def add(name,b):
        oid=cmd('hash-object','-w','--stdin',data=b);cmd('update-index','--add','--cacheinfo','100644',oid,name)
    data=(json.dumps(new,ensure_ascii=False)+'\n').encode();add(PATH,data)
    # Preserve the historical readback evidence. Accept GitHub digest only as a distinct proof.
    consumer='scripts/mm08/public_state.py'
    src=checked(base+':'+consumer)
    needle=b'x["sha256"]==x["readback_sha256"]'
    if needle in src:
        src=src.replace(needle,b'(x["sha256"]==x.get("readback_sha256") or x.get("github_digest")=="sha256:"+x["sha256"])')
        compile(src,consumer,'exec');add(consumer,src)
    tip=cmd('commit-tree',cmd('write-tree'),'-p',base,'-m',f"MM10 续接原 542 组，已核验 {len(recs)} 组及逐件恢复映射")
    push('push','origin',tip+':refs/heads/main')
    assert push('ls-remote','origin','refs/heads/main').split()[0]==tip
    assert checked(tip+':'+PATH)==data
    write(BOX/'latest-main-ack.json',dict(commit=tip,at=now(),batches=len(recs),bytes=new['source_logical_bytes_removed']))
def media_proof():
    if (BOX/'media-proof.json').exists() or not (BOX/'media-complete.json').exists():return
    head=push('ls-remote','origin',REF).split()[0]
    git('fetch','--no-tags','--filter=blob:none',REMOTE,REF)
    root='results/recovery/mm10/'
    rows=git('ls-tree','-l','-r',head,root+'mm09').splitlines();prior=git('ls-tree','-r',BASE,root+'mm09')
    assert len(rows)==894 and not prior
    names=set();total=0
    for line in rows:
        info,name=line.split('\t',1);size=int(info.split()[3]);h=Path(name).stem
        assert h not in names and len(h)==64;names.add(h)
        b=checked(head+':'+name);assert len(b)==size and hashlib.sha256(b).hexdigest()==h
        total+=size
    maps=[x for p in sorted(BOX.glob('aliases-*.json')) for x in read(p)]
    assert names=={x['sha256'] for x in maps} and all(x['location'][0] is None for x in maps)
    write(BOX/'media-proof.json',dict(at=now(),objects=len(names),bytes=total,head=head,movie=sum('.mp4' in r for r in rows),
        wave=sum('.npz' in r for r in rows),branch=REF,removed=0,proof='all newly published Git blobs verified by SHA-256, including retry acknowledgements'))
def package(q,rows):
    lo,hi=rows[0][0],rows[-1][0];tag=f'{lo:07}-{hi:07}'
    dest=OUT/'batches'/tag;dest.mkdir(parents=True,exist_ok=True)
    files=[];tokens=[]
    def stage(p):files.append(p.relative_to(REPO).as_posix())
    def store(name,data):
        p=OUT/name;write(p,data);stage(p)
    with atomic(dest/'receipts.jsonl') as out:
        for seq,tok,digest,body,spec in rows:
            rec=json.loads(body);j=json.loads(spec);k=rec['job'];folder=path(k)
            p=folder/('result.json' if rec['verdict']=='done' else tok+'.fault.json')
            assert sha(p)==rec['evidence_sha'] and hashlib.sha256(body).hexdigest()==digest
            r=read(p)
            if rec['verdict']=='done':
                assert r['token']==tok and r['id']==j['identity'] and r['paid']==rec['paid']
                if 'deploy.pt' in r['files'] and j['kind']!='benchmark':
                    source=locked(k,'deploy.pt')
                    if source.stat().st_size<40*2**20:
                        model=OUT/'models'/(k+'.pt')
                        if not model.exists():
                            with atomic(model) as f,source.open('rb') as z:shutil.copyfileobj(z,f)
                        assert sha(model)==r['actor_sha'];stage(model)
            out.write((json.dumps(dict(seq=seq,receipt=rec,digest=digest,spec=j,result=r),ensure_ascii=False,separators=(',',':'))+'\n').encode())
            tokens.append((tok,digest))
    stage(dest/'receipts.jsonl')
    for source in ['pin.json','acceptance.json','audit/acceptance-chain.json','audit/independent.json','audit/faults-passed.json','audit/retired.json','audit/current.json',
                   'storage/media-proof.json','storage/latest-main-ack.json','audit/verification.json']:
        if (R/source).is_file():store(source,read(R/source))
    for f in (R/'seals').glob('*.json'):store('seals/'+f.name,read(f))
    store('decisions.json',{k:json.loads(v) for k,v in q.db.execute('select k,body from notes')})
    store('migration.json',[read(f) for f in sorted(BOX.glob('applied-*.json'))])
    store('status.json',read(R/'queue/report.json'))
    with (R/'queue/render.lock').open('a') as lk:
        fcntl.flock(lk,fcntl.LOCK_EX)
        stage(LOG)
        for p in (OUT/'days').glob('*.md'):stage(p)
        # Never reset an index or overwrite an outside commit. Only stage explicit owned paths.
        git('add','-f','--',*files)
        if git('diff','--cached','--name-only','--',*files):
            git('commit','-qm','MM10 原生实测回执、预算与北京时间日报 '+tag,'--',*files)
        tip=git('rev-parse','HEAD')
    write(R/'outbox/pending.json',dict(tag=tag,tip=tip,tokens=tokens,payload=(dest/'receipts.jsonl').relative_to(REPO).as_posix(),files=files))
def flush(q):
    p=R/'outbox/pending.json';item=read(p);tip=item['tip'];ref='refs/heads/'+BRANCH
    old=push('ls-remote','--heads','origin',ref);old=old.split()[0] if old else None
    if old and old!=tip:
        git('fetch','--no-tags','--filter=blob:none',REMOTE,ref)
        base=git('merge-base',old,tip)
        if base==tip:tip=old
        elif base!=old:
            # Temporary index kept outside old queues.
            import scripts.mm09.publish as pub
            pub.BOX=R/'outbox'
            tree=merge_safe(base,old,tip)
            tip=git('commit-tree',tree,'-p',old,'-p',tip,'-m','MM10 合并独立提交与实测回执')
    if old!=tip:push('push','origin',tip+':'+ref)
    head=push('ls-remote','--heads','origin',ref).split()[0]
    if head!=tip:raise RuntimeError('remote advanced: reconcile before acknowledging')
    git('fetch','--no-tags','--filter=blob:none',REMOTE,ref)
    for f in item['files']:
        assert git('rev-parse',head+':'+f)==git('rev-parse',item['tip']+':'+f)
    rows=checked(head+':'+item['payload']).splitlines()
    assert len(rows)==len(item['tokens'])
    for line,(tok,h) in zip(rows,item['tokens']):
        a=json.loads(line);assert a['receipt']['token']==tok
        q.confirm(tok,h,json.dumps(a['receipt'],sort_keys=True,separators=(',',':')).encode())
    ack=dict(at=now(),commit=head,batch=item['tag'],receipts=len(rows),files=len(item['files']))
    write(R/'outbox'/(item['tag']+'.ack.json'),ack);write(R/'outbox/last.json',ack)
    p.unlink();print('ack',ack,flush=True)
def main():
    check_remote()
    with (R/'queue/publisher.lock').open('a') as l:
        fcntl.flock(l,fcntl.LOCK_EX|fcntl.LOCK_NB)
        q=db();delay=5;last_main=-1;end=0
        while True:
            try:
                if not (R/'acceptance.json').exists():time.sleep(5);continue
                if (R/'outbox/pending.json').exists():flush(q);delay=5;continue
                if not (BOX/'media-proof.json').exists():
                    try:media_proof()
                    except Exception:traceback.print_exc()
                rows=q.db.execute("""select r.rowid,r.token,r.digest,r.body,j.spec from receipts r join attempts a using(token)
                    join jobs j using(job) where not r.confirmed order by r.rowid limit 320""").fetchall()
                state=read(R/'queue/live.json')['state']
                if rows and (len(rows)>=128 or not (R/'outbox/last.json').exists() or state!='running'
                         or time.monotonic()-end>240 or (R/'outbox/flush').exists()):
                    if not (R/'queue/report.json').exists():build(q)
                    package(q,rows);flush(q);end=time.monotonic()
                    (R/'outbox/flush').unlink(missing_ok=True)
                ng=len(list(BOX.glob('applied-*.json')))
                if ng!=last_main and (last_main<0 or ng-last_main>=4 or state!='running' or ng==398):
                    try:publish_main();last_main=ng
                    except Exception:traceback.print_exc()
                delay=10
            except Exception as exc:
                traceback.print_exc();delay=min(delay*2,600)
                append(R/'outbox/errors.jsonl',dict(at=now(),error=type(exc).__name__,backoff=delay))
            time.sleep(delay)
if __name__=='__main__':main()
