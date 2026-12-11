"""D54 only. Separate ref for verified, content-addressed immutable media and recovery maps."""
import os, json, csv, hashlib, subprocess, time, fcntl, sys, zipfile, shutil, re
from pathlib import Path
from scripts.mm08.io8 import REPO, read, write, now, sha, key, atomic, append, seal
from scripts.mm09.common import R as M9, OLD as M8, M7, git
from scripts.mm10.storage_check import MEDIA, GROUP, check_receipts
from scripts.mm08 import ship_server as ship
from scripts.analysis.mm08_storage import local_digest, remove_verified
ROOT=M9.parent/'mm10-replan-20261211'
BOX=ROOT/'storage'
REPO_ID='kaiwen123-yang/dog-and-arm'
REMOTE='https://github.com/'+REPO_ID+'.git'
REF='refs/heads/mm10-recovery-20261211'
BASE='9cd345d3ab0e918caee43d74b663463f9db41166'
TAG='mm08-recovery-20261210'
TOKEN=Path('/root/.config/dog-and-arm/release-token')
RID=476503110
def push(*args):
    env={k:v for k,v in os.environ.items() if not k.startswith('GIT_CONFIG_')}
    return subprocess.check_output(['git',*args],env=env,text=True,cwd=REPO).strip()
def check_remote():
    assert git('config','--get','remote.origin.url')=='ssh://git@ssh.github.com:443/'+REPO_ID+'.git'
def refresh():
    git('fetch','--no-tags','--filter=blob:none',REMOTE,'refs/heads/main:refs/remotes/mm10-read/main')
    rev=git('rev-parse','refs/remotes/mm10-read/main')
    raw=git('show',rev+':results/multimodal/mm08_20261210/storage/release-receipts.json')
    r=json.loads(raw)
    g=read(GROUP)
    assert g==read(ship.S/'groups.json') and r['batches']>=144
    assert len({a['index'] for a in r['receipts']})==r['batches']
    for e in r['receipts']:
        assert key(g[e['index']])==e['group'] and e['verified'] and e['sha256']==e.get('readback_sha256',e.get('github_digest','').removeprefix('sha256:'))
        assert read(ship.S/'done'/('%04d.json'%e['index']))['sha256']==e['sha256']
    write(BOX/'main.json',dict(at=now(),tip=rev,batches=r['batches'],removed=r['removed'],bytes=r['source_logical_bytes_removed']))
    return r
def deliver(paths,msg):
    check_remote()
    with (BOX/'git.lock').open('a') as l:
        fcntl.flock(l,fcntl.LOCK_EX)
        tip=push('ls-remote','--heads','origin',REF)
        parent=tip.split()[0] if tip else BASE
        if tip:git('fetch','--no-tags','--filter=blob:none',REMOTE,REF)
        env=dict(os.environ,GIT_INDEX_FILE=str(BOX/'assets.index'))
        def cmd(*a,data=None):
            return subprocess.check_output(['git',*a],env=env,input=data).decode().strip()
        cmd('read-tree',parent)
        old={r.split('\t')[1]:r.split()[2] for r in cmd('ls-tree','-r',parent,'results/recovery/mm10').splitlines()}
        lines=[];sent=0
        for name,(p,h) in paths.items():
            assert name.startswith('results/recovery/mm10/') and '..' not in name and sha(p)==h
            blob=cmd('hash-object','-w','--',str(p))
            if name in old:
                assert old[name]==blob
                continue
            lines.append('100644 '+blob+'\t'+name+'\n');sent+=p.stat().st_size
        if lines:
            cmd('update-index','--index-info',data=''.join(lines).encode())
            head=cmd('commit-tree',cmd('write-tree'),'-p',parent,'-m',msg)
            push('push','origin',head+':'+REF)
        else:head=parent
        assert push('ls-remote','--heads','origin',REF).split()[0]==head
        git('fetch','--no-tags','--filter=blob:none',REMOTE,REF)
        for name,(p,h) in paths.items():
            raw=subprocess.check_output(['git','show',head+':'+name])
            assert hashlib.sha256(raw).hexdigest()==h and len(raw)==p.stat().st_size
        return head,sent
def media():
    import collections
    if (BOX/'media-complete.json').exists():return
    pending=collections.defaultdict(list)
    with MEDIA.open() as f:
        for r in csv.DictReader(f):
            for tag,fn in [('mp4','movie.mp4'),('loads_npz','loads.npz')]:
                if int(r[tag+'_same_hash_published']):continue
                pending[r[tag+'_sha256']].append('jobs/'+r['film_job']+'/'+fn)
    assert len(pending)==894
    assets=read(BOX/'github-assets.json')
    digests={a['digest'].split(':')[-1] for a in assets if a.get('digest')}
    assert not (set(pending)&digests)
    branches=push('ls-remote','--heads','origin').splitlines()
    refs=[r.split()[1] for r in branches if r.split()[1]!=REF]
    git('fetch','--no-tags','--filter=blob:none',REMOTE,*[f'{b}:refs/remotes/mm10-scan/{b[11:]}' for b in refs])
    known={}
    for b in refs:
        tip=git('rev-parse','refs/remotes/mm10-scan/'+b[11:])
        for row in git('ls-tree','-r',tip).splitlines():
            if '\t' in row:
                info,name=row.split('\t',1);known[info.split()[2]]=(tip,name)
    maps=[];prefix='results/recovery/mm10/'
    for digest,aliases in sorted(pending.items()):
        p=M9/aliases[0]
        assert p.resolve()==p and p.is_relative_to(M9/'jobs') and not p.is_symlink() and sha(p)==digest
        assert all(sha(M9/a)==digest for a in aliases)
        oid=git('hash-object',str(p))
        dest=prefix+'mm09/'+digest+p.suffix
        maps.append(dict(sha256=digest,bytes=p.stat().st_size,source=aliases,blob=oid,location=known.get(oid,[None,dest])))
    for k in range(0,len(maps),48):
        ack=BOX/f'media-{k:04}.json'
        if ack.exists():continue
        group=maps[k:k+48];path=BOX/f'aliases-{k:04}.json'
        write(path,group)
        payload={x['location'][1]:(M9/x['source'][0],x['sha256']) for x in group if x['location'][0] is None}
        payload[prefix+path.name]=(path,sha(path))
        head,sent=deliver(payload,'MM09 原片与波形按内容核验 %d–%d'%(k+1,k+len(group)))
        receipt=dict(at=now(),commit=head,unique=len(group),logical=sum(x['bytes'] for x in group),
             payload_bytes=max(0,sent-path.stat().st_size) if sent else 0,git_bytes=sent,source_removed=0)
        write(ack,receipt);print(receipt,flush=True)
    rows=[read(p) for p in BOX.glob('media-*.json') if p.stem[6:].isdigit()]
    assert sum(r['unique'] for r in rows)==894
    write(BOX/'media-complete.json',dict(at=now(),unique=894,uploaded=sum(x['payload_bytes'] for x in rows),verified=sum(x['logical'] for x in rows),retained='MM09 replay inputs'))
def referenced(x):
    p=M7/x['path'];old=ship.refs()
    if str(p) in old or x['sha256'] in old:return 'protected MM07/MM08 checkpoint, open fd or mapping'
    if x['sha256'] in {a['sha256'] for a in read(ship.PLAN/'storage_index.json')['minimum_protected']}:return 'protected model'
    if (ROOT/'KEEP').exists() or (ship.S/'HOLD').exists():return 'hold'
    if p.stat().st_nlink!=1:return 'linked'
    if not (ROOT/'dependencies.json').exists():return 'not registered yet'
    # Only the old explicitly unreferenced deploy whitelist is eligible. No parent or replay input.
    keys=[str(p).encode(),x['path'].encode(),x['sha256'].encode()]
    files=[ROOT/'dependencies.json',M9/'lock.json',M9/'queue/live.json',M9/'nodes.json',M9/'preflight.json',M8/'queue/live.json']
    for base in (ROOT/'queue',ROOT/'pins',ROOT/'seals',ROOT/'plans',M9/'seals',M9/'decisions',M8/'plans',M8/'advance/models',REPO/'results/planning/mm10_replan_20261211',REPO/'scripts/mm10'):
        files.extend(f for f in base.rglob('*') if f.suffix in ('.json','.py','.yaml','.txt') and f.is_file())
    if any(any(k in raw for k in keys) for raw in (f.read_bytes() for f in files if f.is_file())):return 'registered path or digest'
    import sqlite3
    for base in [M9,ROOT]:
        db=base/'state.sqlite'
        if not db.exists():continue
        with sqlite3.connect(db.as_uri()+'?mode=ro',uri=True) as q:
            if q.execute('select 1 from jobs where instr(spec,?) or instr(spec,?) limit 1',(x['path'],x['sha256'])).fetchone():return 'job reference'
    for f in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            if any(k in f.read_bytes() for k in keys):return 'process argument'
        except (FileNotFoundError,ProcessLookupError):pass
    return None
def api(url,body=None,binary=False):
    import urllib.request, urllib.parse
    assert urllib.parse.urlsplit(url).hostname in ('api.github.com','uploads.github.com')
    req=urllib.request.Request(url,data=body,headers={'User-Agent':'dog-and-arm-recovery','Accept':'application/octet-stream' if binary else 'application/vnd.github+json','Content-Type':'application/octet-stream'})
    if TOKEN.is_file():
        assert TOKEN.resolve()==TOKEN and TOKEN.stat().st_mode&0o077==0 and TOKEN.stat().st_uid==os.getuid()
        req.add_unredirected_header('Authorization','Bearer '+TOKEN.read_text().strip())
    elif body is not None:raise PermissionError('Release upload credential unavailable')
    with urllib.request.urlopen(req,timeout=180) as f:
        assert f.geturl().startswith('https://')
        return f.read() if binary else json.load(f)
def stage(i):
    g=read(ship.S/'groups.json')[i]
    target=ship.S/'stage'/g['name']
    assert not (ship.S/'HOLD').exists()
    assert g==read(GROUP)[i] and not (ship.S/'done'/f'{i:04}.json').exists()
    if not target.exists():ship.stage(i,g)
    m=read(ship.S/'manifests'/f'{i:04}.json')
    assert sha(target)==m['sha256'] and target.stat().st_size==m['bytes'] and m['group']==key(g) and m['index']==i
    with zipfile.ZipFile(target) as z:
        assert len(z.infolist())==1+len(g['files']) and json.loads(z.read('manifest.json'))['files']==g['files']
        for x in g['files']:ship.verify_model(z.read(x['path']),x)
    return m,g,target
def authenticate(m,a):
    assert a['name']==m['name'] and a['state']=='uploaded' and a['size']==m['bytes'] and int(a['id'])>0
    assert a['browser_download_url']=='https://github.com/'+REPO_ID+'/releases/download/'+TAG+'/'+m['name']
    if a.get('digest'):
        assert a['digest']=='sha256:'+m['sha256']
        return dict(github_digest=a['digest'],proof='github_digest')
    b=api(f"https://api.github.com/repos/{REPO_ID}/releases/assets/{a['id']}",binary=True)
    assert len(b)==m['bytes'] and hashlib.sha256(b).hexdigest()==m['sha256']
    return dict(readback_sha256=m['sha256'],proof='download')
def retire(i,a,uploaded,proof=None):
    m,g,target=stage(i)
    confirmed=authenticate(m,a)
    if proof:assert proof==confirmed
    rec=m|confirmed|dict(verified=True,release_id=RID,tag=TAG,url=a['browser_download_url'],asset_id=a['id'],uploaded_this_run=uploaded)
    mapping=BOX/f'map-{i:04}.json';seal(mapping,dict(asset=rec,sources=g['files'],member='path',base='mm07-20261203'))
    head,_=deliver({'results/recovery/mm10/'+mapping.name:(mapping,sha(mapping))},'MM07 恢复映射与远端本体核验 %04d'%i)
    refresh()
    before=shutil.disk_usage(ROOT).free
    with (ROOT/'dependencies.lock').open('a') as lock,ship.db() as db:
        fcntl.flock(lock,fcntl.LOCK_EX)
        events=ship.S/'events.jsonl'
        prior=[json.loads(s) for s in events.read_text().splitlines() if json.loads(s).get('index')==i]
        done={x['path'] for x in prior if x['state']=='removed'}
        for x in g['files']:
            if x['path'] in done:continue
            p,ident=ship.claim(x,db)
            reason=referenced(x)
            if reason:raise RuntimeError('retained '+x['path']+' '+reason)
            assert local_digest(p,ident)==x['sha256']
            meta=dict(**x,at=now(),asset=m['name'],index=i,asset_id=a['id'],mapping=head,identity=list(ident))
            assert not referenced(x)
            append(events,meta|dict(state='verified_before_remove'))
            remove_verified(*ship.location(x['path']),ident,x['sha256'])
            assert not p.exists()
            append(events,meta|dict(state='removed'))
    rec.update(at=now(),mapping=head,removed=len(g['files']),logical_bytes_removed=sum(x['bytes'] for x in g['files']),retained=[],free_before=before,free_after=shutil.disk_usage(ROOT).free)
    write(BOX/f'applied-{i:04}.json',rec)
    write(ship.S/'done'/f'{i:04}.json',rec)
    assert target.resolve()==target and sha(target)==m['sha256']
    target.unlink()
    print('retired',i,head,rec['logical_bytes_removed'],flush=True)
def transfer():
    with (ship.S/'publish.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        r=refresh()
        i=next((k for k in range(542) if not (ship.S/'done'/f'{k:04}.json').exists()),None)
        if i is None:return 'complete'
        relay=BOX/f'relay-{i:04}.json'
        if not relay.exists() and not TOKEN.is_file():return 'release_auth_pending'
        m,g,target=stage(i)
        if relay.exists():
            # The authenticated relay has read the asset from GitHub and sent its response over SSH.
            item=read(relay);a=item['asset']
            assert item['release_id']==RID and item['sha256']==m['sha256'] and a.get('digest')
            retire(i,a,item['uploaded'])
        else:
            root=f'https://api.github.com/repos/{REPO_ID}/releases'
            rel=api(root+'/'+str(RID));assert rel['tag_name']==TAG and rel['id']==RID
            assets=[]
            for pg in range(1,10):
                rows=api(root+f'/{RID}/assets?per_page=100&page={pg}');assets.extend(rows)
                if len(rows)<100:break
            a=next((v for v in assets if v['name']==m['name']),None)
            created=a is None
            if created:
                assert not any(x.get('digest')=='sha256:'+m['sha256'] for x in assets)
                a=api(f"https://uploads.github.com/repos/{REPO_ID}/releases/{RID}/assets?name="+m['name'],target.read_bytes())
            fresh=api(root+'/assets/'+str(a['id']))
            assert fresh['id']==a['id']
            retire(i,fresh,created)
    return 'progress'
def service(kind):
    with (BOX/(kind+'.lock')).open('a') as lf:
        fcntl.flock(lf,fcntl.LOCK_EX|fcntl.LOCK_NB);delay=5
        while True:
            try:
                if kind=='media':media();return
                status=transfer();write(BOX/'release-status.json',dict(at=now(),status=status))
                if status=='complete':return
                delay=5 if status=='progress' else 45
            except Exception as e:
                import traceback
                traceback.print_exc()
                write(BOX/(kind+'-error.json'),dict(at=now(),kind=type(e).__name__,detail=str(e)[:200]))
                delay=min(delay*2,900)
            time.sleep(delay)
if __name__=='__main__':service(sys.argv[1])
