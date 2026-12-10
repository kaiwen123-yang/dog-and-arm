"""Inventory published MM07 weight references and verify individual redundant exports against GitHub.

Run 'index' inside this repository. For 'verify', takes a local, execution-agent-produced JSONL
selection after checking live dependencies. A line names root-relative path, github_path,
sha256, reason, unreferenced=true, closed=true, disposable_copy=true. No glob expansion.
The default is read-only on source files. --apply is restricted to exact uploaded loose copies.
Historical archive volumes, indexes, referenced MM07 weights and active working trees are excluded.
"""
from pathlib import Path, PurePosixPath, PureWindowsPath
from contextlib import ExitStack
import argparse, hashlib, json, os, re, stat, subprocess, tempfile
from datetime import datetime, timezone

BASE=Path(__file__).resolve().parents[2]
P=BASE/'results/multimodal/mm07_20261203'
PLAN=BASE/'results/planning/mm08_20261210'
REPO='https://github.com/kaiwen123-yang/dog-and-arm.git'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def index():
    m=read(P/'manifest.json')
    assets=read(P/'F/assets.json')['files']
    bypath={f['path']:f for f in assets}
    refs={}
    for name,r in m['learner_results'].items():
        for q in r['rungs']+[r['full_recovery']]:
            fn=q.get('policy') or q['path']
            assert bypath[fn]['sha256']==q['sha256']
            refs[fn]=name
    other=[];pinned=[]
    for f in assets:
        if '/deploy-u' in f['path'] and f['path'] not in refs:other.append(f)
        else:pinned.append(f)
    for g in (P/'gates').glob('final-*.json'):
        c=read(g)['candidate']
        assert c['policy'] in refs and bypath[c['policy']]['sha256']==c['sha256']
    return dict(baseline='77a5b9d3ff68c0b93a5355285a4df1eeca489d07',manifest_entries=len(assets),
        manifest_bytes=sum(r['bytes'] for r in assets),minimum_protected=pinned,
        unclassified_deploy_count=len(other),unclassified_deploy_bytes=sum(r['bytes'] for r in other),
        protected_beyond_manifest=['F/asset-index.sqlite','data','runs','splits','components','versions','B','checkpoints','L6',
            'current model, split, optimizer, all bound environments, original media, queued jobs and cross-run dependencies'],
        status='Published metadata review only. No file classified for deletion. No live host reached by this index.')
D54=Path('/root/autodl-tmp/mm07-20261203')
H_DRIVE=Path(r'H:\dog and arm') if os.name=='nt' else Path('/mnt/h/dog and arm')
PROTECTED=re.compile(r'index|archive|volume|credential|password|secret|token|private|sqlite|manifest|resume|durable|id_rsa|id_ed25519|api[-_]?key|auth[._-]|cookie|\.part\d+|密钥|索引|分卷|目录与恢复',re.I)
DEPENDENCY=re.compile(r'^(?:data|runs?|splits|components|versions|B|L6|checkpoints?|episodes?|shards|snapshots?|ledger|resources|models?|env|venv|weights?|node_modules|__pycache__)$',re.I)

def safe(s):
    if not isinstance(s,str) or not s or any(c in s for c in '\\:*?"<>|') or any(ord(c)<32 for c in s):
        raise ValueError('unsafe path')
    p=PurePosixPath(s)
    if not p.parts or p.is_absolute() or str(p)!=s:
        raise ValueError('unsafe path')
    for x in p.parts:
        if x.startswith('.') or x.endswith((' ','.')) or PureWindowsPath(x).is_reserved():
            raise ValueError('unsafe component')
    return p

def alias(t):
    return stat.S_ISLNK(t.st_mode) or bool(getattr(t,'st_file_attributes',0)&1024)

def check_dir(p):
    t=p.lstat()
    if alias(t) or not stat.S_ISDIR(t.st_mode):
        raise ValueError('directory alias')
    for name in ('.git','.hg','.svn'):
        try:(p/name).lstat()
        except FileNotFoundError:continue
        raise ValueError('working tree')
    if (p/'HEAD').is_file() and (p/'objects').is_dir() and (p/'refs').is_dir():
        raise ValueError('bare repository')

# On Windows lstat and fstat can disagree on ctime. Compare creation time, file ID, size and last write.
def identity(t):
    if alias(t) or not stat.S_ISREG(t.st_mode) or t.st_nlink!=1 or not t.st_ino:
        raise ValueError('not single regular file')
    return (t.st_dev,t.st_ino,t.st_size,t.st_mtime_ns,(getattr(t, "st_birthtime_ns", t.st_ctime_ns) if os.name == "nt" else t.st_ctime_ns))

def local(root,rel):
    rel=safe(str(rel))
    if PROTECTED.search(str(rel)) or any(DEPENDENCY.fullmatch(k) for k in rel.parts[:-1]):
        raise ValueError('protected name')
    for d in (*reversed(root.parents),root):check_dir(d)
    p=root
    for i,x in enumerate(rel.parts):
        p=p/x
        t=p.lstat()
        if alias(t) or os.path.ismount(p) or t.st_dev!=root.stat().st_dev:
            raise ValueError('link, junction or mount')
        if i+1<len(rel.parts):check_dir(p)
    if p.resolve(strict=True)!=p:raise ValueError('aliased path')
    if p.suffix.lower() not in {'.md','.txt','.yaml','.yml','.json','.jsonl','.csv','.log','.png','.jpg','.mp4','.pt','.py','.toml','.svg','.pdf'}:
        raise ValueError('protected file type')
    return p,identity(t)

def local_digest(p,expected):
    fd=os.open(p,os.O_RDONLY|getattr(os,'O_BINARY',0)|getattr(os,'O_NOFOLLOW',0)|getattr(os,'O_NONBLOCK',0))
    with os.fdopen(fd,'rb') as f:
        if identity(os.fstat(fd))!=expected:raise ValueError('changed before reading')
        prefix=f.read(128)
        if prefix.startswith(b'version https://git-lfs.github.com/spec/'):
            raise ValueError('LFS pointer')
        f.seek(0)
        sha=hashstream(f)
        if identity(os.fstat(fd))!=expected:raise ValueError('changed while reading')
        return sha

def remove_verified(root,rel,expected,sha):
    p,seen=local(root,rel)
    if seen!=expected or local_digest(p,expected)!=sha:raise ValueError('changed after Git readback')
    if os.name=='nt':
        # Exclusive Windows handle for the verified file. A busy file stays in place.
        import ctypes, msvcrt
        from ctypes import wintypes as w
        k=ctypes.WinDLL('kernel32',use_last_error=True)
        create=k.CreateFileW
        create.argtypes=[w.LPCWSTR,w.DWORD,w.DWORD,w.LPVOID,w.DWORD,w.DWORD,w.HANDLE]
        create.restype=w.HANDLE
        h=create(str(p),0x80010000,0,None,3,0x00200000,None)
        if h==w.HANDLE(-1).value:raise ctypes.WinError(ctypes.get_last_error())
        try:fd=msvcrt.open_osfhandle(h,os.O_RDONLY|os.O_BINARY)
        except BaseException:
            k.CloseHandle(w.HANDLE(h))
            raise
        with os.fdopen(fd,'rb') as f:
            if identity(os.fstat(fd))!=expected or hashstream(f)!=sha:
                raise ValueError('Windows file identity changed')
            flag=w.BOOLEAN(1)
            if not k.SetFileInformationByHandle(w.HANDLE(h),4,ctypes.byref(flag),ctypes.sizeof(flag)):
                raise ctypes.WinError(ctypes.get_last_error())
        return
    # Pin parent directories so a later path replacement cannot redirect unlink.
    with ExitStack() as stack:
        flags=os.O_RDONLY|os.O_NOFOLLOW|os.O_DIRECTORY
        fd=os.open(root,flags)
        stack.callback(os.close,fd)
        for name in rel.parts[:-1]:
            fd=os.open(name,flags,dir_fd=fd)
            stack.callback(os.close,fd)
        if local(root,rel)[1]!=expected or identity(os.stat(rel.name,dir_fd=fd,follow_symlinks=False))!=expected:
            raise ValueError('changed after audit receipt')
        os.unlink(rel.name,dir_fd=fd)

def hashstream(f):
    h=hashlib.sha256()
    while True:
        z=f.read(1024**2)
        if not z:break
        h.update(z)
    return h.hexdigest()
def verify(args):
    root=args.root.absolute()
    if root not in {D54,H_DRIVE} or root.resolve(strict=True)!=root:
        raise ValueError('unrecognized project root or alias')
    for d in (*reversed(root.parents),root):check_dir(d)
    if args.log.resolve().is_relative_to(root) or args.log.exists():
        raise ValueError('choose a new log outside source')
    selection=args.selection.resolve(strict=True)
    if selection.is_relative_to(root) or not selection.is_file():
        raise ValueError('selection must be a file outside source')
    entries=[json.loads(x) for x in selection.read_text(encoding='utf-8-sig').splitlines() if x.strip()]
    if not entries or any(not isinstance(r,dict) or not isinstance(r.get('path'),str) for r in entries):
        raise ValueError('empty or malformed selection')
    if len({r['path'].casefold() for r in entries})!=len(entries):raise ValueError('duplicate selection')
    pinned=index()['minimum_protected']
    protected={r['sha256'] for r in pinned}
    protected_paths={r['path'] for r in pinned}
    candidates={x['path']:x['sha256'] for x in read(P/'F/assets.json')['files']} if root==D54 else {}
    with tempfile.TemporaryDirectory(prefix='mm08-remote-') as td,args.log.open('x',encoding='utf-8') as out:
        # Preserve configured credential helpers, reject a rewritten verification URL.
        env={k:v for k,v in os.environ.items() if not k.startswith('GIT_')}
        env.update(GIT_TERMINAL_PROMPT='0',GIT_ALLOW_PROTOCOL='https')
        def git(*argv):return subprocess.check_output(['git','-C',td,*argv],env=env)
        git('init','--bare','--quiet','--template=');git('remote','add','origin',REPO)
        if git('remote','get-url','origin').decode().strip()!=REPO:
            raise ValueError('cannot verify exact GitHub origin')
        git('config','remote.origin.promisor','true');git('config','remote.origin.partialclonefilter','blob:none')
        git('fetch','--quiet','--no-tags','--depth=1','--filter=blob:none','origin','refs/heads/main')
        head=git('rev-parse','FETCH_HEAD').decode().strip()
        if not re.fullmatch('[0-9a-f]{40}',head):raise ValueError('invalid remote head')
        tree={os.fsdecode(x.split(b'\t',1)[1]):x.split(b'\t',1)[0].split() for x in git('ls-tree','-rz',head).split(b'\0') if x}
        for row in entries:
            rec=dict(path=row['path'],commit=head,at=datetime.now(timezone.utc).isoformat(),deleted=False)
            try:
                if (not all(row.get(k) is True for k in ('closed','unreferenced','disposable_copy'))
                        or not isinstance(row.get('reason'),str) or not row['reason'].strip()):
                    raise ValueError('missing dependency check')
                if not isinstance(row.get('sha256'),str) or not re.fullmatch('[0-9a-f]{64}',row['sha256']):
                    raise ValueError('invalid inventory digest')
                rel=safe(row['path']);remote=str(safe(row['github_path']));p,seen=local(root,rel)
                if root==D54:
                    if not re.fullmatch(r'L(?:2/[ABC]/170[1-3]|3/E[0-3])/deploy-u[0-9]{7}\.pt',str(rel)):
                        raise ValueError('not an intermediate MM07 deploy')
                    if str(p) in protected_paths or candidates.get(str(p))!=row['sha256']:
                        raise ValueError('not a sealed unreferenced MM07 asset')
                if row['sha256'] in protected:raise ValueError('protected digest')
                mode,kind,blob=tree[remote]
                if mode not in (b'100644',b'100755') or kind!=b'blob':raise ValueError('not a regular Git blob')
                sha=local_digest(p,seen)
                if sha!=row['sha256']:raise ValueError('changed after inventory')
                with subprocess.Popen(['git','-C',td,'cat-file','blob',blob.decode()],stdout=subprocess.PIPE,env=env) as proc:
                    remote_sha=hashstream(proc.stdout)
                if proc.returncode or remote_sha!=sha:raise ValueError('GitHub bytes differ or LFS pointer only')
                if local(root,rel)[1]!=seen:raise ValueError('changed during readback')
                rec.update(sha256=sha,github_path=remote,bytes=seen[2],reason=row['reason'],verified=True)
                if args.apply is True:
                    if git('ls-remote','origin','refs/heads/main').decode().split()!=[head,'refs/heads/main']:
                        raise ValueError('main advanced or unavailable')
                    out.write(json.dumps(dict(rec,action='before_unlink'),ensure_ascii=False)+'\n');out.flush();os.fsync(out.fileno())
                    remove_verified(root,rel,seen,sha)
                    rec['deleted']=True
            except (OSError,ValueError,KeyError,subprocess.CalledProcessError) as e:rec['retained_reason']=str(e)
            out.write(json.dumps(rec,ensure_ascii=False)+'\n');out.flush();os.fsync(out.fileno())
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);modes=ap.add_subparsers(dest='mode',required=True)
    a=modes.add_parser('index');a.add_argument('--out',type=Path,default=PLAN/'storage_index.json')
    a=modes.add_parser('verify');a.add_argument('--root',type=Path,required=True);a.add_argument('--selection',type=Path,required=True)
    a.add_argument('--log',type=Path,required=True);a.add_argument('--apply',action='store_true')
    args=ap.parse_args()
    if args.mode=='index':
        plan=index();args.out.parent.mkdir(parents=True,exist_ok=True)
        args.out.write_text(json.dumps(plan,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
        print('Entries:',plan['manifest_entries'],'minimum protected:',len(plan['minimum_protected']),'unclassified:',plan['unclassified_deploy_count'])
    else:verify(args)
