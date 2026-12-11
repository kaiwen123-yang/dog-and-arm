"""Optional one-shot authenticated HTTPS transport for already authorized recovery groups.
Never sends a local credential to the server, changes receipts, or deletes files.
"""
import hashlib,json,sys,subprocess,urllib.request,urllib.parse,time
R='/root/autodl-tmp/mm10-replan-20261211'
D='/root/autodl-tmp/dog-and-arm-mm10-replan'
S='/root/autodl-tmp/mm08-20261210/storage/release-v1'
rid=476503110
repo='kaiwen123-yang/dog-and-arm'
def remote(cmd,data=b''):
    return subprocess.check_output(['ssh','-T','-o','BatchMode=yes','-o','ServerAliveInterval=30','d54',cmd],input=data)
def gh(path):
    return json.loads(subprocess.check_output(['gh','api',f'repos/{repo}/'+path]))
def upload(name,content):
    url=f'https://uploads.github.com/repos/{repo}/releases/{rid}/assets?name='+urllib.parse.quote(name)
    req=urllib.request.Request(url,data=content,headers={'User-Agent':'mm10-recovery','Content-Type':'application/octet-stream'})
    token=subprocess.check_output(['gh','auth','token','--hostname','github.com'],text=True).strip()
    req.add_unredirected_header('Authorization','Bearer '+token)
    with urllib.request.urlopen(req,timeout=300) as f:return json.load(f)
def run(i):
    assert 144<=i<542
    path=f'{R}/storage/relay-{i:04}.json'
    check=remote(f'if test -f {S}/done/{i:04}.json || test -f {path}; then echo skip; fi').strip()
    if check:return
    code=f"""from scripts.mm10.transport import *
with (ship.S/'publish.lock').open('a') as f:
    fcntl.flock(f,fcntl.LOCK_EX)
    refresh()
    assert not TOKEN.exists()
    assert not any(j<i and not (ship.S/'done'/('%04d.json'%j)).exists() and not (BOX/('relay-%04d.json'%j)).exists() for j in range(144,i))
    assert len(list((ship.S/'stage').glob('*.zip'))) < 2 or (ship.S/'stage'/read(GROUP)[i]['name']).exists()
    print(json.dumps(stage(i)[0]))""".replace('with (ship.S/',f'i={i}\nwith (ship.S/')
    m=json.loads(remote(f'cd {D} && source /etc/network_turbo >/dev/null 2>&1 && PYTHONPATH=$PWD:$PWD/scripts /root/autodl-tmp/.mm04-py312/bin/python -',code.encode()))
    name=m['name']
    assert name.startswith('mm07-') and name.replace('-','').replace('.','').isalnum()
    rows=gh(f'releases/{rid}')
    assert rows['tag_name']=='mm08-recovery-20261210'
    assets=[a for page in json.loads(subprocess.check_output(['gh','api','--paginate','--slurp',f'repos/{repo}/releases/{rid}/assets?per_page=100'])) for a in page]
    a=next((v for v in assets if v['name']==name),None)
    created=a is None
    if created:
        assert not any(v.get('digest')=='sha256:'+m['sha256'] for v in assets)
        b=remote('cat '+S+'/stage/'+name)
        assert hashlib.sha256(b).hexdigest()==m['sha256'] and len(b)==m['bytes']
        a=upload(name,b);del b
    fresh=gh('releases/assets/'+str(a['id']))
    assert fresh['name']==name and fresh['state']=='uploaded' and fresh['size']==m['bytes'] and fresh['digest']=='sha256:'+m['sha256']
    meta={k:fresh[k] for k in ('id','name','state','size','digest','browser_download_url')}
    x=dict(asset=meta,release_id=rid,uploaded=created,sha256=m['sha256'])
    remote('umask 077; cat > '+path+'.tmp && mv '+path+'.tmp '+path,json.dumps(x).encode())
    print('verified',i,fresh['id'],fresh['size'],created,flush=True)
if __name__=='__main__':
    for i in map(int,sys.argv[1:]):run(i)
