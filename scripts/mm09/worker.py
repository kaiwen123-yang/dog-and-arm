"""Workers are fed tokens, never own a scheduler. Survive parent EOF through settlement."""
import traceback,faulthandler,signal,importlib
from scripts.mm09.common import *
HANDLERS={'native':('native','run'),'fit':('student','train'),'video':('video','render'),
 'calibrate':('diagnostics','calibrate'),'diagnose':('diagnostics','diagnose'),
 'visionfit':('vision','fit'),'pair':('specialist','pair'),'ppo':('specialist','train'),
 'residual':('residual','fit')}
def verify(r):
    d=dst(r['name'])
    assert r['run']==ID and r['protocol']==REG and r['paid']>=0
    for name,h in r['files'].items():
        if sha(d/name)!=h:raise ValueError('artifact mismatch '+str(d/name))
    if r['kind']=='native':
        assert r['physical_commands']==0 and r['decisions']>0 and r['substeps']<=r['decisions']*10
    if r['kind']=='fit':assert r['actor_sha']==r['files']['deploy.pt'] and r['reloaded']
def reconcile(q,name,token,exited=False):
    d=dst(name);path=d/'result.json'
    spec,attempt=q.db.execute('SELECT spec,num FROM jobs JOIN attempts USING(job) WHERE token=?',(token,)).fetchone()
    j=json.loads(spec)
    if path.exists():
        row=read(path)
        if row['token']==token:
            verify(row);q.settle(token,row['paid'],'done',sha(path),row['secondary']);return
    err=d/(token+'.fault.json')
    if not err.exists():
        assert exited
        emit(err,error='confirmed process exit without a complete receipt',sig='exit-'+j['kind'],uncertain=True,
             paid=j['bound'],secondary=j.get('aux',[None,0])[1],steps=None)
    failure=read(err)
    # No new attempt for confirmation. A lost receipt spends its entire reservation.
    verdict='failed' if j.get('permit') or attempt%3==0 else 'retry'
    q.settle(token,failure['paid'],verdict,sha(err),failure['secondary'])
    append(R/'queue/faults.jsonl',dict(name=name,token=token,attempt=attempt,verdict=verdict,**failure))
def run(q,token):
    spec,attempt,owner=q.db.execute('SELECT spec,num,owner FROM jobs JOIN attempts USING(job) WHERE token=? AND paid IS NULL',(token,)).fetchone()
    j=json.loads(spec);name=j['name'];d=dst(name);d.mkdir(parents=True,exist_ok=True)
    assert ident()==json.loads(owner) and j['run']==ID and j['protocol']==REG
    seal(d/'job.json',j);j['attempt']=(attempt-1)%3+1
    begin=now();cost=dict(paid=0,steps=0,secondary=0)
    try:
        mod,fn=HANDLERS[j['kind']]
        func=getattr(importlib.import_module('scripts.mm09.'+mod),fn)
        row=func(j,d,cost)
        assert cost['paid']<=j['bound'] and cost['secondary']<=j.get('aux',[None,0])[1]
        files={p.name:sha(p) for p in d.iterdir() if p.is_file() and not p.name.startswith('.') and
               p.name not in ('progress.json','result.json') and not p.name.endswith('.fault.json')}
        item=dict(row,run=ID,name=name,protocol=REG,token=token,kind=j['kind'],lane=j['lane'],pool=j['pool'],
                  owner=json.loads(owner),begin=begin,at=now(),files=files,code=digest_code(),registered_code=j['code'],attempt=attempt,**cost)
        verify(item);write(d/'result.json',item)
    except Exception as e:
        traceback.print_exc()
        sig=key([j['kind'],j.get('mode'),type(e).__name__,str(e)[:110]])
        unknown=j['kind'] in ('ppo','pair','residual') and not cost['paid']
        if unknown:cost.update(paid=j['bound'],secondary=j.get('aux',[None,0])[1])
        emit(d/(token+'.fault.json'),error=type(e).__name__+' '+str(e)[:350],sig=sig,
             uncertain=unknown,trace=traceback.format_exc()[-1500:],**cost)
    reconcile(q,name,token)
def main():
    faulthandler.register(signal.SIGUSR1)
    q=db()
    for line in sys.stdin:
        token=line.strip()
        if token:run(q,token)
    q.close()
if __name__=='__main__':main()
