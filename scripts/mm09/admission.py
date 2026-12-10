"""Install the stage-only wait at an idle MM08 command boundary. No daemon reload."""
from scripts.mm09.common import *
from scripts.mm08.runtime import mutex
old_repo=OLD.parent/'dog-and-arm-mm08'
anchor='    with mutex(S/("stream-%04d.lock"%i if op=="stream" else "publish.lock"),True):'
before='''    # MM09 only defers a new stage. Never block retry, stream, apply or status.
    if op == "stage":
        import fcntl
        gate=R.parent/"mm09-20261210/queue/science.lock"
        if gate.is_file() and not (S/"manifests"/f"{i:04}.json").exists():
            with gate.open("rb") as admission:
                fcntl.flock(admission,fcntl.LOCK_SH)
'''
def install():
    p=old_repo/'scripts/mm08/ship_server.py'
    source=(REPO/'scripts/mm08/ship_server.py').read_text()
    assert source.count(anchor)==1
    target=source.replace(anchor,before+anchor)
    (R/'queue/science.lock').touch(exist_ok=True)
    with mutex(OLD/'storage/release-v1/publish.lock'):
        if p.read_text()==target:return
        if p.read_text()!=source:raise ValueError('upstream transfer entry changed, retaining both versions')
        assert not subprocess.check_output(['git','-C',str(old_repo),'status','--porcelain','--','scripts/mm08/ship_server.py'])
        compile(target,str(p),'exec')
        old=sha(p);mode=p.stat().st_mode&0o777
        with atomic(p) as f:os.fchmod(f.fileno(),mode);f.write(target.encode())
        emit(R/'queue/migration-gate.json',prior=old,current=sha(p),scope='new stages only',installed_between_transactions=True)
def restore_idle():
    p=old_repo/'scripts/mm08/ship_server.py'
    receipt=R/'queue/migration-gate.json'
    if not receipt.exists():return
    meta=read(receipt);source=(REPO/'scripts/mm08/ship_server.py').read_bytes()
    with mutex(OLD/'storage/release-v1/publish.lock'):
        if sha(p)==meta['current'] and hashlib.sha256(source).hexdigest()==meta['prior']:
            with atomic(p) as f:os.fchmod(f.fileno(),p.stat().st_mode&0o777);f.write(source)
            emit(R/'queue/migration-restored.json',sha=sha(p))
if __name__=='__main__':install()
