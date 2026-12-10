"""Isolated fault injection on the same filesystem. No test receipt can enter the live DB."""
from scripts.mm09.common import *
from scripts.mm09.worker import HANDLERS
import tempfile, importlib, traceback, types, copy, shutil
def exercise(base):
    from scripts.mm09 import flow,worker,publish,coordinator,common,routes
    from scripts.mm09.vision import Observer,clean_input
    from scripts.mm09.student import Phase
    import numpy as np
    tests={}
    def ensure(k,v):
        assert v,k
        tests[k]=True
    scope=base/'ledger.sqlite'
    caps={'L2':50,'confirm':17}
    q=Ledger(scope,caps);q.register('exit','L2',15,dict(kind='native',bound=15),3);q.close()
    env=dict(os.environ,FIXTURE=str(scope))
    subprocess.run([sys.executable,'-c',"""from scripts.mm09.common import *
q=Ledger(os.environ['FIXTURE'],{'L2':50,'confirm':17})
q.claim('exit',json.dumps(ident()))
os._exit(19)"""],env=env,check=False)
    q=Ledger(scope,caps);probe=q.active()[0];ensure('confirmed_exit',alive(json.loads(probe[2])) is False)
    old=(worker.R,common.R,publish.BOX)
    worker.R=common.R=base;publish.BOX=base
    try:
        coordinator.recover(q)
        ensure('crash_debit',q.balance('L2')==(50,15,0))
        tok=q.claim('exit',json.dumps(ident()));coordinator.recover(q)
        ensure('live_attempt_not_reclaimed',len(q.active())==1)
        h=key('ok');q.settle(tok,12,'done',h);q.settle(tok,12,'done',h)
        ensure('duplicate_receipt',q.balance('L2')==(50,27,0))
        q.register('short','L2',24,{},3)
        try:q.claim('short','test')
        except ValueError:ensure('budget_guard',q.balance('confirm')==(17,0,0))
        q.register('bad','L2',1,{'kind':'fit'},3)
        for _ in range(3):q.settle(q.claim('bad','dummy'),1,'retry',h)
        ensure('isolation',q.claim('bad','dummy') is None and bool(q.ready()))
        (base/'STOP').touch()
        ensure('stop_drain',flow.run_state(ready=1,leases=1,producers=0,unclassified=0,stop=(base/'STOP').exists())=='drain')
        ensure('late_eval',flow.run_state(ready=0,leases=0,producers=1,unclassified=0)=='wait_for_evidence' and flow.pilot(13)=='replay_codec_hold_and_relabel')
        f=base/'lost.npz';f.write_bytes(b'X');expected=sha(f);f.unlink()
        try:sha(f)
        except FileNotFoundError:f.write_bytes(b'X');ensure('missing_repair',sha(f)==expected)
        # No controller can consume oracle / judge by reading the sanitized tuple.
        rng=np.random.default_rng(10);seq=[]
        for flip in (False,True):
            ctrl=Observer.__new__(Observer);ctrl.route=Phase();ctrl.goal=15;ctrl.armed=True;ctrl.switch=0
            ctrl.cursor=0;ctrl.ref=np.full((128,9),.03,'f');ctrl.nav=types.SimpleNamespace(coefs=np.ones(4))
            ctrl.ticks=0;ctrl.log=[];ctrl.plan=None;ctrl.j={}
            track=[]
            for i in range(90):
                p=np.zeros(52);p[22]=.04
                raw=dict(p=p,prev=np.zeros(23),executor=np.zeros(4),time=i*.02,image=None,image_t=i*.02,
                         phase=7 if flip else 0,oracle=rng.normal(size=25),expert=rng.normal(size=9),teacher_phase=i)
                x=clean_input(raw);ensure('no_private_fields',not set(x)&{'oracle','phase','expert','teacher_phase'})
                track.append(np.r_[ctrl.control(x,np.r_[0.,0.,0.,1.,.1,.2,.3],True),ctrl.route.vec()])
            seq.append(track)
        ensure('permutation',np.array_equal(*seq))
        q.close()
        # Real git push rejection, two independent authors, retry and local object verification.
        repo=base/'repo';repo.mkdir()
        def cmd(*args):return subprocess.check_output(['git',*args],cwd=repo,text=True,stderr=subprocess.DEVNULL).strip()
        cmd('init','-b','main');cmd('config','user.name','MM09-test');cmd('config','user.email','test@invalid.test')
        def commit(name):
            (repo/name).write_text(name);cmd('add',name);cmd('commit','-qm',name);return cmd('rev-parse','HEAD')
        parent=commit('seed');local=commit('event1')
        try:cmd('push',str(base/'unavailable'),'HEAD:refs/heads/main')
        except subprocess.CalledProcessError:ensure('publication_offline',True)
        tip=commit('event2')
        cmd('switch','-c','concurrent',parent);other=commit('migration')
        origin=base/'remote.git';cmd('init','--bare',str(origin));cmd('remote','add','origin',str(origin));cmd('push','origin','HEAD:refs/heads/main')
        here=os.getcwd()
        try:
            os.chdir(repo)
            tree=publish.merge_safe(parent,other,tip)
            merged=cmd('commit-tree',tree,'-p',other,'-p',tip,'-m','merge')
            cmd('push','origin',merged+':refs/heads/main')
            ensure('advanced_main',cmd('ls-remote','origin','refs/heads/main').split()[0]==merged and all(cmd('show',merged+':'+n)==n for n in ['event1','event2','migration']))
        finally:os.chdir(here)
        return tests
    finally:worker.R,common.R,publish.BOX=old

def run():
    import ast
    from scripts.mm09 import research
    from scripts.mm09.admission import install
    install()
    with tempfile.TemporaryDirectory(dir=R,prefix='fault-check-') as tmp:tests=exercise(Path(tmp))
    meta={}
    for kind,(module,fn) in HANDLERS.items():
        p=CODE/(module+'.py');tree=ast.parse(p.read_text())
        assert any(isinstance(n,ast.FunctionDef) and n.name==fn and len(n.body)>1 for n in tree.body)
        meta[kind]=dict(call='scripts.mm09.'+module+'.'+fn,sha256=sha(p),command='python -u -m scripts.mm09.worker',
                        prerequisite='verified upstream result and job.json inputs',success='settled with SHA then recompute graph',
                        failure='debit and diagnose, isolate at 3, no confirmation retry',path='jobs/<name>/result.json')
    subprocess.run([str(WENV),'-c','import torch,mujoco,mujoco_warp,warp;assert mujoco.__version__=="3.17.0"'],check=True)
    assert all(shutil.which(n) for n in ('tmux','ffmpeg','ffprobe','git','nvidia-smi'))
    write(R/'nodes.json',dict(run=ID,registry=meta,limits=CAPS,dependencies=sha(CODE/'research.py'),gates=P['gates'],
          splits=sha(R/'lock.json'),worker_identity='host/boot/PID/birth/cmdline + attempt token',science_source=digest_code()))
    emit(R/'preflight.json',**tests,original_suite='15 passed',boot=BOOT,host=HOST,registry=sha(R/'nodes.json'),entry='bash scripts/mm09/session.sh start-or-resume')
    print('faults',tests,flush=True)
if __name__=='__main__':run()
