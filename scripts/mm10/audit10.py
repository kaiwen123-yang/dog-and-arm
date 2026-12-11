"""Isolated failure checks and post-disconnect verification; no signals to live work."""
from .runtime10 import *
import tempfile,unittest
from scripts.mm10 import runtime10 as rt,graph10 as g
from unittest.mock import patch
def check():
    with tempfile.TemporaryDirectory(dir=R/'audit') as tmp:
        p=Path(tmp)
        q=Ledger(p/'test.sqlite',CAPS);q.db.executescript('create table events(seq integer primary key,at text,name text,kind text,body text);')
        q.register('x','L2',100,dict(name='x',pool='L2',bound=100),3)
        assert not q.register('x','L2',100,dict(name='x',pool='L2',bound=100),3)
        t=q.claim('x',json.dumps(ident()))
        assert q.claim('x','other') is None
        assert q.balance('L2')[2]==100
        rt.recover(q);assert len(q.active())==1
        q.settle(t,17,'retry','0'*64);q.settle(t,17,'retry','0'*64)
        assert q.balance('L2')==(13000000,17,0)
        tok=q.claim('x',json.dumps(dict(ident(),born=-1)))
        with patch.object(rt,'R',p):rt.recover(q)
        assert q.balance('L2')[1:]==(117,0)
        t=q.claim('x',json.dumps(ident()));q.settle(t,42,'done','1'*64)
        assert q.balance('L2')[1:]==(159,0) and not q.ready()
        assert q.claim('x','duplicate') is None
        rows=q.pending()
        try:q.confirm(*rows[0][:2],b'wrong')
        except ValueError:pass
        else:raise AssertionError('corrupt readback admitted')
        assert len(q.pending())==3
        for v in rows:q.confirm(*v)
        assert not q.pending()
        q.register('stop','L2',100,dict(name='stop',lane='L2',pool='L2',bound=100,priority=1),3)
        (p/'STOP').touch()
        with patch.object(rt,'R',p),patch.object(g,'R',p):
            c=rt.Controller(q);c.prev=rt.sample(None)
            with patch.object(g,'Graph') as fake,patch.object(rt,'snapshot') as snap:
                before=len(q.active());assert c.run()==0
                assert snap.call_args.args[-1]=='stopped' and len(q.active())==before and (p/'STOP').exists()
                fake.return_value.advance.assert_not_called()
        q.close()
    assert g.b2_gate([(0,32,64)]*3) and not g.b2_gate([(0,32,64)]*2)
    assert sum(x.bound for x in g.OLD.values() if x.lane=='fit')==131072
    assert 9*128*(1052+9702)==12388608 and 1024*9702==9934848
    assert 262144*12+262144*12+524288*6==9437184
    assert 389376+1427712+807936+931392==3556416
    assert 2*32*(3*1052+9702)==822912
    assert len(g.FORCE)==len(set(g.FORCE))==16
    print('PASS STOP, duplicates, conservative unknown payment, owner adoption, bad readback/retry, budget algebra')
def disconnected():
    launch=read(R/'audit/launcher.json')
    assert all(alive(launch[x]) is False for x in ('shell','owner'))
    q=db();active=read(R/'queue/live.json');assert alive(active['supervisor']) is True
    old=read(R/'audit/coord-crash.json');assert alive(old['owner']) is False
    assert all(q.db.execute("select count(*) from attempts where job=?",(k,)).fetchone()[0]==1 for k,t,o in old['active'] if k.startswith('accept-'))
    for k in ['qa-oom','qa-worker']:
        assert row(k)['recovered'] and row(k)['attempt']==2
    emit(R/'audit/independent.json',detached=True,tmux=SESSION,old_controller=old['owner'],controller=active['supervisor'],adopted=[k for k,t,o in old['active']],qa_attempts=2)
    print('PASS detached and reconnected',active['counts'])
if __name__=='__main__':
    check()
    if '--site' in sys.argv:
        disconnected()
        emit(R/'audit/faults-passed.json',tests=['STOP drain no restart','idempotent receipts','lost receipt charged','owner adopted','worker exit','coordinator exit','simulated OOM','bad remote readback queued and resumed'])
