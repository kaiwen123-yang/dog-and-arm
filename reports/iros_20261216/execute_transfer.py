"""Validate the original registration unchanged, normalizing only JSON's representation of tuples."""
import transfer16 as t
from midrun import f,P,patch,fcntl,base_save
assert __debug__
if __name__=='__main__':
    f.integrity()
    t.sets=[list(option) for option in t.sets]
    assert P('delivery/transfer-registry.json').is_file()
    spec=t.freeze()
    assert f.read('delivery/mid.done.json')['winner']==spec['source_winner']
    assert P('delivery/hand.done.json').is_file()
    with P('transfer.lock').open('a') as lock,patch.object(f,'save',t.alt_save):
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        f.boot(t.MidArc)
        data=[]
        for stage,arr in spec['samples'].items():
            rows=f.wave(stage,arr,t.FILES+['src/transfer16.py','src/execute_transfer.py'],t.check)
            f.save('delivery/'+stage+'.pairs.json',t.compare(list(rows.values())))
            data.extend(rows.values())
        bytag={k:t.compare([r for r in data if pred(r['env'])])for k,pred in
              [('local',lambda x:x<725),('broader',lambda x:x>=725),('all',lambda x:True)]}
        f.save('delivery/transfer.done.json',dict(at=f.now(),n=192,winner=spec['source_winner'],panels=bytag,training=0))
