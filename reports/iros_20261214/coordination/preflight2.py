"""D54 matched development retest after observing overload under 60 ms delay."""
from pool54 import job,save,now,runset,restrict
from preflight import FILES,verify_pairs
from guarded import install

if __name__=='__main__':
    install()
    with restrict():
        for name,items in [
            ('recheck',[(6,'sustain','GE'),(6,'release','GE'),(4,'quiet','GE'),
                        (4,'quiet','GA'),(0,'assist','GE'),(83,'quiet','GE')]),
            ('recheck2',[(6,'sustain','Gstructured'),(6,'release','Gstructured'),(4,'quiet','Gstructured'),
                        (6,'release','GA'),(6,'sustain','GA'),(83,'quiet','GA')])]:
            rows=runset(name,[job(i,p,l,group=name) for i,p,l in items],
                         FILES+['src/guarded.py','src/preflight.py','src/preflight2.py'])
            pairs=verify_pairs(rows)
            assert pairs
            save('delivery/'+name+'.gate.json',dict(at=now(),pairs=pairs,strict=sum(r['pass_strict'] for r in rows)))

