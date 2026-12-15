"""Post-hoc strong arm comparator. Paired on environment and physical approach history."""
from confirm90 import *
if __name__=='__main__':
    with restrict():
        setup(Reserve)
        spec=load('delivery/confirmation_design.json')['batches']['confirm'][1::2]
        assert len(spec)==12 and all(g['opts']==FINAL for g in spec)
        jobs=[dict(j,group='armcontrol',wheels=False,posture=False) for j in spec]
        rows=runset('armcontrol',jobs,INPUTS+['src/park90.py'])
        for r in rows:
            b=load('receipts/'+r['id'].replace('armcontrol-','final-')+'.json')
            assert r['initial']==b['initial'] and r['opening']==b['opening'] and r['prefix']==b['prefix']
            assert r['case']['env']==b['case']['env']
        check('armcontrol',rows)
