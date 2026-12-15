"""Reference controls, D54-only. Uses unmodified P6 and frozen COORD-02 plant."""
from pool54 import *
def verify_sources():
    for line in Path('sources.sha256').read_text().splitlines():
        h,p=line.split(None,1)
        assert sha((Path('shadow')/p).read_bytes())==h,p
    for k,h in load('../iros-coord-20261214-2026/delivery/matrix.json')['files'].items():
        assert sha(Path(k).read_bytes())==h,k
if __name__=='__main__':
    with restrict():
        verify_sources()
        tests=[job(i,'quiet','p6',d,t,'reference') for i,t,d in
          [(40,'push25','nominal'),(40,'push15','nominal'),(40,'pull60','nominal'),
           (91,'pull60','both'),(90,'pull60','both'),(91,'push15','both')]]
        rows=runset('reference',tests,['src/reference.py','src/mobile_run.sh'])
        h={}
        for r in rows:
            if r['domain']=='both':
                key0=r['id'].replace('reference-','transfer-')
                old=load('../iros-coord-20261214-2026/receipts/'+key0+'.json')
                h[key0]=all(r[k]==old[k] for k in ('digest','trace_sha','steps','pass_strict','failure'))
        save('delivery/reference.check.json',dict(checked=h,at=now()))
        assert len(h)==3 and all(h.values())
