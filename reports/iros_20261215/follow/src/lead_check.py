"""One prespecified post-hoc sensitivity test. No training. No gate changes."""
from follow import *
from unittest.mock import patch

def main():
    assert ROOT==Path('/root/autodl-tmp/iros-follow-20261215')
    assert (ROOT.parent/'iros-fit-20261215/HOLD').exists()
    with restrict():
        assert load('delivery/done.json')['stats']['move']['count']==4
        frozen=load('delivery/move.plan.json')['sources']
        for path,h in frozen.items():
            assert sha(Path(path).read_bytes())==h
        for line in Path('sources.sha256').read_text().splitlines():
            h,p=line.split(None,1)
            assert sha((Path('shadow')/p).read_bytes())==h
        install()
        p6=engine.pilot.configure(ROOT/'shadow')
        old=p6.settings
        def lower(stage,case):
            c=old(stage,case)
            assert stage=='mobile' and abs(c['angle_lead_deg']-.4)<1e-12
            return dict(c,angle_lead_deg=.35)
        cases=[dict(r,group='lead35'+k,lead_deg=.35) for k in ('park','move') for r in design()[k] if r['task']=='pull60']
        with patch.object(p6,'settings',lower):
            rows=runset('lead35',cases,['src/follow.py','src/follow.sh','src/lead_check.py','shadow/scripts/p6_single_door.py'])
        for r in rows:
            prev=load('receipts/'+r['id'].replace('lead35','')+'.json')
            assert prev['prefix']==r['prefix'] and r['opening']==prev['opening'] and prev['initial']==r['initial']
        save('delivery/lead35.check.json',dict(at=now(),n=len(rows),verified=True))
if __name__=='__main__':main()
