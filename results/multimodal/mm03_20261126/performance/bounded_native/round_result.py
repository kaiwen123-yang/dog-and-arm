from pathlib import Path
from statistics import median
from datetime import datetime,timedelta,timezone
import json,time
from scripts.multimodal.mm03_launch import read,write,now
p=Path(__file__).resolve().parent;root=p.parents[1];base=root/'B/rounds';tz=timezone(timedelta(hours=8))
def end(n):
 d=base/f'r{n:02d}';f=list(d.glob('development/*/result.json'))+list(d.glob('regression/*/result.json'))
 if len(f)!=(252 if n%4==0 else 72) or len(list(d.glob('*/seed*/development.json')))!=9:return None
 if n%4==0 and not (d/'block.json').exists():return None
 return max(x.stat().st_mtime for x in f)
while not end(70):
 if (root/'B/completion.json').is_file():raise SystemExit(0)
 time.sleep(3)
d=base/'r70';data={}
for n in range(58,71):
 v=base/f'r{n}';last=end(n);c=read(v/'phase_capacity.json')
 data[str(n)]=dict(slots=c['slots'],native_ceiling=c.get('native_width_ceiling'),end_epoch=last,has_regression=n%4==0,
                   minutes_after_members=(last-(v/'members.json').stat().st_mtime)/60,cycle_minutes=(last-end(n-1))/60)
rows=[read(f) for f in d.glob('development/*/result.json')]
assert len(list(d.glob('collect/*/result.json')))==216 and len(rows)==72 and len(list(d.glob('H9-WM/seed*/paired/receipt.json')))==3
stages={}
for kind in ('wm','bc','bridge','paired'):
 files=list(d.glob('wm/seed*/receipt.json' if kind=='wm' else '*/seed*/'+kind+'/receipt.json'))
 assert len(files)==(3 if kind=='wm' else 9)
 rec=[read(x) for x in files];stages[kind]=dict(paid=sum(x['paid'] for x in rec),retained=sum(x['retained'] for x in rec),receipts=len(rec))
 assert stages[kind]['paid']==stages[kind]['retained']
cf=[read(f) for f in sorted(d.glob('H9-WM/seed*/paired/receipt.json'))];assert all(z['paid']==z['retained']==512 and z['rollback']==0 for z in cf)
similar=[n for n in ('61','63','65','66','67','69') if data[n]['slots']==2]
prior=median(data[n]['minutes_after_members'] for n in similar)
thistime=data['70']['minutes_after_members']
done=datetime.fromtimestamp(end(70),tz)
ref=[data[str(n)]['cycle_minutes'] for n in (60,61,63,64,65,66,67,68,69)]
factor=data['70']['cycle_minutes']/median(ref)
tail=read(root/'performance/20261128-host-rows/forecast.json')['terminal_overhead_min']
lastgate=max(int(v.parent.name[1:]) for v in base.glob('r*/block.json') if read(v).get('progress') or read(v).get('validated_repair'))
stop=max(lastgate+8,72)
def scenario(m):
 lo,center,hi=min(ref)*m,median(ref)*m,max(ref)*m*1.08
 def ts(x):return (done+timedelta(minutes=x)).isoformat(timespec='minutes')
 return dict(cycle_minutes=[lo,center,hi],next_block=[ts(2*v) for v in (lo,center,hi)],
           earliest_formal_done=[ts((stop-70)*x+y) for x,y in zip((lo,center,hi),(tail[0],sum(tail)/2,tail[1]))],
           if_next_gate_progress=[ts((max(stop,80)-70)*x+y) for x,y in zip((lo,center,hi),(tail[0],sum(tail)/2,tail[1]))])
write(p/'r70_forecast.json',dict(at=now(),anchor=done.isoformat(timespec='seconds'),earliest_terminal_round=stop,
  three_seed=scenario(factor),two_seed=scenario(1.),terminal_minutes=tail,formal=324,
  assumptions='Three-seed central duration is the measured R70 cycle. The range scales the recent two-seed cycle spread to that measurement and adds 8% to its upper end for data growth. Subsequent four-round gates must plateau twice. No future benefit from the WM cache is included.'))
write(p/'round_result.json',dict(at=now(),round=70,actual=data,compare_rounds=similar,ordinary_two_seed_median_after_members=prior,after_members_minutes=thistime,
  end_to_end_minutes=data['70']['cycle_minutes'],time_reduction_fraction=1-thistime/prior,
  CF32_paid=[x['paid'] for x in cf],CF32_true_substeps=sum(x['paid_model_cost']['native_substeps'] for x in cf),
  stages=stages,collect=216,development=len(rows),development_full_success=sum(x['success'] for x in rows),maximum_development_events=max(x['ordered_event_count'] for x in rows),
  additional_optimizer_updates=0,additional_native_substeps=0))
