"""Small read-only status pane for the D54 tmux owner."""
from pathlib import Path as P
import sys,datetime,json,subprocess as sp,time,os,shutil
def read(p):
    if not P(p).exists():return {}
    try:return json.loads(P(p).read_bytes())
    except (ValueError,OSError):return {}
def show():
    sessions=set(sp.check_output(['tmux','list-sessions','-F','#{session_name}']).decode().splitlines())
    head='dog-iros-16c-'
    names=read('phases.json')['opening']
    raw=read('.publish/state.json')
    closed=read('delivery/final.json')
    ack=read('acknowledged.json')
    counts=sum(1 for _ in P('receipts').glob('*.json'))
    valid_close=read('delivery/closing.done.json').get('n',0)+read('extra/relief/progress.json').get('n',0)
    bar='-'*78
    print('M1 / PIPER H     IROS 16C    ',datetime.datetime.now().strftime('%F  %T  Beijing'),'    CPU MuJoCo')
    print(bar)
    print('Receipts %4d open + %3d close   /   %d total   |   disk free %.1f GiB'%(counts,valid_close,counts+valid_close,shutil.disk_usage('.').free/2**30))
    print('Git verified:',(raw.get('verified')or 'pending')[:12], 'index only:',raw.get('count'), 'transmitting:',raw.get('pending'))
    print('       Run to individual physics gates. No batch deadline. HOLD:',P('HOLD').exists())
    print(bar)
    print(' Queue     Phase          Wave done    Active   Status      Last update')
    for name in ['mix','body','clamp','test','extra','rest','shear','split','relief']:
        state=read(name+'.status.json');m=read('delivery/'+name+'.done.json')
        if m:
            current='%d total'%m.get('received',m.get('n',0));tag='closed';flag='checked';live=0
        else:
            tag=state.get('stage','waiting');flag='running' if head+name in sessions else 'inspect'
            current='%d / %d'%(state.get('complete',0),state.get('total',0))
            live=len(state.get('active',[]))
            if name=='clamp'and not live and state.get('complete')==state.get('total'):flag='await base'
        print(' %-9s %-15s %-13s %-8s %-11s %s'%(name,tag,current,live,flag,str(m.get('at')or state.get('at')or '')[11:19]))
    print(bar)
    print(' Audit:',head+'report'in sessions,'  Publisher:',head+'publish'in sessions,
           '  Closed:',bool(closed),'  Remote acknowledgement:',bool(ack))
    print(' Completed batches in analysis.md.  Ctrl-b d detaches this read-only pane.')
    for n in names:
        if not P('delivery/'+n+'.done.json').exists()and head+n not in sessions:print(' CHECK:',n,'- inspect logs/'+n+'.log')
    sys.stdout.flush()
    return bool(ack)
if __name__=='__main__':
    while True:
        if '--once'not in sys.argv:print('\x1b[2J\x1b[H',end='')
        if show()or '--once'in sys.argv:break
        time.sleep(20)
