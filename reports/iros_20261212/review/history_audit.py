"""Read immutable Git objects only. Run python -BI history_audit.py from a full dog-and-arm repository.
The JSON emitted on stdout contains historical results and coverage. No simulator is imported.
"""
import os, io, csv, json, hashlib, itertools, subprocess as sp
from collections import Counter, defaultdict

os.environ.update(GIT_NO_LAZY_FETCH='1', GIT_OPTIONAL_LOCKS='0')
ref = '377938e5b0c9246d6e9b3c1adc3dd39856c56a2d'
out = {'commit':ref, 'sources':{}, 'counts':{}, 'ledger':{}, 'panels':{}, 'contrasts':{}}
git = lambda *args: sp.check_output(['git',*args])
files = {x.split('\t')[1]:x.split()[2] for x in git('ls-tree','-r',ref,'results').decode().splitlines()}

def read(path):
    oid = files[path]
    b = git('cat-file','blob',oid)
    assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==oid
    out['sources'][path]=[oid,len(b)]
    if path.endswith('.csv'): return list(csv.DictReader(io.StringIO(b.decode('utf-8-sig'))))
    if path.endswith('.json'): return json.loads(b)
    return (json.loads(x) for x in io.BytesIO(b) if x.strip())

def event(x):
    if 'ordered_event_count' in x: return x['ordered_event_count']
    if isinstance(x['events'],list): return len(x['events'])
    return int(x['events'])

def levels(group):
    a = Counter(map(event,group))
    return [sum(a.values())]+[sum(n for k,n in a.items() if k>=j) for j in range(1,13)]

def split(rows, key):
    d=defaultdict(list)
    for r in rows: d[key(r)].append(r)
    return d

def register(name,rows):
    out['counts'][name]=levels(rows)

p6='results/p6/rail_bridge_front60_v2_20261120T133724Z/'
conditions=read(p6+'conditions.csv')
park=read(p6+'parking_audit.csv')
out['P6']={}
for k,v in split(conditions,lambda x:x['stage']).items():
    p=[r for r in park if r['stage']==k]
    assert sorted((x['case'],x['steps']) for x in v)==sorted((x['case'],x['samples_500hz']) for x in p)
    out['P6'][k]=dict(n=len(v),passed=sum(x['passed']=='True' for x in v),
      max_tilt=max(float(x['max_tilt_deg']) for x in v),max_drift_mm=max(float(x['max_station_drift_mm']) for x in v),
      max_force_N=max(float(x['max_door_force_N']) for x in v),min_J5_margin_deg=min(float(x['J5_margin_deg']) for x in v),
      min_wheel_load_during_open_N=min(float(x['min_open_wheel_N']) for x in v),
      steps=sum(int(x['samples_500hz']) for x in p),joint_outside=sum(int(x['steps_any_joint_outside']) for x in p),
      fastest_stop_speed_and_case=max((float(x['final_max_speed_mm_s']),int(x['case'])) for x in p),
      min_angle=min(float(x['final_deg']) for x in v),max_angle=max(float(x['final_deg']) for x in v))

official=[x for p in files if p.startswith('results/b0/standard_official_flow') and p.endswith('/physical_cases.csv') for x in read(p) if x['task']=='full']
assert all(int(r['prefix_steps'])==0 for r in official)
out['B0-standard']=dict(n=len(official),won=sum(r['passed']=='True' for r in official),
    by_backend=Counter(r['backend'] for r in official),updates=Counter(r['update'] for r in official),
    by_reason=Counter(r['failure'] for r in official))
mm='results/multimodal/'
for p in ('mm01_20261125/physics/physics_cases.json','mm02_20261125/physics/formal_cases.json'):
    rows=read(mm+p)
    for k,v in split(rows,lambda x:x['branch']).items():
        register(p[:4]+'/'+k,v)
    out[p[:4]+'_state_hashes']=len({r['initial_state_sha256'] for r in rows})
a,b=defaultdict(list),[]
for r in read(mm+'mm03_20261126/physical_cases.jsonl'):
    if r['lane']=='A' and r.get('command'):
        a[r['stage']].append(r)
    if r['lane']=='B' and r.get('mode')=='pure' and r.get('partition','').startswith('rounds/'):
        assert r['teacher_steps']==0
        b.append(dict(events=event(r),initial=r['initial_state_sha256'],goal=r['goal'],side=r['side'],scene=r['scene'],partition=r['partition'].split('/')[-1]))
out['MM03_commands']={k:{c:[sum(r['success'] for r in w),len(w)] for c,w in split(v,lambda x:x['command']).items()} for k,v in a.items()}
register('mm03/rounds-pure',b)
out['MM03_state_hashes']=len({r['initial'] for r in b})
out['MM03_state_task_scene']=len({(r['initial'],r['goal'],r['side'],r['scene']) for r in b})
for k,v in split(b,lambda x:x['partition']).items():register('mm03/rounds-pure/'+k,v)
f=[x for x in read(mm+'mm04_20261201/cases.csv') if x['section']=='F_formal']
assert all(int(x['teacher'])==0 for x in f)
for k,v in split(f,lambda x:x['method']).items():register('mm04/'+k,v)
ff=read(mm+'mm05_20261202/formal.json')
out['MM05_heldout_opened']=ff['heldout_opened']
for k,v in split(ff['packages'],lambda x:x['method']).items():
    out['counts']['mm05/'+k]=[sum(x['public']['denominator'] for x in v)]+[sum(x['public']['event_reach_counts'][j] for x in v) for j in range(12)]
for label,p,sel in [('mm06','mm06_20261203/all_case_results.jsonl',['common','teacher']),
    ('mm06-observability','mm06_observability_20261203/cases.jsonl',['new-test','engineering-formal','teacher'])]:
    for k,v in split(read(mm+p),lambda x:x['role']).items():
        if k in sel: register(label+'/'+k,v)
mm07=[x for x in read(mm+'mm07_20261203/cases.jsonl') if x['split']=='final_test']
assert all(x['inherited_events']==0 and x['controller']=='oracle' for x in mm07)
for k,v in split(mm07,lambda x:x['id'].split('/')[1]).items():
    register('mm07/'+k,v)
    out['mm07_panel_'+k]=dict(unique_index=len({x['id'].split('/')[-1] for x in v}),actors=len({x['actor_sha'] for x in v}))
mm08data=list(read(mm+'mm08_20261210/cases.jsonl'))
for tag in ('hybrid-','nav-','recovery-','qual-'):
    reg=[x for x in mm08data if x['id'].startswith(tag)]
    if reg:register('mm08/'+tag,reg)
mm08=[x for x in mm08data if x.get('panel')=='G3' and x['mode']=='advance']
assert all(x['inherited']==2 for x in mm08)
out['MM08_distinct_draws']=len({x['draw'] for x in mm08})
register('mm08/G3-from2',mm08)
for name in ('mm09_20261210','mm10_replan_20261211'):
    data={}; tokens=set(); c=Counter(); blobs=0
    for p in sorted(files):
        if not p.startswith(mm+name+'/batches/') or not p.endswith('/receipts.jsonl'): continue
        blobs+=1
        for x in read(p):
            rec=x['receipt']
            assert x['seq']==len(tokens)+1 and rec['token'] not in tokens
            assert hashlib.sha256(json.dumps(rec,sort_keys=True,separators=(',',':')).encode()).hexdigest()==x['digest']
            tokens.add(rec['token']);c[rec['verdict']]+=1
            if rec['verdict']!='done':continue
            row=x['result']; key=rec['job']
            assert row.get('name',row.get('job'))==key and row['token']==rec['token'] and key not in data
            data[key]=row
    out['ledger'][name]=dict(batches=blobs,verdicts=c,physical_commands=sum(x.get('physical_commands',0) for x in data.values()))
    if name.startswith('mm09'):
        prev={}
        for k in ('hybrid','visible','estimated','clean','E0-xy','E0-both','E0-yaw','E0-none'):
            a=[x for j,x in data.items() if j.startswith(k+'-')]
            register('mm09/'+k,a)
            prev[k]={r['draw'] for r in a if r['full_from_start']}
        dev09={r['draw'] for r in data.values() if r.get('split')=='dev' and r.get('draw')}
        continue
    for k in ('confirm-T','confirm-H','stress-T','stress-H','truth-b1-strict','truth-b1-servo','b1-template','b1-strict','b1-servo','b1-residual'):
        a=[x for j,x in data.items() if j.startswith(k+'-')]
        register('mm10/'+k,a)
        out['contrasts'][k]=dict(draws=len({r['draw'] for r in a}),motion_hashes=len({r['files']['motion.npz'] for r in a}),
           shared_wins_mm09_estimated=len({r['draw'] for r in a if r['full_from_start']}&prev['estimated']))
    for i in range(512):
        t,h=[data[f'confirm-{s}-{i:03}'] for s in 'TH']
        assert (t['draw'],t['task'])==(h['draw'],h['task'])
    out['history_pilots']={}
    for name,rows in split([x for j,x in data.items() if j.startswith('history-')],lambda x:x['model']+'-'+str(x['mode'])).items():
        assert len(rows)==32 and all(x['post']==200 for x in rows)
        h=dict(n=len(rows),pass_count=sum(x['outcome']=='pass' for x in rows))
        if rows[0]['mode']:
            h['max_delta_1_50_100_200']={k:[max(x['deltas'][k][i] for x in rows) for i in range(4)] for k in ('action','state','phase')}
        out['history_pilots'][name]=h

panels=split((x for k,x in data.items() if k.startswith('panel-gru-')),lambda x:x['job'].rsplit('-',2)[0][6:])
assert len(panels)==33
for k,v in panels.items():
    w=split(v,lambda x:x['inherited'])
    assert len(w[0])==len(w[2])==128
    assert len({x['actor_sha'] for x in v})==1
    assert all(not x['assisted'] for x in v)
    assert len({(x['draw'],x['task']) for x in v})==128
    assert all(len({x['draw'] for x in w[i]})==128 for i in [0,2])
    out['panels'][k]=dict(frame0=levels(w[0])[:6],from2=levels(w[2])[:5],final0=levels(w[0])[-1],passed_from2=sum(r['outcome']=='pass' for r in w[2]),
       same_draw_E2_frame0_E4_from2=len({r['draw'] for r in w[0] if event(r)>=2}&{r['draw'] for r in w[2] if event(r)>=4}))
out['coverage']={}
for fam in ('all','K','A','Bcmd'):
    for stage in (0,2):
        a=[r for k,v in panels.items() if fam=='all' or k.startswith('gru-'+fam+'-') for r in v if r['inherited']==stage]
        d=split(a,lambda r:r['draw'])
        assert len(d)==128
        best=[max(v,key=event) for v in d.values()]
        out['coverage'][fam+'_from'+str(stage)]=dict(n_cases=levels(a)[:6],n_unique_draws=levels(best)[:6],
          unique_by_task={k:levels(v)[:6] for k,v in split(best,lambda r:r['task']).items()},shared_draw_labels_mm09_dev=len(set(d)&dev09))
out['paired_checkpoints']={}
out['summary_check']={}
groups=split((r for v in panels.values() for r in v),lambda r:r['draw'])
assert len(groups)==128 and all(len(v)==66 and len({r['task'] for r in v})==1 for v in groups.values())
for s in ('all','pull15','pull25','push15','push25'):
    rows=[v for v in groups.values() if s=='all' or v[0]['task']==s]
    def exists(v,stage,e,require_pass=False):
        return any(r['inherited']==stage and r['events']>=e and (not require_pass or r['outcome']=='pass') for r in v)
    out['summary_check'][s]=dict(draws=len(rows),from2_grip_any=sum(exists(v,2,4) for v in rows),
       from2_pass_any=sum(exists(v,2,4,True) for v in rows),
       frame0_settled_any_and_from2_pass_any=sum(exists(v,0,2) and exists(v,2,4,True) for v in rows),
       frame0_settled_any_and_from2_grip_any=sum(exists(v,0,2) and exists(v,2,4) for v in rows),
       never_reached_from2=[v[0]['draw'] for v in rows if not exists(v,2,3)])
for seed,lo,hi in [(1901,32768,65536),(1901,65536,131072),(1902,65536,131072)]:
    u,v=[{r['draw']:r for r in panels[f'gru-K-{seed}-g1-u{t}'] if r['inherited']==2} for t in (lo,hi)]
    assert u.keys()==v.keys()
    dif={}
    for task,rows in split(list(u.values()),lambda r:r['task']).items():
        cases=[r['draw'] for r in rows]
        dif[task]=dict(Counter(f"{int(event(u[k])>=4)}->{int(event(v[k])>=4)}" for k in cases))
    out['paired_checkpoints'][f'K{seed}-{lo}-{hi}']=dif
# Retrospective envelopes are selection diagnostics, never a policy result.
tasks=['pull15','pull25','push15','push25']
out['retrospective']={}
for mode in ('event','pass'):
    mask={}
    for k,v in panels.items():
        ok=[r for r in v if r['inherited']==2 and r['new_grip'] and (mode=='event' or r['outcome']=='pass')]
        out['panels'][k]['from2_'+mode+'_draws']=sorted(r['i'] for r in ok)
        if ok: mask[k]={r['draw'] for r in ok}
    def card(s):
        return dict(total=len(s),by_task=[sum(groups[x][0]['task']==t for x in s) for t in tasks])
    best={}
    for count in (1,2,3,6,len(mask)):
        choices=list(itertools.combinations(sorted(mask),count))
        def choose(q):return set.union(*(mask[x] for x in q))
        pick=max(choices,key=lambda q:len(choose(q)))
        best[str(count)]=dict(**card(choose(pick)),example=pick)
    by_task=[max(card(v)['by_task'][i] for v in mask.values()) for i in range(4)]
    out['retrospective'][mode]=dict(oracle_among_packages=best,per_task_best=by_task,per_task_sum=sum(by_task))
print(json.dumps(out,sort_keys=True,indent=2))
