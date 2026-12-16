"""Independent offline audit; do not call controllers or integrate physics."""
from pathlib import Path as P
import os,json,csv,io,math,sys
from hashlib import sha256
from collections import Counter,defaultdict
import numpy as np
from preflight import read,sha,verified,key
from statistics import median
from itertools import combinations
D=P('delivery')
TASKS=['push15','push25','pull60']
PROFILES=['quiet','sustain','release','reverse']
LABELS=['原站','固定移动','几何分配','联合分配','联合去增量力','仅轮动']
COLS='step progress_rad load brake stall risk choice Jpark Jpicked q_park q_picked tangent axial dot_axis dot_heading v w h pitch v_cmd w_cmd h_cmd pitch_cmd ref turn lift angle x_meas h_meas x_ref wheel'.split()
def write(path,b):
    p=P(path);t=p.with_suffix('.partial')
    t.write_bytes(b);t.replace(p)
def exact(a,b):
    n=a+b
    return min(1.,2*sum(math.comb(n,i)for i in range(min(a,b)+1))/2**n)
def loadone(c,ver,full):
    k=key(c);r=read('receipts/'+k+'.json')
    assert r['case']==c and r['build']==ver and r['id']==k
    if full:verified(P.cwd(),r)
    a=P('decisions')/(k+'.npz')
    assert sha(a.read_bytes())==r['decision_sha']
    z=np.load(a,allow_pickle=False)['sample']
    assert len(z)==r['allocation']['ticks'] and z.shape[1]==len(COLS) and np.isfinite(z).all()
    assert r['pass_strict']==(r['pass_p6'] and r['arm_min_rad']>=0)
    if r['pass_strict']:assert len(r['events'])==13 and r['peak_loaded_N']<=6 and r['tcp_mm']<=5
    if len(z)>1:assert np.all(np.diff(z[:,0])==50)
    if c['body'] not in ('park','fixed'):
        assert np.all(z[:,6]>=0) and np.all(z[:,8]<=z[:,7]+1e-6)
    active=z[:,2]>.25
    first=float(z[active,0][0]*.002) if active.any()else None
    onset=c['env']['onset']*.002; cut=r['off_tick']*.002
    b=r['allocation']
    def maximum(i):return float(np.max(abs(z[:,i]))) if len(z) else 0.
    def rv(x):return round(float(x),5)if x is not None else None
    p95=b['solve_ms_p50_p95']
    peak=r['slip_wheel_xy_z_peak'][0]
    return dict(id=k,task=c['task'],slot=r['env'],body=c['body'],hand=c['hand'],profile=c['profile'],variant=c['group'],
       full=int(r['pass_strict']),continuous=int(r['pass_strict'] and r['open_steps']==r['both_steps'] and r['open_steps']>0),
       failure=r['failure'] or '',end_deg=rv(r['door_deg']),seconds=rv(r['open_steps']*.002),gap_mm=rv(r['tcp_mm']),
       force_N=rv(r['peak_N']),slip_mm_s=rv(peak*1000),margin_deg=rv(math.degrees(r['arm_min_rad'])),
       lift_peak_mm=rv(maximum(25)*1000),pitch_peak_deg=rv(math.degrees(maximum(26))),turn_peak_deg=rv(math.degrees(maximum(24))),
       body_peak_mm=rv(1000*b['peak_body_m']),end_body_mm=rv(1000*b['end_body_m']) if b['end_body_m'] is not None else None,
       forward_cmd_mm_s=rv(1000*maximum(15)),wheel_peak_rad_s=rv(maximum(30)),chosen=b['nonzero'],ticks=len(z),
       both_missing=r['open_steps']-r['both_steps'],load_first_s=rv(first),exposed=bool(r['branch']),
       before_load=first!=None and first<onset,detected_by_cut=first!=None and onset<=first<cut,
       load_t=rv(onset),cut_t=rv(cut),latency_s=rv(first-onset) if first!=None and onset<=first<cut else None,
       solved_p95_ms=rv(p95[1]) if p95 else None,
       braking=r['contact']['brake_steps'],stall=r['contact']['slow_steps'],
       speed_after=rv(r['window300']['peak_speed_deg_s']) if r['window300'] else None,
       steps=r['steps'],prefix=r['prefix'],digest=r['digest'],physical=r['physical_sha'])
def summary(rows,arms):
    agg={}
    for arm in arms:
        v=[r for r in rows if r['variant']==arm]
        def med(q):return round(median([t[q] for t in v if t[q]!=None]),4) if any(t[q]!=None for t in v) else None
        agg[arm]=dict(n=len(v),full=sum(t['full']for t in v),continuous=sum(t['continuous']for t in v),
           failure=dict(Counter(t['failure']for t in v if not t['full'])),by_profile=[sum(t['full']for t in v if t['profile']==p)for p in PROFILES],
           body_moved_5mm=sum(t['body_peak_mm']>=5. for t in v),body_mm=med('body_peak_mm'),yaw=med('turn_peak_deg'),
           heave=med('lift_peak_mm'),pitch=med('pitch_peak_deg'),solver=med('solved_p95_ms'),slip=med('slip_mm_s'),
           stall=sum(t['stall']>0 for t in v),brake=sum(t['braking']>0 for t in v))
    return agg
def paired(matches,i,j):
    g='joint'+str(i);h='joint'+str(j)
    out={}
    for flag in ['full','continuous']:
        gains=[k for k,v in matches.items() if v[h][flag]>v[g][flag]]
        losses=[k for k,v in matches.items() if v[h][flag]<v[g][flag]]
        out[flag]=dict(gain=gains,loss=losses,p_exact=exact(len(gains),len(losses)))
    same=[v for v in matches.values() if v[h]['full'] and v[g]['full']]
    deltas={field:round(median(v[h][field]-v[g][field]for v in same),5) if same else None
             for field in ['seconds','gap_mm','force_N','slip_mm_s','body_peak_mm','margin_deg']}
    return dict(**out,shared=len(same),deltas=deltas,same_history=sum(v[h]['digest']==v[g]['digest'] for v in matches.values()))
def main(full=False):
    reg=read(D/'registry.json')
    stages=[];global_rows=[]
    for k,n in reg['sizes'].items():
        p=D/(k+'.verified.json')
        if not p.exists():continue
        chk=read(p);spec=read(D/(k+'.plan.json'))
        assert chk['count']==len(spec['jobs'])==n
        assert reg['hashes'][k]==sha(json.dumps(spec['jobs'],sort_keys=True).encode())
        assert reg['version']==spec['build']==chk['build']
        for path,h in spec['sources'].items():assert sha(P(path).read_bytes())==h
        stages.append(k)
        global_rows.extend(loadone(c,spec['build'],full) for c in spec['jobs'])
    if full:assert len(global_rows)==684
    joint=[r for r in global_rows if r['variant'].startswith('joint')]
    groups=defaultdict(dict)
    for r in joint:groups[str(r['slot'])+'-'+r['profile']][r['variant']]=r
    arms=['joint'+str(j)for j in range(6)]
    for g in groups.values():
        assert sorted(g)==arms and len({r['prefix'] for r in g.values()})==1
    tables={};pairs={}
    for task in ['all']+TASKS:
        sub=[r for r in joint if task=='all' or r['task']==task]
        tab=summary(sub,arms)
        panel={k:g for k,g in groups.items() if task=='all' or g['joint0']['task']==task}
        tables[task]=tab
        pairs[task]={str(i)+'-'+str(j):paired(panel,i,j) for i,j in [(0,1),(0,3),(1,3),(2,3),(4,3),(5,3)]}
    events={}
    for arm in arms:
        v=[r for r in joint if r['variant']==arm];q=[x for x in v if x['profile']=='quiet']
        others=[x for x in v if x['profile']!='quiet']
        l=[x['latency_s'] for x in others if x['latency_s'] is not None]
        events[arm]=dict(nq=len(q),quiet=sum(t['load_first_s'] is not None for t in q),
                nl=len(others),before=sum(t['before_load'] for t in others),within=len(l),
                median_latency_s=median(l) if l else None,at_branch=sum(t['exposed']for t in others))
    meta=dict(complete=len(global_rows)==684,n=len(global_rows),joint=len(joint),roots=len(groups)//4,
        steps=sum(r['steps']for r in global_rows),stages=stages,tables=tables,pairs=pairs,events=events,diagnostic_columns=COLS)
    note=['# 机身自主分配与动态外载','',('完整开发结果' if meta['complete'] else '阶段快照，整批核验后方计入，尚未结算')+
        '。主面板 %d/576，%d 个任务母起点。每个起点 4 种力矩轨迹，6 种控制，均用相同原始物理和评分。'% (len(joint),meta['roots']),'',
        '| 任务 | 方法 | 整程 | 双指且整程 | 静 / 持续 / 突撤 / 反向 | 纵移超过5mm | 位移峰中位 mm | 航向参考峰中位 ° | 升降参考峰中位 mm |',
        '|---|---|---:|---:|---|---:|---:|---:|---:|']
    for task,tab in tables.items():
        for arm,t in tab.items():
            note.append('| %s | %s | %s/%s | %s/%s | %s | %s | %s | %s | %s |'%(task,LABELS[int(arm[-1])],t['full'],t['n'],t['continuous'],t['n'],' / '.join(map(str,t['by_profile'])),t['body_moved_5mm'],t['body_mm'],t['yaw'],t['heave']))
    note+=['','## 只改变控制方法的逐案对照','',
        '| 参照 → 联合 | 新增成功 | 新增失败 | 同物理摘要 | 共同成功 | 开启时间中位差 s | 夹偏峰中位差 mm | 净力峰中位差 N |',
        '|---|---|---|---:|---:|---:|---:|---:|']
    for i in [0,1,2,4,5]:
        u=pairs['all'][str(i)+'-3']; delta=u['deltas']
        note.append('| %s → 联合 | %s | %s | %s | %s | %s | %s | %s |'%(LABELS[i],','.join(u['full']['gain']) or '无',','.join(u['full']['loss'])or '无',u['same_history'],u['shared'],delta['seconds'],delta['gap_mm'],delta['force_N']))
    note+=['','## 增量触发记录','',
        '| 方法 | 静态触发 | 加载前已触发 | 加载至分叉首次触发 | 触发延迟中位 s |',
        '|---|---:|---:|---:|---:|']
    for arm,e in events.items():
        note.append('| %s | %d/%d | %d/%d | %d/%d | %s |'%(LABELS[int(arm[-1])],e['quiet'],e['nq'],e['before'],e['nl'],e['within'],e['nl'],'—' if e['median_latency_s'] is None else e['median_latency_s']))
    note+=['','信号按每 100 ms 的分配器日志首次超过 0.25 测量，因此与 20 ms 估力内部采样不等价。原站、固定和几何组也计算诊断信号，几何分配器只读几何量，手端仍保留力反馈。联合去增量力只去掉新估力增量，继承的 P6 真几何和早期受载检测仍在。','',
           '各控制之间共享外载前缀。持续、突撤、反向共享加载起始，按母起点计量，不能把三种后继当成独立触发。共同成功的次要指标有选择偏差。原判计入所有起点，另列双指连续。无独立实机或训练结论。','',
           '[逐案表](cells.csv) · [完整差异与分组](analysis.json)']
    if global_rows:
        b=io.StringIO();w=csv.DictWriter(b,fieldnames=list(global_rows[0]));w.writeheader();w.writerows(global_rows)
        write('cells.csv',b.getvalue().encode())
    write('analysis.md',('\n'.join(note)+'\n').encode())
    write('analysis.json',json.dumps(meta,indent=1,allow_nan=False).encode())
    print({k:meta[k] for k in ('complete','n','joint','roots','steps')})
if __name__=='__main__':main('--verify' in sys.argv)
