"""Generate a self-contained snapshot. No simulation, network, training or external assets.
Run at iros-dynamic-20261216 with python -B src/dashboard.py [--stdout | --out result.html].
"""
import argparse
import io
import json
import os
import sys
import tempfile
from datetime import datetime,timezone,timedelta
from hashlib import sha256
from pathlib import Path
import numpy as np

ROOT=Path.cwd()
OLD=ROOT.parent/'iros-factor-20261216'
CLOSE=ROOT.parent/'iros-close-20261216'/'evidence'
D=ROOT/'delivery'
LO=np.array([-2.6179938,0,-2.9670597,-2.3561944,-1.5620696,-2.9670597])
HI=np.array([2.6179938,3.1415926,0,2.3561944,1.5620696,2.9670597])
PROF={'sustain':'持续后渐撤','reverse':'反向','release':'突撤','quiet':'无外载'}
JOINT=['驻车','固定路径','几何分配','联合分配','去增量力','仅轮动']


def sha(b):
    return sha256(b).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def assert_arr(root,k,folder,keys,h):
    with np.load(root/folder/(k+'.npz'),allow_pickle=False) as f:
        arr=[f[j] for j in keys]
    assert sha(b''.join(v.tobytes() for v in arr))==h and all(np.isfinite(x).all() for x in arr),k
    return arr[-1]


def load_exact(path,h,field):
    raw=path.read_bytes()
    assert sha(raw)==h,path
    with np.load(io.BytesIO(raw),allow_pickle=False) as arr:
        v=arr[field]
        assert np.isfinite(v).all(),path
        return v


def ints(a,factor=1000):
    return np.rint(np.asarray(a,dtype='f8')*factor).astype('i8').tolist()


def open_case(k,name,kind,root=ROOT):
    path=root/'receipts'/(k+'.json')
    if not path.exists():
        return None
    r=read(path)
    c=r['case']
    n=r['open_steps']
    assert k==r['id'] and r['pass_strict']==(r['pass_p6'] and r['arm_min_rad']>=0)
    assert r['pass_strict'] is False or len(r['events'])==13
    result=dict(id=k,name=name,group=c['group'],body=c.get('body'),hand=c.get('hand'),
        history=r['prefix'],initial=r['initial'],start=r['opening'],full=r['pass_strict'],end=r['door_deg'],
        cause=r['failure'] or ('' if r['pass_strict'] else 'arm_limit'),total=2*r['steps'],duration=2*n,
        peak=r['peak_loaded_N'],gap=r['tcp_mm'],miss=n-r['both_steps'],switch=r.get('mode_time'),
        ref_key=c.get('ref'),digest=r['digest'],stage=r['last'],env=c['env'],
        channels={},detailed={},window={})
    if not n:
        return result
    film=assert_arr(root,k,'films',['sample'],r['physical_sha'])
    d=assert_arr(root,k,'snapshots',['x','door'],r['trace_sha'])[:n]
    cts=assert_arr(root,k,'contacts',['sample'],r['contact_trace_sha'])
    assert np.array_equal(d[:,0],np.arange(n)) and np.array_equal(cts[:,0],d[:,0])
    assert np.count_nonzero(cts[:,7]==0)==result['miss']
    y=film[film[:,65]>0].astype(float)
    steps=y[:,0].astype(int)-r['opening']
    assert np.array_equal(steps,np.arange((-r['opening'])%10,n,10)),k
    assert np.allclose(y[:,32],d[steps,1],rtol=0,atol=1e-6)
    q=y[:,24:30]
    margin=np.rad2deg(np.minimum(q-LO,HI-q)).min(1)
    qw,qx,qy,qz=y[0,4:8]
    axis=np.array([1-2*(qy*qy+qz*qz),2*(qx*qy+qz*qw)])
    dx=1000*(y[:,1:3]-y[0,1:3])@(axis/np.linalg.norm(axis))
    ipeak=int(np.argmax(d[:,3]))
    peak_window=np.arange(max(0,ipeak-60),min(n,ipeak+61))
    result['window']=dict(t=ints(peak_window,2),force=ints(d[peak_window,3]),
          f1=ints(cts[peak_window,5]),f2=ints(cts[peak_window,6]))
    result.update(peakMs=ipeak*2,openPeak=float(d[ipeak,3]),margin=float(margin.min()),
        dist=float(dx[-1]),firstMiss=int(np.argmax(cts[:,7]==0))*2 if result['miss'] else None)
    ids=np.arange(0,len(y),5)
    if kind=='dynamic':
        a=load_exact(root/'decisions'/(k+'.npz'),r['decision_sha'],'sample').astype(float)
        assert a.shape==(len(ids),31) and np.array_equal(a[:,0],steps[ids]),k
        env=c['env']
        j=np.arange(r['steps']-r['opening'])-env['onset']
        cut=env['ramp']+env['duration']
        ext=-np.clip((j+1)/env['ramp'],0.,1.)
        if r['profile']=='quiet':
            ext.fill(0.)
        elif r['profile']=='release':
            ext[j>=cut]=0.
        else:
            assert r['profile'] in ('sustain','reverse')
            ext[j>=cut]=(1 if r['profile']=='reverse' else -1)*np.clip(1-(j[j>=cut]-cut-1499)/env['slow_fall'],0.,1.)
        ext*=env['torque_Nm']
        assert abs(ext.sum()*.002-r['applied_impulse_Nms'])<1.e-7 and abs(abs(ext).max()-r['applied_peak_Nm'])<1.e-7,k
        wheels=y[ids][:,[36,40,44,48]]
        assert np.allclose(np.max(abs(wheels),axis=1),a[:,30],atol=1.e-6),k
        alloc=r['allocation']
        assert len(a)==alloc['ticks']
        result['dist']=1000*alloc['end_body_m']
        result['actions']=alloc['nonzero']
        result['ticks']=len(a)
        series=dict(t=ints(a[:,0],2),torque=ints(ext[steps[ids]]),body=ints(a[:,27],1.e6),ref=ints(a[:,29],1.e6),
                    gate=ints(a[:,2]),stall=ints(a[:,4]),brake=ints(a[:,3]),wheel=ints(a[:,30]))
        for j in range(4):
            series['w'+str(j)]=ints(wheels[:,j])
        if c['body'] not in ('park','fixed'):
            assert np.all((a[:,6]>=0)&(a[:,6]<135)),k
            series.update(request=ints(a[:,15],1.e6),cmd=ints(a[:,19],1.e6),
                          yaw=ints(np.degrees(a[:,24])),height=ints(a[:,25],1.e6),
                          pitch=ints(np.degrees(a[:,26])),choice=ints(a[:,6]),
                          predicted=ints(np.degrees(a[:,10])),park=ints(np.degrees(a[:,9])))
        result['detailed']=series
    mask=steps[ids]
    result['channels']=dict(t=ints(mask,2),angle=ints(np.degrees(d[mask,1])),
        force=ints(d[mask,3]),gap=ints(d[mask,4]),depth=ints(cts[mask,1]),
        margin=ints(margin[ids]))
    if kind=='dynamic':
        result['channels'].update(result['detailed'])
        result.pop('detailed')
    else:
        result['channels']['body']=ints(dx[ids])
    return result


def closing(base):
    before=read(CLOSE/(base+'_open.json'))
    integ=load_exact(CLOSE/before['array'],before['array_sha'],'integration')
    assert sha(integ.tobytes())==before['integration_sha'] and before['ready']
    rows=[]
    for mode,label in [('return','机身回程'),('station','原位关门'),('free','放手对照')]:
        k=base+'_'+mode
        r=read(CLOSE/(k+'.json'))
        assert r['integration_sha']==before['integration_sha'] and r['open_to_close_prefix']==before['prefix_sha']
        x=load_exact(CLOSE/r['array'],r['array_sha'],'dense')
        n=len(x)
        assert x.shape==(r['steps'],24) and abs(x[0,1]-r['start_deg'])<1.e-7
        ix=np.unique(np.r_[np.arange(0,n,50),n-1])
        active=np.flatnonzero(x[:,0]<2)
        sel=active[ix[ix<len(active)]] if len(active) else np.array([],int)
        assert np.array_equal(active,np.arange(len(active)))
        ipeak=int(np.argmax(x[:,4]))
        rng=np.arange(max(0,ipeak-60),min(n,ipeak+61))
        data=dict(t=ints(ix,2),angle=ints(x[ix,1]),force=ints(x[ix,4]),margin=ints(np.degrees(x[ix,14])))
        if len(sel):
            data['gap']=ints(x[sel,3])
            data['body']=ints(x[sel,19]-x[0,19])
            data['ref']=ints(x[sel,18]-x[0,18])
        events=[(v['phase'],2*v['end']) for v in r['events']]
        rows.append(dict(id=k,name=label,body=mode,history=before['prefix_sha'],integration=before['integration_sha'],
            full=r['full'],passive=r['release_only_ok'],end=r['end_deg'],cause=r['reason'] or '',
            total=n*2,duration=n*2,peak=r['peak_N'],gap=r['max_grip_mm'],miss=len(r['missing_steps']),
            margin=np.degrees(r['min_margin_rad']),dist=r['body_mm'],events=events,work=r['contact_work_J'],
            close_s=float((x[:,0]==0).sum()*.002),stage=r['last'],peakMs=ipeak*2,
            openPeak=float(x[ipeak,4]),channels=data,window=dict(t=ints(rng,2),force=ints(x[rng,4]),
                f1=ints(x[rng,5]),f2=ints(x[rng,6]))))
    return rows


def panel(title,kind,rows,expected,description,status=None):
    rows=[r for r in rows if r is not None]
    if not rows:
        return None
    assert len({r['history'] for r in rows})==1,title
    result=dict(title=title,kind=kind,rows=rows,expected=expected,description=description,status=status)
    if kind!='close':
        assert len({(r['initial'],r['start']) for r in rows})==1,title
        e=rows[0]['env']
        assert all(r.pop('env')==e for r in rows)
        if kind=='dynamic':
            result.update(onset=2*e['onset'],cut=2*(e['onset']+e['ramp']+e['duration']),tau=e['torque_Nm'])
    return result


def collect():
    registry=read(D/'registry.json')
    verified=[]
    plans={}
    for name,size in registry['sizes'].items():
        file=D/(name+'.plan.json')
        if not file.exists():
            continue
        p=read(file)
        assert registry['version']==p['build'] and len(p['jobs'])==size
        assert sha(json.dumps(p['jobs'],sort_keys=True).encode())==registry['hashes'][name]
        plans[name]=p
        marker=D/(name+'.verified.json')
        if marker.exists():
            v=read(marker)
            assert v['count']==size and v['build']==p['build']
            verified.append(name)
    def fetch(k,label):
        if not (ROOT/'receipts'/(k+'.json')).is_file():
            return None
        r=read(ROOT/'receipts'/(k+'.json'))
        stage=next(n for n,p in plans.items() if r['case'] in p['jobs'])
        assert r['build']==registry['version']
        v=open_case(k,label,'dynamic')
        v['verified']=stage in verified
        return v
    panels=[]
    for slot,task,l in [(617,'pull60','sustain'),(615,'push25','reverse'),(621,'pull60','reverse')]:
        sides=[('pilotA','联合分配'),('baseEq','旧手端·固定移动')]
        if task=='pull60':
            sides+=[('depthEq','仅抓深·固定移动'),('handGrip','新手端·固定移动'),('handBlind','去增量力·固定移动')]
        rows=[fetch(f'{tag}-{task}-{slot}-both-{l}-p6',label) for tag,label in sides]
        note={617:'同一持续阻力。同手端的联合分配与新手端固定移动可以配对。旧手端、仅抓深和去增量力用于区分手端改动。',
              615:'比较旧手端固定移动与新手端联合分配。两个模块同时改变，只能定位反向后的超力时刻。两条均在早期终止。',
              621:'比较反向助力后的推进、轮速和抓偏。只在新手端固定移动与联合分配之间归因机身策略。'}[slot]
        v=panel(str(slot)+' · '+('推 25°' if task=='push25' else '拉 60°')+' '+PROF[l],'dynamic',rows,len(sides),note)
        if v:
            v['profile']=l
            panels.append(v)
    for slot,task,loads in [(901,'pull60',('sustain','reverse','release','quiet')),
                            (909,'push25',('reverse',)),(917,'push15',('reverse',))]:
        for l in loads:
            rows=[fetch(f'joint{i}-{task}-{slot}-both-{l}-p6',JOINT[i]) for i in (3,0,1,2,4,5)]
            v=panel(f'{slot} · '+('拉 ' if slot==901 else '推 ')+task[4:]+'° '+PROF[l],
                'dynamic',rows,6,'同一母起点六法对照。去增量力只关闭新增估力通道。仅轮动限制了额外机身姿态动作。')
            if v:
                v['profile']=l
                if l=='quiet':
                    v.pop('onset')
                    v.pop('cut')
                panels.append(v)
    monitor=read(D/'monitor.done.json') if (D/'monitor.done.json').exists() else None
    for i,note in [(737,'两种站位都在开启约 11.8 秒才进入高阻分支。延长检测让驻车完成，并显著缩短联动开启时间。'),
                   (732,'两种站位在前 2 秒已触发。延长检测没有改变原轨迹，四条均在中段超时。'),
                   (709,'联动早于 4.5 秒切换。驻车延长检测后也能切换并完成，说明此例的差异还涉及手端触发时机。'),
                   (741,'持续检测后联动完成，但开启时出现两个 2 ms 缺载样本。整程与双指连续要分列。'),
                   (744,'持续检测后联动出现两个缺载子步。单看通过数会漏掉这个代价。')]:
        rows=[]
        for ext,m in [(True,0),(False,0),(True,1),(False,1)]:
            tag=('ext'+str(m)) if ext else ('newMoving' if m else 'newStill')
            label=('驻车' if not m else '联动')+('·持续' if ext else '·限时')
            r=open_case(f'{tag}-pull60-{i}-both-quiet-p6',label,'monitor',ROOT if ext else OLD)
            if r:
                r['rolling']=m
                r['extended']=ext
                rows.append(r)
        if len(rows)==4:
            assert all(rows[j]['ref_key']==rows[j+1]['id'] for j in (0,2))
            panels.append(panel(str(i)+' · 拉 60°','monitor',rows,4,note))
    for deg in [60,45,30,15]:
        base=f'pull{deg}_40'
        if all((CLOSE/(base+'_'+mode+'.json')).is_file() for mode in ('open','return','station','free')):
            panels.append(panel('名义 '+str(deg)+'°','close',closing(base),3,
                '同一握持状态分为机身回程、原位关门和直接释放。原位保持开门末站位，直接释放只验证松开后门的自由运动。'))
    return dict(panels=panels,at=datetime.now(timezone(timedelta(hours=8))).strftime('%Y-%m-%d %H:%M'),
        monitor=monitor,verified=verified,closed=sum(registry['sizes'][n] for n in verified),
        joint=sum(registry['sizes'][n] for n in verified if n.startswith('joint')),
        expected=sum(registry['sizes'].values()),stride=1)


HTML=r"""<!doctype html><html lang="zh-CN">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>机身与手臂如何配合 · 开关门实验</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#f0f4f5;color:#152f39;font:14px/1.6 system-ui,"Microsoft Yahei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1410px;padding:18px 28px 34px;margin:auto}
header,.row,.leg,.subnav,nav,.seek,.linker{display:flex;align-items:center;flex-wrap:wrap;gap:9px}
header,.row,.subnav{justify-content:space-between}header{border-bottom:1px solid #bdd1d4;padding-bottom:12px}
header b{font-size:17px;letter-spacing:1px}small,.fine,footer,#stamp{font-size:12px;color:#506873}p,h1,h2{margin:0}h1{font-size:clamp(19px,2vw,27px);line-height:1.48}h2{font-size:16px}
button,select{color:inherit;border:1px solid #c6d5d9;border-radius:7px;background:white;padding:5px 10px;font:inherit;cursor:pointer;max-width:100%}
button:hover,select:hover{border-color:#008574}button[aria-pressed=true]{background:#123f48;border-color:#123f48;color:white}
button:focus-visible,select:focus-visible,input:focus-visible,summary:focus-visible{outline:3px solid #1c9a82;outline-offset:2px}
nav{gap:6px}nav button{font-size:15px;font-weight:600;padding:7px 16px}.subnav{margin:15px 0 13px}
#sample{min-width:245px;padding:7px 11px;font-weight:600}
.note{display:flex;gap:12px;align-items:start;justify-content:space-between;margin-top:5px}
#desc{color:#365660;font-size:14px}.badge{white-space:nowrap;color:#166352;font-size:12px;background:#ddede7;border-radius:6px;padding:3px 8px}
.amber{color:#995807;background:#fff1d9}
#guide{margin:10px 0 14px;padding:8px 12px;background:#e3edee;border-left:3px solid #247773;font-size:13px}
.plots{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}
section{background:#fff;border:1px solid #d5e2e5;box-shadow:0 2px 4px #233c4603;border-radius:12px;padding:14px 17px;min-width:0}
.plot{height:239px;position:relative;touch-action:pan-y;cursor:crosshair}
svg{width:100%;height:100%;display:block;overflow:visible}
svg text{fill:#4f6870;font-size:11px}.leg{font-size:12px;gap:4px 10px;align-content:flex-start;min-height:43px;padding-top:6px}
.leg span,.leg button{display:inline-flex;align-items:center;gap:5px;padding:0;border:none}
.leg button[data-active=true]{font-weight:700;text-decoration:underline;text-underline-offset:3px}
.leg i{background:var(--c);height:3px;width:14px;display:inline-block}
.tip{position:absolute;pointer-events:none;white-space:nowrap;font-size:12px;border-radius:6px;background:#102f39f2;color:white;padding:7px 10px;z-index:1;line-height:1.65}
.tip i{display:inline-block;background:var(--c);width:7px;height:7px;border:1px solid white;margin-right:6px;border-radius:50%}
.hint{color:#526971;font-size:12px;min-height:38px}
.seek{gap:9px;padding:10px 0}.seek input{flex:1;min-width:70px;cursor:pointer;accent-color:#0d7766}
.seek output{font-weight:700;min-width:75px}.seek button{font-size:12px}.seek .linker{gap:5px}
table{margin-top:9px;width:100%;border-collapse:collapse;text-align:right;font-size:13px}
th,td{padding:6px;border-top:1px solid #e1eaec}th{color:#536a70;background:#f3f7f7;font-weight:500}
td:first-child,th:first-child{text-align:left}
td button{padding:1px 5px;border:0;background:transparent;font-weight:600;font-size:13px}
tbody tr{cursor:pointer}tbody tr.chosen,tbody tr:hover{background:#edf7f4}
.good{font-weight:600;color:#006653}.bad{font-weight:600;color:#ad3934}
#facts{padding:8px 10px;background:#f1f6f6;border-radius:8px;margin-top:8px;font-size:13px}
details{margin-top:10px;padding-top:7px;border-top:1px solid #d1dfe1}summary{cursor:pointer;color:#2f515c;font-size:13px;font-weight:600}
footer p{margin:5px 0}code{overflow-wrap:anywhere;font:12px/1.5 Consolas,monospace}
@media(max-width:1020px){main{padding:14px}.plots{grid-template-columns:1fr}.leg,.hint{min-height:0}.plot{height:235px}.note{flex-wrap:wrap}}
@media(max-width:850px){main{padding:10px}section{padding:12px}.plots{gap:10px}.subnav{margin:10px 0}nav button{font-size:13px;padding:7px 9px}header{gap:3px}
table,tbody,tr{display:block}thead{display:none}tr{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));padding:8px 0;border-top:1px solid #d8e4e5;gap:5px}td{display:block;padding:0 4px;border:0;text-align:left}td:first-child{grid-column:1/-1}td:not(:first-child):before{content:attr(data-k);display:block;font-size:11px;color:#516b73}td button{padding:1px 0}.plot{height:207px}.seek input{min-width:120px}}
</style></head>
<body><main>
<header><b>轮腿臂协同开关门</b><span id="stamp"></span></header>
<div class="subnav"><nav id="nav" aria-label="研究分组"></nav><label>起点与场景　<select id="sample"></select></label></div>
<div class="row"><h1 id="title"></h1><span id="status" class="badge"></span></div>
<div class="note"><p id="desc"></p></div>
<div id="guide"></div>
<div class="plots">
<section><div class="row"><h2>同起点轨迹</h2><select id="metric" aria-label="跨版本观察量"></select></div>
<div class="leg" id="leg0"></div><div class="plot" id="p0"></div><p class="hint" id="note0"></p></section>
<section><div class="row"><h2 id="chosen"></h2><select id="focus" aria-label="单条轨迹细节"></select></div>
<div class="leg" id="leg1"></div><div class="plot" id="p1"></div><p class="hint" id="note1"></p></section>
</div>
<div class="seek"><span id="origin"></span><input type="range" min="0" step="2" id="time" aria-label="相对时间"><output id="clock"></output>
<div id="jumps" class="linker"></div></div>
<section><div class="row"><h2>控制版本与判决</h2><span class="fine">选择表格中的控制版本，查看对应的指令与测量</span></div>
<table><thead><tr id="cols"></tr></thead><tbody id="rows"></tbody></table>
<div id="facts"></div></section>
<footer><p id="foot"></p>
<details><summary>读图说明、原始记录与复核范围</summary>
<p>曲线使用各自的真实物理时钟，末端圆点表示最后一个展示样本。没有按时间伸缩、失败后冻结或向终点外推。表内终角取整程结束时刻，开启曲线止于 OPEN 阶段，二者可能略有差异。门净力是门对机器人的三维合力模长，指垫法向力不能直接相加得到它。高频图保留净力最大值附近的 2 ms 物理样本。</p>
<p>动态分配在每个决策时刻比较纵向、偏航、升降、俯仰四个速度分量的 5 × 3 × 3 × 3 组合。联合组会评估 135 项，只有被选中的命令进入后续限幅。仅轮动把其他分量置零，存在重复候选。驻车与固定路径使用自己的底层控制，没有运行同一分配器。轮速来自实际下发给四个轮执行器的仿真指令，机身纵移来自实际姿态投影。</p>
<p>主动关门从同一握持结束状态分支。完整通过包括关门、保持、释放、撤臂、等待、收臂、退车、停车。放手组不做主动关门，夹偏与带载机身位移不适用。没有门锁模型。关门纵移参考和实测都以分支首样本归零，曲线只画带载关门与保持阶段，退出后的车身运动不计作带载协同。</p>
<p>仅展示已知几何和阶段的仿真开发案例。多个策略与载荷分支共享母起点，不能把轨迹数或时间步当作独立样本。图中不包含新训练、盲测或实机结论。</p>
<div id="sources"></div>
</details></footer>
</main>
<script>
'use strict';
const data=__DATA__, $=s=>document.getElementById(s);
const names={dynamic:'动态外载',monitor:'持续抓深',close:'主动关门'},palette=['#007764','#3366bb','#b3590d','#914fb0','#c24361','#5e7282'];
const label={angle:['门角','°'],body:['机身纵移','mm'],margin:['最小臂余量','°'],gap:['夹偏','mm'],depth:['轴向退出','mm'],force:['门净力','N'],gate:['负载信号',''],stall:['迟滞信号',''],brake:['制动信号',''],wheel:['轮速指令绝对峰','rad/s'],ref:['纵移参考','mm'],request:['新选速度','mm/s'],cmd:['限幅后速度','mm/s'],height:['高度参考','mm'],pitch:['俯仰参考','°'],yaw:['偏航参考','°'],predicted:['所选预测余量','°'],park:['驻车预测余量','°'],w0:['前轮 1','rad/s'],w1:['前轮 2','rad/s'],w2:['后轮 1','rad/s'],w3:['后轮 2','rad/s'],f1:['第 1 指','N'],f2:['第 2 指','N']};
const groups={velocity:['指令与限幅',['request','cmd']],wheels:['四轮实发指令',['w0','w1','w2','w3']],motion:['纵移参考与实测',['ref','body']],arm:['预测与实测臂余量',['margin','predicted','park']],signal:['受载、迟滞、制动',['gate','stall','brake']],turn:['偏航与俯仰参考',['yaw','pitch']],lift:['升降参考',['height']],grip:['轴向退出与夹偏',['depth','gap']],peak:['2 ms 接触力峰',['force','f1','f2']],one:['实测臂余量',['margin']],door:['实测门角',['angle']]};
label.torque=['计划外载','N·m'];label.choice=['候选编号',''];
groups.selection=['135 项中的选择',['choice']];groups.load=['外载力矩',['torque']];
const fmt=(n,k=3)=>n==null||!Number.isFinite(Number(n))?'—':Number(n).toFixed(k),sec=t=>t==null?'—':fmt(t/1000);
const esc=x=>String(x).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
let kind='dynamic',cases=[],panel=null,choice=0,t=0,rendered=[];
const get=()=>panel.rows[choice];
const paint=(i)=>palette[i%palette.length];
const dash=(r)=>r.cause?({door_force_limit:'超力',grip_gap:'夹偏越界',grip_base_or_handle_error:'夹偏或站位越界','timeout:open':'开启超时',loaded_force:'超力',lost_grip:'失握'}[r.cause]||r.cause):'未完成';
function series(r,key,i,detail=false){
 let z=detail?r.window:r.channels;if(!z||!z[key]||!z[key].length)return null;
 return {name:i<0?label[key][0]:r.name,x:z.t.slice(0,z[key].length),v:z[key].map(q=>q/1000),i,unit:label[key][1],key};
}
function options(node,items,chosen){
 $(node).innerHTML=items.map(([k,v])=>'<option value="'+k+'">'+esc(v)+'</option>').join('');
 if(items.some(([k])=>k===chosen))$(node).value=chosen;
}
function mode(key){
 kind=key;cases=data.panels.filter(p=>p.kind===kind);
 for(const btn of $('nav').children)btn.setAttribute('aria-pressed',String(btn.dataset.key===kind));
 options('sample',cases.map((p,i)=>[String(i),p.title]),'0'); selectCase();
}
function selectCase(){
 panel=cases[Number($('sample').value)];choice=0;
 options('metric',Object.keys(label).filter(k=>['angle','force','body','margin','gap','depth','gate','wheel','ref','stall','brake'].includes(k)&&panel.rows.some(r=>r.channels[k])).map(k=>[k,label[k][0]+(label[k][1]?' · '+label[k][1]:'')]),'angle');
 const closed=kind==='close',mon=kind==='monitor';
 $('title').textContent=panel.title+(closed?'，主动回程与放手对照':mon?'，4.5 秒后是否仍检查抓深':'，负载与机身响应');
 $('desc').textContent=panel.description;
 let n=panel.rows.length,done=panel.rows.filter(r=>r.verified!==false).length;
 $('status').textContent=kind==='dynamic'?('可读 '+n+'/'+panel.expected+' 条 · 整批核验 '+done+' 条'):'同一状态 · '+n+' 条分支';
 $('status').className='badge'+(done<panel.expected?' amber':'');
 if(mon){
  let q=data.monitor?.results;
  $('guide').textContent=q?'48 个已见起点，每种站位各 48 对。放宽检测时间后，驻车整程 '+q.station.full.old+' → '+q.station.full.new+'，联动 '+q.rolling.full.old+' → '+q.rolling.full.new+'。联动整程且双指连续 '+q.rolling.both.old+' → '+q.rolling.both.new+'，新增缺载 '+q.rolling.both.loss.join('、')+'。':'持续检测批次仍在核验。';
 }else if(closed){
  let a=panel.rows;
  $('guide').textContent='共同起始积分状态 '+a[0].integration.slice(0,12)+'。回程终角 '+fmt(a[0].end)+'°，原位终角 '+fmt(a[1].end)+'°，直接释放终角 '+fmt(a[2].end)+'°。表中放手对照仅评价释放与退出。';
 }else{
  let text=panel.onset!=null?'额外阻力从 '+sec(panel.onset)+' s 开始，峰值 '+fmt(panel.tau)+' N·m。在 '+sec(panel.cut)+' s '+(panel.profile==='sustain'?'继续保持约 3 秒后渐撤。':panel.profile==='release'?'突撤。':'反向助力约 3 秒后渐撤。'):'无额外外载，门本身仍有摩擦、阻尼和惯性。';
  $('guide').textContent=text+' 动态开发主面板整批已验 '+data.joint+'/576。'+(data.joint<576?'这是阶段快照。':'个案用于解释机制。');
 }
 $('origin').textContent=closed?'分支后':'开启后';
 const duration=Math.max(0,...panel.rows.map(r=>r.duration));
 $('time').max=duration;
 t=panel.cut??(closed?Math.round(duration*.55):Math.min(12000,Math.round(duration*.45)));
 choose(0,true);
}
function choose(i,reset=false){
 choice=i;const r=get();
 const list=Object.keys(groups).filter(k=>groups[k][1].every(name=>(k==='peak'?r.window:r.channels)[name]));
 let def=kind==='close'?'motion':kind==='monitor'?'grip':'wheels';
 if(!list.includes(def))def='door';
 options('focus',list.map(k=>[k,groups[k][0]]),reset?def:$('focus').value);
 if(!list.includes($('focus').value))$('focus').value=list[0];
 $('chosen').textContent=r.name;
 let events=[];
 if(panel.onset!=null)events.push(['加载',panel.onset],['分叉',panel.cut]);
 if(kind==='monitor'){events.push(['旧截止',4500]);if(r.switch!=null)events.push(['抓深触发',r.switch*1000]);}
 if(kind==='close'){
  const rec=panel.rows[0];events.push(['到位',rec.events[0][1]],['松手后',rec.events[2][1]]);
 }
 if(r.peakMs!=null)events.push(['力峰',r.peakMs]);
 if(r.firstMiss!=null)events.push(['首个缺载',r.firstMiss]);
 $('jumps').replaceChildren();
 for(const [s,v]of events){
  let b=document.createElement('button');b.textContent=s;
  b.onclick=()=>{if(s==='力峰'){$('focus').value='peak';draw()}point(v,true)};$('jumps').append(b);
 }
 rows();draw();
}
function rows(){
 const close=kind==='close',mon=kind==='monitor';
 const columns=['控制版本','判决','终角 °',close?'关门 s':'开启 s','整程 s','纵移 mm','臂余量 °','夹偏峰 mm','净力峰 N','缺载步',close?'接触功 J':mon?'分支触发 s':'非零决策 / 总数'];
 $('cols').innerHTML=columns.map(x=>'<th>'+x+'</th>').join('');
 $('rows').innerHTML=panel.rows.map((r,i)=>{
  const outcome=r.passive?'释放通过':r.full?'通过':dash(r);
  const parts=['<button style="color:'+paint(i)+'">'+esc(r.name)+'</button>',
   '<span class="'+(r.full||r.passive?'good':'bad')+'">'+esc(outcome)+'</span>',fmt(r.end),
   close?(r.passive?'—':fmt(r.close_s)):sec(r.duration),sec(r.total),fmt(r.dist,2),fmt(r.margin,2),fmt(r.gap),fmt(r.peak),
   r.passive||!r.duration?'—':r.miss,close?fmt(r.work):mon?fmt(r.switch):r.channels.request?r.actions+' / '+r.ticks:'—'];
  return '<tr class="'+(i===choice?'chosen':'')+'">'+parts.map((p,j)=>'<td data-k="'+columns[j]+'">'+p+'</td>').join('')+'</tr>';
 }).join('');
 [...$('rows').children].forEach((el,i)=>el.onclick=()=>choose(i));
 const r=get();
 $('facts').innerHTML='<b>'+esc(r.name)+'</b>　'+(close?'该分支': '开启段')+'净力峰 '+fmt(r.openPeak)+' N，发生在 '+sec(r.peakMs)+' s。'+
 (r.miss?' 有 '+r.miss+' 个 2 ms 样本未同时承载。':'')+
 (close?' 表中纵移只到关门结束。接触功为关门时机器人对门所做的功。':mon?' 开启超过 4.5 秒后仍检查抓深的版本标为持续。限时版的空白表示未进入该分支。':' 表内净力峰含保持段。非零决策数只统计分配器输出，固定与驻车的轮速命令另看实发曲线。');
 if(!r.duration)$('facts').textContent='本次在开启前终止。整程失败保留，但没有握持开启时序。';
 $('sources').innerHTML='<p>共同历史摘要 <code>'+esc(r.history||'未进入开启')+'</code></p>'+panel.rows.map(v=>'<code>'+esc(v.id)+'</code>').join('<br>');
}
function nearest(xs,x){
 let lo=0,hi=xs.length-1;
 while(lo<hi){let m=(hi+lo)>>1;if(xs[m]<x)lo=m+1;else hi=m}
 return lo&&x-xs[lo-1]<xs[lo]-x?lo-1:lo;
}
function chart(i,curves,rule,peaks=false){
 const e=$('p'+i),legend=$('leg'+i), W=e.clientWidth,H=e.clientHeight;
 legend.replaceChildren();
 if(!curves.length){e.textContent='没有对应的时序记录';return ()=>{};}
 curves.forEach((c,j)=>{
  c.color=paint(c.i<0?j:c.i);
  let item=document.createElement(i?'span':'button');item.innerHTML='<i style="--c:'+c.color+'"></i>'+esc(c.name);
  if(!i){item.dataset.active=c.i===choice; item.onclick=()=>choose(c.i)}legend.append(item);
 });
 const unit=curves[0].unit;
 const left=39,right=W-13,top=23,bottom=H-33;
 let x0=peaks?curves[0].x[0]:0,x1=peaks?curves[0].x.at(-1):i?Math.max(...curves.map(c=>c.x.at(-1))):Number($('time').max);
 let lo=Math.min(0,...curves.map(c=>Math.min(...c.v))),hi=Math.max(.001,...curves.map(c=>Math.max(...c.v)));
 if(rule!=null){lo=Math.min(lo,rule);hi=Math.max(hi,rule)}
 if(hi-lo<.0011){hi=1;lo=0}
 hi+=.055*(hi-lo);if(lo<0)lo-=.03*(hi-lo);
 const X=v=>left+(right-left)*(v-x0)/(x1-x0||1),Y=v=>top+(bottom-top)*(hi-v)/(hi-lo);
 const line=(x,y,u,v,color,attrs='')=>'<line x1="'+x+'" y1="'+y+'" x2="'+u+'" y2="'+v+'" stroke="'+color+'" '+attrs+'/>';
 const txt=(x,y,s,align='middle',color='#58747b')=>'<text x="'+x+'" y="'+y+'" text-anchor="'+align+'" style="fill:'+color+'">'+esc(s)+'</text>';
 let html='<svg viewBox="0 0 '+W+' '+H+'" aria-hidden="true">';
 for(let j=0;j<=4;j++){
  const v=lo+(hi-lo)*j/4;
  html+=line(left,Y(v),right,Y(v),'#e3ebed')+txt(left-5,Y(v)+4,fmt(v,hi-lo<1?2:hi-lo<15?1:0),'end');
 }
 if(lo<0)html+=line(left,Y(0),right,Y(0),'#b2c4c9');
 const steps=W<420?3:5;
 for(let j=0;j<=steps;j++){
  const x=x0+(x1-x0)*j/steps;
  html+=txt(X(x),bottom+19,fmt(x/1000,peaks?3:1),j===steps?'end':'middle');
 }
 html+=txt(1,12,unit||'系数','start')+txt(W-1,H-1,'s','end');
 const mark=(v,title,anchor='middle',color='#9b5a12')=>{
  if(v<x0||v>x1)return;
  html+=line(X(v),top,X(v),bottom,color,'stroke-dasharray="4 3"')+txt(X(v)+(anchor==='start'?3:anchor==='end'?-3:0),14,title,anchor,color);
 };
 if(peaks)mark(get().peakMs,'力峰',X(get().peakMs)>(W-29)?'end':'middle','#b53341');
 else if(panel.onset!=null){mark(panel.onset,'加','end');mark(panel.cut,'分','start');}
 else if(kind==='monitor'){mark(4500,'4.5 s','start');if(get().switch!=null&&get().switch>8)mark(get().switch*1000,'切换','start','#007764');}
 else if(kind==='close'){const stop=panel.rows[0].events[0][1];mark(stop,'回程到位',X(stop)>W-40?'end':'middle');}
 if(rule!=null)html+=line(left,Y(rule),right,Y(rule),'#bd3547','stroke-dasharray="4 3"');
 for(const c of [...curves].sort((a,b)=>Number(a.i===choice)-Number(b.i===choice))){
  const points=c.x.map((v,k)=>((c.key==='choice'||c.key==='request')&&k?fmt(X(v),2)+','+fmt(Y(c.v[k-1]),2)+' ':'')+fmt(X(v),2)+','+fmt(Y(c.v[k]),2)).join(' ');
  html+='<polyline fill="none" points="'+points+'" stroke="'+c.color+'" stroke-width="'+(c.i===choice?2.6:1.65)+'" opacity="'+(!i&&c.i!==choice?.78:1)+'" stroke-linejoin="round"/>';
  html+='<circle cx="'+X(c.x.at(-1))+'" cy="'+Y(c.v.at(-1))+'" r="3" fill="'+c.color+'"/>';
 }
 html+='<g id="cursor'+i+'">'+line(0,top,0,bottom,'#253944','stroke-dasharray="3 2"')+'</g></svg><div class="tip" hidden></div>';
 e.innerHTML=html;const tip=e.querySelector('.tip'),cursor=$('cursor'+i);
 function locate(evt){let x=Math.min(right,Math.max(left,evt.clientX-e.getBoundingClientRect().left));point(x0+(x1-x0)*(x-left)/(right-left),true)}
 e.onpointerenter=locate;e.onpointermove=locate;e.onpointerdown=locate;e.onpointerleave=evt=>{if(evt.pointerType!=='touch')point(t,false)};
 return function(time,show){
  const active=time>=x0&&time<=x1;
  cursor.style.display=active?'':'none';const x=X(time);
  cursor.setAttribute('transform','translate('+x+' 0)');
  tip.hidden=!show||!active;
  if(tip.hidden)return;
  let body='<b>'+sec(time)+' s</b>';
  for(const c of curves){
   const j=nearest(c.x,time),limit=peaks?1:55*data.stride;
   let s=(Math.abs(c.x[j]-time)>limit?'—':fmt(c.v[j])+unit);
   body+='<br><i style="--c:'+c.color+'"></i>'+esc(c.name)+'　'+s;
  }
  tip.innerHTML=body;tip.style.top='21px';tip.style.left=Math.max(0,Math.min(W-tip.offsetWidth,x+12+tip.offsetWidth>W?x-10-tip.offsetWidth:x+12))+'px';
 };
}
function point(v,show){
 t=Math.max(0,Math.min(Number($('time').max),Math.round(v/2)*2));$('time').value=t;$('clock').textContent=sec(t)+' s';
 for(const render of rendered)render(t,show);
}
function draw(){
 const k=$('metric').value,r=get(),f=$('focus').value,peak=f==='peak';
 let cmp=panel.rows.map((v,i)=>series(v,k,i)).filter(Boolean);
 let detail=groups[f]?groups[f][1].map(j=>series(r,j,-1,peak)).filter(Boolean):[];
 const rule=k==='force'?6:k==='gap'?5:k==='depth'&&kind==='monitor'?1.65:null;
 rendered=[chart(0,cmp,rule),chart(1,detail,peak?6:null,peak)];
 $('note0').textContent=(panel.onset!=null?'“加”为加载起点，“分”为载荷分叉。':kind==='monitor'?'虚线为限时版的检测截止。':'')+
 (rule===6?'红线为握持期净力上限 6 N。':rule===5?'红线为抓偏上限 5 mm。':rule===1.65?'红线为 1.65 mm 抓深触发值。':'')+
 (k==='gate'?'负载信号是无量纲门控系数，与实际外力矩不同。':' 鼠标悬停或点按曲线查看最近采样值。');
 const hints={wheels:'仿真器四轮实际下发的有符号轮速。左右轮轴定义不同，应结合机身纵移判断前进方向。',motion:'参考与实测纵移均以毫米表示。关门后的撤臂与退车另外计时。',velocity:'当前新选择影响后续动作。限幅后速度对应此刻实际使用的路径速度，仍需经过底层轮速跟踪。',arm:'实测是六轴最小剩余角。两个预测是当前时刻对候选终点的估计，预测退化时允许为负。',signal:'门控系数无量纲。几何和固定组也记录诊断信号，这不意味着同一信号驱动了机身。',turn:'显示机身姿态参考，单位度。转向依赖腿部让位与轮速配合。',peak:'净力峰附近保留逐个 2 ms 样本。实线为不同物理量，红虚线是握持期净力上限 6 N。',grip:'轴向退出量为带符号的几何投影，总夹偏是三维距离。双指同时承载仍可能出现夹偏越界。',lift:'此处为高度参考，单位 mm。',one:'六轴关节中离限位最近的剩余角。',door:'曲线取自实测门角。'};
 hints.selection='编号 0 至 134 按速度组合排列。选择的编号不代表好坏。每拍重新决策，仍须经过限幅才影响执行器。';
 if(kind==='close')hints.motion='参考与实测均以分支起点归零。只显示关门和保持阶段，忽略放手后的退车。';
 hints.load='按计划重建的外载力矩。负值阻碍开启，正值助力，核对实际峰值与累计冲量。控制器不读取载荷标签。';
 $('note1').textContent=hints[f]||'尚无对应时序。';
 point(peak?r.peakMs:t,false);
}
$('stamp').textContent='M1 × Piper H　/　仿真开发记录　/　北京时间 '+data.at;
$('foot').textContent='普通曲线每 '+data.stride*100+' ms 取样，力峰局部图为 2 ms。动态程序整批核验 '+data.closed+'/'+data.expected+'，其中主面板 '+data.joint+'/576。不同分支共享初态，本页为案例分析。';
for(const [k,s] of Object.entries(names)){
 let btn=document.createElement('button');btn.textContent=s;btn.dataset.key=k;btn.onclick=()=>mode(k);
 btn.disabled=!data.panels.some(p=>p.kind===k);$('nav').append(btn);
}
$('sample').onchange=selectCase;$('metric').onchange=draw;$('focus').onchange=draw;
$('time').oninput=()=>point(Number($('time').value),true);$('time').onblur=()=>point(t,false);
let delay;window.onresize=()=>{clearTimeout(delay);delay=setTimeout(draw,100)};
if(data.panels.length)mode(data.panels[0].kind);else $('title').textContent='尚无可显示的同起点记录';
</script></body></html>"""


def render(data):
    for _ in range(4):
        script=json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('</','<\\/')
        result=HTML.replace('__DATA__',script).encode()
        if len(result)<2_000_000:
            return result
        for p in data['panels']:
            for r in p['rows']:
                r['channels']={k:v[::2] for k,v in r['channels'].items()}
        data['stride']*=2
    raise ValueError('unexpected payload size')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stdout',action='store_true')
    parser.add_argument('--out',type=Path,default=ROOT/'result.html')
    opt=parser.parse_args()
    assert __debug__
    data=collect()
    result=render(data)
    if opt.stdout:
        sys.stdout.buffer.write(result)
        return
    with tempfile.NamedTemporaryFile(dir=opt.out.parent,delete=False,suffix='.part') as f:
        f.write(result)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name,opt.out)
    print(dict(at=data['at'],bytes=len(result),sha256=sha(result),panels=len(data['panels']),
               verified=data['closed'],joint=data['joint'],sample_ms=100*data['stride']))


if __name__=='__main__':
    main()
