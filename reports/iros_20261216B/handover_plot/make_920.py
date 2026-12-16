"""Offline 920 scientific figure. Python 3.10+, NumPy, Pillow, Microsoft YaHei or Noto CJK.
python -B make_920.py --d54     # read-only SSH, only returns the verified small plot data
python -B make_920.py           # regenerate from co-located data_920.json
python -B make_920.py --root /path/to/iros-dynamic-20261216  # read existing local originals
"""
def collect(path):
    import hashlib,json,math,numpy as np
    from pathlib import Path
    base=Path(path)
    def sha(b):return hashlib.sha256(b).hexdigest()
    def read(p):return json.loads(p.read_bytes())
    records=[]
    prior=None
    for group in ['joint3','joint1','letgodwell','letgoresidual']:
        new=group.startswith('letgo')
        d=base/'extra/handover' if new else base
        uid=group+'-push15-920-both-sustain-p6'
        p=d/'receipts'/(uid+'.json')
        r=read(p)
        plan=read(d/'registry.json' if new else d/'delivery/joint04.plan.json')
        tasks=plan['jobs'][0] if new else plan['jobs']
        assert r['id']==uid and r['case'] in tasks and r['build']==plan['build']
        assert r['pass_strict']==(r['pass_p6'] and r['arm_min_rad']>=0)
        if prior:
            assert all(prior[k]==r[k] for k in ('prefix','initial','opening','profile','task','off_tick'))
            assert prior['case']['env']==r['case']['env']
            if new:
                assert all(prior[k]==r[k] for k in ('open_steps','contact_trace_sha','decision_sha'))
                assert dict(prior['case'],handover=None)==dict(r['case'],group='joint3',handover=None)
        else:prior=r
        def arrays(folder,keys,digest):
            f=d/folder/(uid+'.npz')
            with np.load(f,allow_pickle=False)as src:vals=[src[k] for k in keys]
            b=f.read_bytes() if folder=='decisions' else b''.join(v.tobytes() for v in vals)
            assert sha(b)==r[digest] and all(np.isfinite(v).all() for v in vals)
            return tuple(v.astype(float) for v in vals)
        y,=arrays('films',['sample'],'physical_sha')
        x,door=arrays('snapshots',['x','door'],'trace_sha')
        c,=arrays('contacts',['sample'],'contact_trace_sha')
        q,=arrays('decisions',['sample'],'decision_sha')
        start=r['opening'];n=r['open_steps'];steps=r['steps']-start
        iy=y[:,0].astype(int)-start
        ix=x[:,0].astype(int)-start
        assert np.array_equal(y[:,0],np.arange(0,r['steps'],10))
        assert np.array_equal(iy[y[:,65]==1],ix[ix<n])
        assert np.array_equal(iy[y[:,65]==1][::5],q[:,0])
        assert np.array_equal(c[:,0],np.arange(n)) and np.array_equal(c[:,0],door[:n,0])
        assert np.array_equal(c[iy[y[:,65]==1],5:7],y[y[:,65]==1,60:62])
        assert np.all(c[:,7]==1) and r['off_fingers']==0
        events={k:round(t*500)-start for k,t in r['events']}
        assert events['open']==n and ('final' in events)==r['pass_strict']
        release=events['hold']
        assert np.array_equal(door[:,0],np.arange(release))
        angle=np.degrees(y[:,32])
        first=int(np.flatnonzero((iy>=release)&(np.max(y[:,60:62],axis=1)<=.01))[0])
        assert np.max(y[first-1,60:62])>.01
        z=int(iy[first])
        env=r['case']['env']
        cut=r['off_tick'];tau=env['torque_Nm'];fr=env['friction_Nm']
        def oppose(j):
            u=min(1.,max(0.,(j-env['onset']+1)/env['ramp']))
            return tau*u*max(0.,1.-max(0,j-cut-1499)/env['slow_fall'])
        assert abs(-.002*math.fsum(oppose(j) for j in range(steps))-r['applied_impulse_Nms'])<1e-8
        tplateau=cut+1499
        below=next(j for j in range(tplateau,tplateau+env['slow_fall']+1) if oppose(j)<=fr)
        if group=='joint3':
            assert r['failure']=='unexpected_contact:robot_panel' and r['last']=='release'
            assert abs(r['peak_N']-r['release_peak_N'])<1e-9
        else:assert r['pass_strict']
        row=dict(group=group,id=uid,build=r['build'],receipt_sha256=sha(p.read_bytes()),opening_step=start,
                 hashes={k:r[k]for k in ('prefix','decision_sha','physical_sha','trace_sha','contact_trace_sha')},
                 status=r['failure']or'pass',events_ms={k:2*v for k,v in events.items()},stop_ms=2*steps,
                 last_film_ms=int(iy[-1])*2,last_film_angle=float(angle[-1]),last_deg=r['door_deg'],
                 hold_start_ms=n*2,release_ms=release*2,both_off_ms=z*2,prior_both_N=y[first-1,60:62].tolist(),
                 torque_release_Nm=oppose(release),torque_off_Nm=oppose(z),impulse_Nms=r['applied_impulse_Nms'],
                 release_peak_N=r['release_peak_N'],load_peak_N=r['peak_loaded_N'],
                 angle_samples=[[int(t)*2,round(a,6)] for t,a in zip(iy,angle)if 9350<=t*2<=12000])
        if new:
            h=r['handoff']
            assert h['start']==start+n and h['release']==start+release
            # The fixed projection tangent is the last actually sampled OPEN tangent.
            phi=float(door[n-1,1])+math.atan2(-.095,.724)
            tangent=-np.array([math.cos(phi),math.sin(phi)])
            errors=[];data=[]
            for j,v in h['force_trace']:
                t=n+j
                i=int(np.searchsorted(ix,t))
                assert ix[i]==t and n<=t<release
                ft=float(np.median(x[i-5:i+1,40:42]@tangent))
                errors.append(abs(ft-v));data.append([2*t,abs(v)])
            assert max(errors)<1.e-6
            row.update(hold_sha=h['first_hold_digest'],force_trace=data,max_rebuild_error=max(errors))
            if group=='letgoresidual':
                first_ok=next(t for t,v in data if v<=1.25)
                assert first_ok+2==2*release
        records.append(row)
    assert records[2]['hold_sha']==records[3]['hold_sha']
    assert records[2]['force_trace']==records[3]['force_trace'][:len(records[2]['force_trace'])]
    return dict(slot=920,profile='sustain',task='push15',origin='open',dt_ms=2,film_ms=20,
                peak_Nm=tau,friction_Nm=fr,plateau_end_ms=2*tplateau,cross_ms=2*below,
                torque_zero_ms=2*(tplateau+env['slow_fall']),cases=records)

def render(a,path):
    import os,math
    from pathlib import Path
    from PIL import Image,ImageDraw,ImageFont
    from functools import lru_cache
    colors=['#bb3c29','#235ea5','#8053a4','#00786b']
    dark='#122f44';slate='#465f71';light='#dce6eb';amber='#945816'
    labels=['联合原规则','固定移动','延长保持','残余估力反馈']
    rs=a['cases']
    W,H=1680,1730
    S=2
    im=Image.new('RGB',(W*S,H*S),'white')
    d=ImageDraw.Draw(im)
    @lru_cache(None)
    def font(n,b):
        f=os.environ.get('CJK_BOLD' if b else 'CJK_NORMAL')
        if not f:
            f=(r'C:\Windows\Fonts\msyhbd.ttc' if b else r'C:\Windows\Fonts\msyh.ttc') if os.name=='nt' else (
            '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc' if b else '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
        return ImageFont.truetype(f,n*S,index=2 if 'NotoSansCJK' in f else 0)
    def text(x,y,t,n=21,col=dark,b=False,anchor='lm'):
        d.text((round(x*S),round(y*S)),str(t),font=font(n,b),fill=col,anchor=anchor)
    def line(pts,col=light,width=1):
        d.line([(round(x*S),round(y*S)) for x,y in pts],fill=col,width=round(width*S),joint='curve')
    def dashed(x0,y0,x1,y1,col=light,w=1):
        n=math.ceil(math.hypot(x1-x0,y1-y0)/13.)
        for i in range(n):
            line([(x0+(x1-x0)*j/n,y0+(y1-y0)*j/n)for j in (i,i+.53)],col,w)
    def rect(x,y,X,Y,c):
        d.rectangle((round(x*S),round(y*S),round(X*S),round(Y*S)),fill=c)
    def circle(x,y,c,r=7):
        d.ellipse((round((x-r)*S),round((y-r)*S),round((x+r)*S),round((y+r)*S)),fill=c,outline='white',width=S*2)
    def cross(x,y,c):
        for k in (-1,1):line([(x-8,y-8*k),(x+8,y+8*k)],c,4)
    def triangle(x,y,c):
        d.polygon([(round(X*S),round(Y*S)) for X,Y in [(x,y-11),(x-10,y+8),(x+10,y+8)]],fill=c)
    def title(y,s):
        text(54,y,s,26,dark,True)
    def stamp(ms):return '%.3f'%(ms/1000.)
    X0,X1=278,1626
    def x(t):return X0+(t-9400)/(11900-9400)*(X1-X0)
    ticks=[9500,10000,10500,11000,11500]
    cross_t=a['cross_ms']
    def panel(y0,y1,lo,hi,levels,fmt,shade=False):
        def y(v):return y1-(v-lo)*(y1-y0)/(hi-lo)
        if shade:rect(x(a['plateau_end_ms']),y0,x(a['torque_zero_ms']),y1,'#fcf6ec')
        for t in ticks:line([(x(t),y0),(x(t),y1)],'#e8edf1')
        for v in levels:
            line([(X0,y(v)),(X1,y(v))])
            text(X0-18,y(v),fmt%v,19,slate,False,'rm')
        line([(X0,y0),(X0,y1),(X1,y1)],'#7b91a0',1.5)
        dashed(x(cross_t),y0,x(cross_t),y1,amber,1.6)
        for t in ticks:text(x(t),y1+21,'%.1f'%(t/1000.),18,slate,False,'mm')
        return y
    text(54,54,'920 号推门 15°　｜　释放时机与门板回弹',39,dark,True)
    text(56,107,'同一抓稳前缀，阻挡力矩先持续再渐撤。横轴从进入开启阶段计时，四条轨迹按同一物理时钟对齐。',23,slate)
    for i,(label,col) in enumerate(zip(labels,colors)):
        left=[56,407,757,1100][i]
        line([(left,158),(left+48,158)],col,5)
        text(left+61,158,label+'  '+['joint3','joint1','dwell','residual'][i],22,col,True)
    line([(54,192),(1626,192)],light,2)
    title(228,'A　释放时剩余多少阻挡力矩')
    text(1618,228,'按已执行的载荷时程重建，累计冲量与回执一致',20,slate,False,'rm')
    y=panel(270,451,0,2.12,[0,.5,1,1.5,2],'%.1f',True)
    text(54,312,'反向外力矩',22,dark,True)
    text(54,347,'模长 / N·m',21,slate)
    tip=a['peak_Nm'];fr=a['friction_Nm'];t1=a['plateau_end_ms'];t2=a['torque_zero_ms']
    dashed(X0,y(fr),X1,y(fr),amber,1.5)
    line([(X0,y(tip)),(x(t1),y(tip)),(x(t2),y(0)),(X1,y(0))],dark,4)
    text(X0+15,y(tip)+29,'1.993 N·m',20,dark,True)
    text(x(t1)+117,287,'10.058 s  平台末步',19,slate)
    text(x(cross_t)+16,y(fr)-24,'10.984 s  首次不高于铰链摩擦量级 0.481 N·m',19,amber,True)
    text(x(t2)+12,y(0)-25,'11.278 s  归零',19,slate)
    for r,col in zip(rs,colors):
        circle(x(r['both_off_ms']),y(r['torque_off_Nm']),col,8)
    title(526,'B　进入释放与指端卸载')
    triangle(715,524,slate);text(734,525,'进入释放',19,slate)
    circle(900,524,slate,8);text(920,525,'两指首次均不高于阈值',19,slate)
    cross(1213,524,colors[0]);text(1233,525,'撞板终止',19,colors[0])
    text(1620,525,'时间 / s',19,slate,False,'rm')
    for t in ticks:line([(x(t),554),(x(t),784)],'#e4ebef')
    dashed(x(cross_t),554,x(cross_t),784,amber,1.6)
    for j,(r,col) in enumerate(zip(rs,colors)):
        v=580+j*59
        left=x(r['release_ms']);right=x(r['both_off_ms'])
        text(54,v,labels[j],22,col,True)
        line([(x(r['hold_start_ms']),v),(left,v)],'#a2b3bd',3)
        line([(left,v),(right,v)],col,5)
        triangle(left,v,col);circle(right,v,col,9)
        text((left+right)/2,v-19,stamp(r['release_ms'])+' → '+stamp(r['both_off_ms']),19,col,True,'mm')
        if j==0:
            end=x(r['stop_ms'])
            dashed(right+11,v,end-8,v,col,1.5);cross(end,v,col)
            text(end+29,v,'10.944 s  释放阶段触碰门板',20,col,True)
    line([(X0,790),(X1,790)],'#7b91a0',1.5)
    for t in ticks:text(x(t),811,'%.1f'%(t/1000.),18,slate,False,'mm')
    title(857,'C　门角随松手的变化')
    text(1618,857,'实线取 50 Hz 姿态，红叉单列停止回执，不续画失败轨迹',20,slate,False,'rm')
    y=panel(896,1102,12.8,15.03,[13.,13.5,14.,14.5,15.],'%.1f')
    text(54,956,'实测门角 / °',22,dark,True)
    for j in (2,3,1,0):
        r,col=rs[j],colors[j]
        a0=[(x(t),y(v)) for t,v in r['angle_samples'] if 9400<=t<=11900]
        line(a0,col,5 if j==2 else 3)
    for r,col in zip(rs,colors):
        loss=r['both_off_ms'];circle(x(loss),y(dict(r['angle_samples'])[loss]),col,7)
    cross(x(rs[0]['stop_ms']),y(rs[0]['last_deg']),colors[0])
    text(x(rs[0]['stop_ms'])+30,y(rs[0]['last_deg'])-9,'终止角 12.988°',20,colors[0],True)
    text(x(9450),y(13.38),'10.930 s 最后一次姿态采样为 13.058°',19,slate)
    text(x(11070),y(14.22),'三条通过轨迹在此区间门角接近',18,slate)
    title(1165,'D　反馈组何时允许释放')
    text(1620,1165,'连续六个已结束观测窗口的切向残余估力中位数取绝对值',20,slate,False,'rm')
    y=panel(1200,1362,1.,3.36,[1.,1.5,2.,2.5,3.],'%.1f')
    text(54,1248,'切向估力',22,dark,True)
    text(54,1281,'绝对值 / N',21,slate)
    dashed(X0,y(1.25),X1,y(1.25),amber,1.5)
    text(X0+13,y(1.25)-18,'允许阈值 1.25 N',19,amber,True)
    hist=rs[3]['force_trace']
    line([(x(t),y(v))for t,v in hist],colors[3],4)
    for t,v in hist[-2:]:circle(x(t),y(v),colors[3],6)
    text(x(11050),1224,'11.070 s　1.262 N',19,slate)
    text(x(11050),1260,'11.090 s　1.231 N，满足条件',19,colors[3],True)
    text(x(11050),1297,'11.092 s　下一子步进入释放',19,colors[3],True)
    text(1618,1383,'开启后时间 / s',18,slate,False,'rm')
    titles=['策略','卸载时外矩 / N·m','释放峰力 / N','撤臂完成 / s','终止或停车 / s','末态门角 / °','结果']
    xx=[54,525,783,1012,1266,1468,1626]
    line([(54,1416),(1626,1416)],dark,2)
    for i,(u,h) in enumerate(zip(xx,titles)):text(u,1442,h,20,dark,True,'rm' if i else 'lm')
    line([(54,1469),(1626,1469)],light,1.5)
    for j,r in enumerate(rs):
        when=r['events_ms'].get('retreat_arm')
        values=[labels[j],fmt3(r['torque_off_Nm']),fmt3(r['release_peak_N']),stamp(when) if when else '未进入',
                stamp(r['stop_ms']),fmt3(r['last_deg']),'通过' if r['status']=='pass' else '撞板']
        for i,(u,h) in enumerate(zip(xx,values)):
            text(u,1493+39*j,h,21,colors[j] if i in (0,6) else dark,i in (0,6),'rm' if i else 'lm')
    line([(54,1637),(1626,1637)],dark,2)
    text(54,1667,'指端卸载取释放后两指法向力首次同时 ≤ 0.01 N 的 20 ms 采样。释放峰力来自逐步回执，具体峰值时刻未单列。',19,slate)
    text(54,1701,'竖虚线是外载与铰链摩擦量级的事后对照。固定移动改变了机身路径，其余三组共享开启历程。仅 920 号开发条件。',19,slate)
    im.resize((W,H),Image.Resampling.LANCZOS).save(path,optimize=True)

def fmt3(v):
    return f'{v:.3f}'

if __name__=='__main__':
    from pathlib import Path
    import json,sys,inspect,subprocess as sp,argparse
    assert __debug__
    parser=argparse.ArgumentParser(description=__doc__)
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument('--d54',action='store_true')
    modes.add_argument('--root',type=Path)
    args=parser.parse_args()
    loc=Path(__file__).resolve().parent
    src=loc/'data_920.json'
    if args.d54:
        code=inspect.getsource(collect)+"\nimport json\nprint(json.dumps(collect('.'),allow_nan=False))\n"
        cmd="cd /root/autodl-tmp/iros-dynamic-20261216 && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 ionice -c 3 nice -n 19 chrt -i 0 /root/autodl-tmp/.mm04-py312/bin/python -B -"
        payload=json.loads(sp.check_output(['ssh','-o','BatchMode=yes','-T','d54',cmd],input=code.encode()))
    elif args.root:payload=collect(args.root)
    else:payload=json.loads(src.read_bytes())
    if args.d54 or args.root:src.write_bytes((json.dumps(payload,ensure_ascii=False,indent=1,allow_nan=False)+'\n').encode())
    render(payload,loc/'sustain_920.png')
