"""Standalone offline dashboard for D54 iros-factor-20261216.
From the data directory: python -B src/dashboard.py [--watch 60] [--out result.html]
Use --stdout for a single read-only render to a pipe. No controller or simulator imports.
"""
import argparse
import csv
import datetime as dt
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import time
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np

FACT = ['cmp40w0p0','cmp40w0p1','cmp40w1p0','cmp40w1p1','cmp00w0p0','cmp00w1p1']
CRITICAL = [403,411,93,510]
LAWS = ['base','combined','reserve','relief','depth','finish']
HAND = {'handbase':4,'handprobe':20,'handtransfer':39}
TASK = ['push15','push25','pull60']
PROFILE = ['quiet','sustain','release','reverse']
METHOD = ['station_feedback','fixed_path_feedback','geometric_trigger','motion_only_trigger','contact_trigger']
WAVES = ['load%02d'%i for i in range(1,9)]
REG = '2ef719a81c953b7c2848a366070fadf2ed70996c3ee53912d50cd98e5d4ae5c5'
BJ = dt.timezone(dt.timedelta(hours=8))
def check(ok,label):
    if not ok:
        raise ValueError(label)

def read(path):
    return json.loads(path.read_bytes())

def sha(data):
    return hashlib.sha256(data).hexdigest()

def ident(c):
    return '-'.join((c['group'],c['task'],str(c['env']['slot']),c['dr'],c['profile'],c['law']))

def table(root):
    data={'done':False,'cells':[],'n':0,'old':0,'new':0,'repeat':0,'roots':0}
    meta=root/'analysis.json'
    if not meta.exists() or not (root/'cells.csv').exists():
        return data,{}
    a=read(meta)
    content=(root/'cells.csv').read_bytes()
    check(sha(content)==a['output_sha256']['cells.csv'],'analysis and CSV are from different snapshots')
    lookup={}
    for r in csv.DictReader(io.StringIO(content.decode('utf-8-sig'))):
        key=(r['root'],r['group'])
        check(key not in lookup and r['group'] in FACT, 'duplicate cell')
        lookup[key]=r
        data['cells'].append(dict(root=r['root'],g=FACT.index(r['group']),s=r['stratum'],
            ok=int(r['full']),both=int(r['both']),loss=int(r['missing']),fail=r['failure'],
            sec=float(r['open_s']),deg=round(float(r['final_deg']),3),peak=round(float(r['peak_N']),3),
            gap=round(float(r['gap_mm']),4),body=round(float(r['body_mm']),2),id=r['source_id'],
            reuse=r['source']=='reuse'))
    check(a['verified_cells']==len(lookup) and a['expected_cells']==224,'factor count')
    for j,g in enumerate(FACT):
        rows=[r for r in data['cells'] if r['g']==j]
        agg=a['panels']['all' if j<4 else 'high']['cells'][g]
        check([agg['n'],agg['full'],agg['both']]==[len(rows),sum(r['ok'] for r in rows),
              sum(r['both'] for r in rows)],'analysis summary '+g)
    data.update(done=a['complete'],n=len(lookup),old=a['reused'],new=a['new'],repeat=len(a['replays']),
                roots=a['roots'],oracle=a['panels']['all']['oracle4']['full']['extra'])
    return data,lookup

def collect_stage(root,name,expected):
    folder=root/'delivery'
    p=folder/(name+'.plan.json')
    mark=folder/(name+'.verified.json')
    out=dict(name=name,n=0,expected=expected,settled=False,planned=p.is_file())
    if not out['planned']:
        return out,[]
    plan=read(p)
    check(plan['stage']==name and len(plan['jobs'])==expected and
          sha(json.dumps(plan['sources'],sort_keys=True).encode())==plan['build'],name+' plan')
    data=[]
    jobs=set()
    for c in plan['jobs']:
        k=ident(c)
        check(k not in jobs and '/' not in k and '\\' not in k, name+' identifiers')
        jobs.add(k)
        f=root/'receipts'/(k+'.json')
        if not f.is_file():
            continue
        r=read(f)
        check(r['id']==k and r['case']==c and r['build']==plan['build'] and r['env']==c['env']['slot']
              and r['task']==c['task'] and r['profile']==c['profile'] and r['group']==c['group'], k+' identity')
        check(r['pass_strict']==(r['pass_p6'] and r['arm_min_rad']>=0)
              and 0<=r['both_steps']<=r['open_steps']<=r['steps'] and
              (not r['pass_strict'] or (len(r['events'])==13 and r['open_steps']>0 and not r['failure'])),k+' verdict')
        data.append(r)
    out['n']=len(data)
    if len(data)==expected and mark.is_file():
        v=read(mark)
        check(v['count']==len(data) and v['build']==plan['build'] and v['success']==sum(r['pass_strict'] for r in data)
              and v['steps']==sum(r['steps'] for r in data),name+' verified')
        out['settled']=True
    return out,data

def compact(r):
    return dict(id=r['id'],slot=r['env'],ok=int(r['pass_strict']),
        both=int(r['pass_strict'] and r['both_steps']==r['open_steps']),
        sec=round(r['open_steps']*.002,3),loss=r['open_steps']-r['both_steps'],
        deg=round(r['door_deg'],3),peak=round(r['peak_N'],3),gap=round(r['tcp_mm'],4),
        fail=r['failure'] or ('' if r['pass_strict'] else 'arm_limit'))

def series(root,r):
    k=r['id']
    def arrays(folder,keys,h):
        with np.load(root/folder/(k+'.npz'),allow_pickle=False) as z:
            a=[z[n] for n in keys]
        check(sha(b''.join(x.tobytes() for x in a))==r[h] and all(np.isfinite(x).all() for x in a),
              k+' '+folder)
        return a[-1].astype(float)
    n=r['open_steps']
    if not n:
        return {}
    y=arrays('films',['sample'],'physical_sha')
    d=arrays('snapshots',['x','door'],'trace_sha')[:n]
    c=arrays('contacts',['sample'],'contact_trace_sha')
    y=y[y[:,65]>0]
    idx=y[:,0].astype(int)-r['opening']
    check(c.shape==(n,9) and len(d)==n and np.array_equal(d[:,0],np.arange(n))
          and np.array_equal(c[:,0],d[:,0]) and np.allclose(c[:,8],np.degrees(d[:,1]),rtol=0,atol=1e-5)
          and np.array_equal(idx,np.arange((-r['opening'])%10,n,10))
          and np.allclose(c[idx,8],np.degrees(y[:,32]),rtol=0,atol=2e-5),k+' timebase')
    miss=np.flatnonzero(c[:,7]==0)
    check(len(miss)==n-r['both_steps'] and np.array_equal(c[:,7],np.minimum(c[:,5],c[:,6])>.01),k+' contact count')
    # Body position is sampled at 50 Hz. Project world displacement onto initial forward heading.
    w,x,yq,z=y[0,4:8]/np.linalg.norm(y[0,4:8])
    v=np.array([1-2*(yq*yq+z*z),2*(x*yq+z*w)])
    body=1000*(y[:,1:3]-y[0,1:3])@(v/np.linalg.norm(v))
    bs=np.unique(np.r_[np.arange(0,len(idx),max(1,len(idx)//195)),len(idx)-1])
    # Preserve event extrema along with each distinct 2 ms contact loss.
    bounds={403:(26,34),411:(46,55.01),93:(29.88,30.19),510:(30.5,30.84)}[r['env']]
    lo,hi=[round(t*500) for t in bounds]
    dense=np.arange(lo,min(n,hi+1),1 if hi-lo<400 else 15)
    windows=np.arange(0,n,max(1,n//165))
    pick=np.unique(np.r_[windows,dense,n-1,miss,np.argmax(d[:,3]),np.argmax(d[:,4]),
                         np.argmin(c[:,5]),np.argmin(c[:,6]),np.argmax(c[:,1])]).astype(int)
    bs=np.unique(np.r_[bs,np.flatnonzero((idx>=lo)&(idx<=hi))])
    sample=np.c_[d[pick,1]*180/np.pi,d[pick,4],d[pick,3],c[pick,5:7],c[pick,1],c[pick,2]]
    return dict(time=(pick*2).tolist(),points=np.rint(1000*sample.T).astype(int).tolist(),
                body=[(idx[bs]*2).tolist(),np.rint(1000*body[bs]).astype(int).tolist()],
                miss=(miss*2).tolist(),focus=[round(t*1000) for t in bounds])

def hand(root,lookup):
    blocks=[]
    rows=[]
    traces={}
    history={}
    source=root/'delivery/hand-inputs.json'
    expected=read(source) if source.exists() else {}
    for name,count in HAND.items():
        meta,arr=collect_stage(root,name,count)
        blocks.append(meta)
        for r in arr:
            q=compact(r)
            n=r['env']
            v=r['case']['intervention']
            check(r['task']=='pull60' and r['profile']=='quiet' and r['case']['balance']==.4 and
                  r['applied_peak_Nm']==0 and r['reseat']['intervention']==v and
                  (not expected or r['case'] in expected[name]),r['id']+' hand input')
            q.update(v=LAWS.index(v),block=name,action=[round(r['reseat']['actions'][k]['peak_mm'],3)
              for k in ('axial','side_relief','jaw_relief_reduction','finish')])
            old=lookup.get(('拉'+str(n),FACT[3]))
            if old:
                check(old['prefix']==r['prefix'] and old['initial']==r['initial'] and
                      int(old['opening'])==r['opening'],r['id']+' prefix')
                if v=='base':
                    check(all(old[a]==r[a] for a in ('digest','trace_sha','physical_sha','contact_trace_sha')),
                          r['id']+' replay')
                q['prev']=[int(old['full']),int(old['both'])]
            if n in CRITICAL:
                check(name!='handtransfer' and history.setdefault(n,r['prefix'])==r['prefix'],r['id']+' hand')
                token='/'.join(r[a] for a in ('trace_sha','physical_sha','contact_trace_sha'))
                if token not in traces:
                    traces[token]=series(root,r)
                q['trace']=list(traces).index(token)
            else:
                check(name=='handtransfer' and v=='combined',r['id']+' transfer')
            rows.append(q)
    return dict(blocks=blocks,rows=rows,traces=list(traces.values()))

def midarc(root,lookup,h):
    info,first=collect_stage(root,'middle',12)
    back,second=collect_stage(root,'middleback',42)
    result=[]
    target=None
    names=[]
    folder=root/'delivery'
    if back['planned']:
        groups={c['group'] for c in read(folder/'middleback.plan.json')['jobs']}
        check(len(groups)==1,'middleback selection')
        target=next(iter(groups))
    for stage,arr in [(info,first),(back,second)]:
        path=folder/(stage['name']+'.scores.json')
        stage['settled']=stage['settled'] and path.exists()
        if stage['settled']:
            scores={s['id']:s for s in read(path)}
            check(len(scores)==len(arr),stage['name']+' score count')
            for r in arr:
                z=scores[r['id']]
                check(z['passed']==r['pass_strict'] and z['loss']==r['off_fingers'] and
                      z['deg']==r['door_deg'] and z['reason']==r['failure'],r['id']+' score')
    done=folder/'mid.done.json'
    closed=done.is_file() and info['settled'] and (not target or back['settled'])
    if closed:
        mark=read(done)
        expected='mid%02d'%mark['winner'] if mark['winner'] is not None else None
        check(target==expected and mark['regression']==len(second),'middle verification')
    if target:
        names.append(target)
    if 'mid03' not in names and any(r['group']=='mid03' for r in first):
        names.append('mid03')
    transfers=[]
    for r in sorted(first+second,key=lambda x:(x['env'],x['group'])):
        k=r['id']
        env=r['env']
        g=r['group']
        q=compact(r)
        check((env==403 or g==target) and r['case']['intervention']=='combined'
              and r['profile']=='quiet' and r['task']=='pull60',k+' middle condition')
        old=lookup.get(('拉'+str(env),FACT[3]))
        if old:
            check(old['prefix']==r['prefix'] and old['initial']==r['initial'] and
                  int(old['opening'])==r['opening'],k+' middle prefix')
            q['prev']=[int(old['full']),int(old['both'])]
        q.update(name=g,pulse=r['midarc']['extra_pulses'],mid=[round(x,3) for x in r['midarc']['peak_mm']])
        (result if env==403 else transfers).append(q)
        if env in CRITICAL and g in names:
            q.update(v=6+names.index(g),trace=len(h['traces']),
                action=[round(r['reseat']['actions'][x]['peak_mm'],3)
                    for x in ('axial','side_relief','jaw_relief_reduction','finish')])
            h['traces'].append(series(root,r))
            h['rows'].append(q)
    return dict(target=target,names=names,closed=closed,screen=info,back=back,
                rows=result,others=transfers)

def load(root):
    blocks=[]
    rows=[]
    reg=root/'delivery/load_registry.json'
    if reg.exists():
        check(read(reg)['input_sha256']==REG,'unrecognized load design')
    equiv,_=collect_stage(root,'equiv',4)
    plans={}
    for j,name in enumerate(WAVES):
        meta,arr=collect_stage(root,name,60)
        if meta['planned']:
            plans[name]=read(root/'delivery'/(name+'.plan.json'))['jobs']
            check(reg.exists() and equiv['settled'],name+' equivalence or registration')
        pairs=root/'delivery'/(name+'.pairs.json')
        meta['settled']=meta['settled'] and pairs.is_file()
        if meta['settled']:
            x=read(pairs)
            check(x['stage']==name and x['prefixes_verified']==3 and x['branch_sets']==15,name+' pairs')
            meta['reached']=x['branches_reached']
            meta['distinct']=x['branch_sets_distinct']
        seen=set()
        common={}
        for r in arr:
            q=compact(r)
            t=TASK.index(r['task'])
            p=PROFILE.index(r['profile'])
            m=METHOD.index(r['case']['policy'])
            check(q['slot']==601+j+t*8 and (t,p,m) not in seen and r['adaptive']['policy']==METHOD[m],
                  r['id']+' cell')
            seen.add((t,p,m))
            start=(r['initial'],r['opening'],r['prefix'],r['case']['env'])
            check(common.setdefault(t,start)==start,r['id']+' mismatched physical start')
            cutoff=r['off_tick']
            q.update(t=t,p=p,m=m,b=j,body=r['adaptive']['end_body_mm'],
                     reached=bool(r['open_steps']>cutoff),window=bool(r['open_steps']>=cutoff+150))
            if q['body'] is not None:
                q['body']=round(q['body'],2)
            rows.append(q)
        blocks.append(meta)
    if len(plans)==8:
        check(sha(json.dumps(plans,sort_keys=True).encode())==REG,'load plans changed')
    return dict(blocks=blocks,rows=rows,equiv=equiv)

def new_panels(root):
    """Report only complete matched sets. Partial cells count toward progress, not the comparison."""
    def cells(mode):
        transfer=mode=='transfer'
        groupnames=['refStill','refMoving','newStill','newMoving'] if transfer else ['devFixed','reactstatic','reactdepth','reactcoupled']
        pretty=['旧手端 · 驻车','旧手端 · 联动','新手端 · 驻车','新手端 · 联动'] if transfer else ['原固定路径','只加中段方案','加早期抓深','抓深与估力']
        total=192 if transfer else 96
        by={};n=0
        for i in range(1,5):
            fn=root/'delivery'/(mode+('%02d'%i)+'.plan.json')
            if not fn.exists():continue
            plan=read(fn)
            for c in plan['jobs']:
                path=root/'receipts'/(ident(c)+'.json')
                if not path.exists():continue
                r=read(path)
                check(r['case']==c and r['build']==plan['build'],path.name)
                n+=1
                idx=(r['env'],r['profile'])
                g=by.setdefault(idx,{})
                g[c['group']]=r
                if not transfer and 'devFixed' not in g:
                    old=root/'receipts'/('devFixed-pull60-%d-both-%s-p6.json'%idx)
                    if old.exists():g['devFixed']=read(old)
        complete={}
        for k,g in by.items():
            if set(g)!=set(groupnames):continue
            start=next(iter(g.values()))
            check(all(r['case']['env']==start['case']['env'] and r['prefix']==start['prefix'] and r['initial']==start['initial'] for r in g.values()),'group match')
            complete[k]=g
        title='新扰动 · 驻车与联动' if transfer else '动态拉门 · 早期抓深反馈'
        p=[f'<article style="min-width:0"><h3>{title}</h3><p>已到 {n} / {total} · 完整配对 {len(complete)} 组</p>',
           f'<progress value="{n}" max="{total}" style="width:100%;accent-color:#168d83"></progress>']
        if complete:
            p.append('<div style="overflow-x:auto"><table style="width:100%;min-width:290px;font-size:13px"><tr><th>方法</th><th>整程</th><th>连续</th><th>救回 / 退化</th></tr>')
            for j,label in enumerate(groupnames):
                ok=both=gain=loss=0
                for g in complete.values():
                    v=g[label]
                    a=v['pass_strict']
                    b=g[groupnames[j%2 if transfer else 0]]['pass_strict']
                    ok+=a;both+=a and v['both_steps']==v['open_steps']
                    gain+=int(a and not b);loss+=int(b and not a)
                net='—' if j<(2 if transfer else 1) else f'{gain} / {loss}'
                p.append(f'<tr><td>{pretty[j]}</td><td>{ok}</td><td>{both}</td><td>{net}</td></tr>')
            p.append('</table></div>')
        p.append('<p style="font-size:13px">'+('固定机身方式，比较新旧手端。旧版与新版共享每个初态。' if transfer else '固定移动路径，与上一节原固定路径比较。原版 32 项复用，不重复计数。')+'</p></article>')
        return ''.join(p)
    return '<section id="newcases"><h2><span class="no">04</span>手端能否迁移到其他条件</h2><p>表中只计全部方法已齐的同条件对照，连续要求整程通过且开启全程双指有载。未齐前不做方法排序。</p><div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,400px),1fr));gap:26px">'+cells('transfer')+cells('react')+'</div></section>'

def result(root):
    f,ref=table(root)
    h=hand(root,ref)
    mid=midarc(root,ref,h)
    l=load(root)
    timepoint=dt.datetime.now(BJ).strftime('%Y-%m-%d %H:%M:%S')
    obj=dict(f=f,h=h,l=l,mid=mid,at=timepoint)
    s=json.dumps(obj,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<','\\u003c')
    return HTML.replace('<footer>',new_panels(root)+'<footer>').replace('__JSON__',s).encode(),obj

def render(args):
    html,data=result(args.root.resolve())
    if args.stdout:
        sys.stdout.buffer.write(html)
        return
    path=args.out.resolve()
    if path.is_file():
        # A periodic invocation need not touch the snapshot when only its clock changes.
        a=html.replace(data['at'].encode(),b' ')
        import re
        if a==re.sub(rb'\d{4}-\d\d-\d\d \d\d:\d\d:\d\d',b' ',path.read_bytes()):
            return
    with tempfile.NamedTemporaryFile('wb',dir=path.parent,suffix='.part',delete=False) as tmp:
        tmp.write(html)
        tmp.flush()
        os.fsync(tmp.fileno())
    os.replace(tmp.name,path)
    print(data['at'],str(path),len(html),'bytes',data['f']['n'],len(data['h']['rows']),len(data['l']['rows']),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path.cwd())
    p.add_argument('--out',type=Path,default=Path('result.html'))
    p.add_argument('--watch',type=int,default=0,metavar='SECONDS')
    p.add_argument('--stdout',action='store_true')
    args=p.parse_args()
    if args.watch and (args.watch<10 or args.stdout):
        p.error('periodic writes require --watch >= 10 and no --stdout')
    while True:
        try:
            closed=(args.root/'delivery/closed.json').is_file()
            render(args)
            if closed:
                return
        except Exception as exc:
            if not args.watch:
                raise
            print('Previous snapshot retained.',type(exc).__name__,str(exc),file=sys.stderr,flush=True)
        if not args.watch:
            return
        time.sleep(args.watch)

HTML = r'''<!DOCTYPE html><html lang="zh-CN"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:">
<title>轮腿与手臂协同开门 · 实验结果</title>
<style>
:root{color-scheme:light;--navy:#132e42;--ink:#16344a;--sub:#4e6979;--paper:#f1f5f6;--green:#007d72;--greenlight:#ddf4ee;--line:#d8e3e7;--blue:#2a64b0;--red:#ab392b;--amber:#8a5308;--bg:#fff}
*{box-sizing:border-box}html{scroll-behavior:smooth;scroll-padding-top:12px}body{margin:0;font:15px/1.58 system-ui,"Microsoft YaHei","PingFang SC",sans-serif;color:var(--ink);background:var(--paper);font-variant-numeric:tabular-nums}main,.shell{max-width:1200px;margin:auto;padding:0 24px}header{background:var(--navy);color:white;padding:24px 0 21px;border-bottom:4px solid #24bca3}.row,nav,.controls,.hrow{display:flex;align-items:center;gap:12px;flex-wrap:wrap}.row{justify-content:space-between}.hrow{gap:22px}.over{font-size:12px;letter-spacing:1.5px;font-weight:650;color:#83e4d2}h1,h2,h3,p{margin:0}h1{font-size:clamp(23px,3vw,34px);letter-spacing:1px;line-height:1.45;margin:3px 0 6px}header p{font-size:13px;color:#c8dae4}nav{gap:5px}a{color:inherit}nav a{text-decoration:none;padding:8px 12px;border:1px solid #567382;border-radius:7px;font-size:14px}nav a:hover{background:#27526a}section{background:white;border:1px solid var(--line);padding:22px 25px 24px;border-radius:14px;margin:17px 0 0}h2{font-size:21px;margin-bottom:3px}h3{font-size:16px;margin:2px 0 6px}.no{color:var(--green);font:650 17px/1.4 ui-monospace,monospace;margin-right:12px}.sub,small,footer,.note{color:var(--sub);font-size:13px}.note{padding:12px 14px;background:#f4f7f8;border-radius:7px;margin:10px 0}.banner{margin:16px 0;padding:12px 16px;border-left:4px solid var(--green);color:#10574f;background:#e9f7f3;font-size:15px}.counts{display:flex;gap:1px;background:var(--line);border:1px solid var(--line);overflow:hidden;border-radius:8px;margin:13px 0}.counts>div{flex:1;background:#fff;padding:12px 15px}.counts strong{font-size:24px;font-weight:650;display:block;line-height:1.4}strong{font-weight:650}select,button{font:inherit;font-size:14px;border:1px solid #c3d3d9;background:white;color:var(--ink);padding:6px 10px;border-radius:6px;cursor:pointer}select:hover,button:hover{border-color:var(--green)}button.on{background:var(--navy);color:white;border-color:var(--navy)}button:focus-visible,select:focus-visible,a:focus-visible{outline:3px solid #da9719;outline-offset:2px}.controls{margin:12px 0;gap:7px}label{color:var(--sub);font-size:13px}label select{margin-left:6px}.scroll{overflow:auto;max-width:100%;padding-bottom:4px}table{border-collapse:collapse;font-size:14px;width:100%;white-space:nowrap}th,td{padding:8px 10px;text-align:right;border-bottom:1px solid #e6edef}th{font-weight:550;color:var(--sub);font-size:13px;background:#f5f8fa}th:first-child,td:first-child{text-align:left}tbody tr:hover{background:#f5faf9}.tag{display:inline-block;font-size:12px;font-weight:600;padding:2px 7px;border-radius:4px;white-space:nowrap}.ok,.tone2{color:#096656;background:var(--greenlight)}.bad,.tone0{background:#ffe8e2;color:var(--red)}.soft,.tone1{background:#fff0cf;color:var(--amber)}.wait{color:#567082;background:#eaf0f2}.chartgrid{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:14px}.bar{display:inline-block;vertical-align:middle;border-radius:2px;overflow:hidden;width:100%;height:10px;background:#e3eaee}.bar>i{height:100%;display:block;background:var(--green)}.bar>i.sky{background:var(--blue)}.ratio{display:grid;grid-template-columns:1fr 55px;gap:6px;align-items:center;min-width:120px}.legend{display:flex;gap:12px;flex-wrap:wrap;font-size:13px;color:var(--sub);align-items:center}.legend span:before{content:"";display:inline-block;width:9px;height:9px;border-radius:2px;background:var(--key);margin-right:5px}.matrix{display:grid;gap:2px;margin-top:10px;align-items:center}.matrix .lab{font-size:12px;color:var(--sub);line-height:1.3}.matrix button{min-height:24px;border:1px solid transparent;padding:0;text-align:center;font-size:11px;line-height:24px;border-radius:3px} .matrix .tip{font-size:10px;line-height:14px;color:var(--sub);text-align:center;letter-spacing:-.5px}.matrix .chosen{border:1px solid #18374b;box-shadow:0 0 0 1px #18374b inset}.matrix .tone2{background:#b5e4d8}.matrix .tone1{background:#f6ce7c}.matrix .tone0{background:#efaba1}.tick{font-size:13px;font-weight:500;color:var(--green)}.plot{overflow:hidden;border:1px solid var(--line);padding:12px;border-radius:8px;position:relative}svg{width:100%;height:auto;display:block;overflow:visible;touch-action:pan-y}svg text{fill:#5e7583;font-size:12px}.marker{font-size:12px;min-height:21px;display:flex;gap:12px;align-items:center;flex-wrap:wrap}.blue{color:var(--blue)}.green{color:var(--green)}.blue:before,.green:before{content:'━ ';font-weight:800}.blocks{display:grid;grid-template-columns:repeat(8,1fr);gap:7px;margin:15px 0}.blocks>div{padding:10px;background:#f4f8f9;border-radius:7px}.blocks b{font-size:13px;display:block;white-space:nowrap}.blocks .bar{height:5px}.wrap{word-break:break-all}.detail{font:12px/1.45 ui-monospace,Consolas,monospace;white-space:normal;overflow-wrap:anywhere;color:#526a7e}details{margin-top:11px}summary{color:var(--blue);cursor:pointer;font-size:14px;padding:6px 0}footer{padding:18px 0 32px}.frozen{color:#aad6e8;font-size:12px;letter-spacing:0}.pick{background:transparent;padding:2px 7px;font-size:13px}.dim{font-size:12px;color:#567181}.softline{border:0;border-top:1px solid var(--line);margin:18px 0}.muted{color:var(--sub)}.mt{margin-top:12px}
@media(max-width:820px){main,.shell{padding:0 12px}section{padding:16px 13px}h2{font-size:18px}.chartgrid{grid-template-columns:1fr}.blocks{grid-template-columns:repeat(4,1fr)}.counts{display:grid;grid-template-columns:1fr 1fr}.controls{gap:5px}.hrow{gap:8px}.counts strong{font-size:21px}td,th{padding:7px}.counts>div{padding:9px}.ratio{min-width:100px}nav a{font-size:13px;padding:6px 9px}.marker{font-size:12px}.plot{padding:9px}}
@media(max-width:475px){.blocks{grid-template-columns:repeat(2,1fr)}.plot{padding:8px}.controls button,select{font-size:13px}section{border-radius:9px}.banner{font-size:14px}}
@media print{body{background:#fff}.scroll{overflow:visible}section{break-inside:avoid}nav{display:none}*{print-color-adjust:exact}table{font-size:11px}th,td{padding:4px}}
</style></head><body>
<header><div class="shell row"><div><div class="over">IROS　/　M1 + PIPER H　 <span class="frozen">已知门几何 · 仿真开发</span></div>
<h1>轮腿与手臂协同开门</h1><p id="stamp"></p></div>
<nav><a href="#factor">01 轮腿对照</a><a href="#hand">02 抓持修正</a><a href="#loads">03 外载干预</a></nav></div></header>
<main>
<section id="factor">
<div class="row"><h2><span class="no">01</span>同一手臂控制下，机身参与的效果</h2><span id="fstate"></span></div>
<p id="fsub" class="sub"></p><div id="lead" class="banner"></div>
<div class="row"><h3>轮动 × 腿部调姿</h3>
<label>起点范围<select id="scope"><option value="all">全部 44 个已见起点</option><option value="pull">仅拉门 · 43 个</option><option value="core">早期组 · 8 个</option><option value="near90">201–212</option><option value="high">高阻两组 · 24 个</option><option value="high4">401–412</option><option value="high5">501–512</option></select></label></div>
<div id="ftable" class="mt"></div><div id="fdelta" class="note"></div>
<div class="row"><h3>逐起点结果</h3><div class="legend"><span style="--key:#70c8b1">通过且连续</span><span style="--key:#f0be61">通过但有缺载</span><span style="--key:#e99485">整程失败</span><span>点选色格查看详情</span></div></div>
<div class="scroll"><div class="matrix" id="matrix"></div></div><div id="cellinfo" class="note"></div>
<p class="sub">整程要求原 13 阶段通过且机械臂关节不越界。连续还要求开启期每个 2 ms 子步双指法向力均超过 0.01 N。四种方案共用 0.40 手端减载系数，驻车保留支撑稳定环。高阻子组另列两项无减载对照。</p>
</section>
<section id="hand">
<div class="row"><h2><span class="no">02</span>抓深、侧向减载与末段牵引</h2><div class="tick">前拉 60° · 无额外外力矩</div></div>
<p class="sub">四个反例参与了方法设计，下面把它们与其余 39 个已见拉门起点分开。基线在原联动控制上复演，组合版加入三种手端修正。</p>
<div id="handcounts" class="counts"></div><div id="htotals"></div>
<div id="midsummary" class="note"></div><details><summary>中段修正的 12 个开发候选及回归结果</summary><div id="midtable"></div></details>
<div class="controls" id="casebar"></div>
<div class="row"><h3 id="htitle"></h3><label>蓝线对照原版<select id="law"></select></label></div>
<div class="mt" id="hcompare"></div><div class="note" id="hmsg"></div>
<div class="row"><div class="legend"><b class="green">原版</b><b id="blue" class="blue"></b><span style="--key:#bf4432">单指或双指缺载</span></div>
<div class="controls"><button id="local" class="on">关键时段</button><button id="whole">开启全段</button></div></div>
<div class="chartgrid" id="plots"></div><p class="sub mt" id="plothint"></p>
<details><summary>查看手端动作幅度、任务编号与迁移样本</summary><div id="hdetail"></div><div id="transfer"></div></details>
</section>
<section id="loads">
<div class="row"><h2><span class="no">03</span>加载、突撤和反向时的机身控制</h2><div id="loadcount"></div></div>
<p class="sub">24 个新开发起点，每个起点包含 4 种外载和 5 种控制。8 批各 60 项，共 480 条。分批验证后进入统计，同一物理起点的不同载荷相互关联。</p>
<div class="blocks" id="progress"></div>
<div class="controls"><label>任务<select id="task"></select></label><label>外载<select id="profile"></select></label><label>参照<select id="ref"></select></label><label>判据<select id="metric"><option value="ok">整程</option><option value="both">整程且连续</option></select></label></div>
<div id="ltable"></div><div class="note" id="ldelta"></div>
<div class="row"><h3>逐任务对照</h3><label>条件<select id="loadcase"></select></label></div><div id="lsample" class="mt"></div>
<p class="sub mt">持续后渐撤、突撤、反向后渐撤在分叉前采用相同的阻力过程。分叉前失败保留在整程统计中，不能解释为对分叉后载荷变化的响应。驻车、固定路径和三类触发控制均使用同一 P6 操作框架。</p>
</section>
<footer>离线快照 · 数据取自 analysis.json、cells.csv、delivery 和逐案回执。四个手端反例的曲线另核对 snapshots、films、contacts 三类数组摘要。页面无外部请求，重新生成后刷新可查看新结果。结论只适用于以上仿真开发起点。<a href="#">返回顶部</a></footer>
</main><script type="application/json" id="record">__JSON__</script><script>
'use strict';
const D=JSON.parse(document.getElementById('record').textContent), F=D.f, H=D.h, L=D.l,
$=id=>document.getElementById(id), html=(id,v)=>$(id).innerHTML=v, txt=(id,v)=>$(id).textContent=v;
const names=['驻车','只调姿','只轮动','轮腿联动','驻车无减载','联动无减载'],
tasks=['推 15°','推 25°','拉 60°'],profiles=['无额外力矩','持续后渐撤','突撤','反向后渐撤'],
methods=['驻车','固定路径','几何触发','仅运动触发','接触触发'],
laws=['原版','组合修正','只补抓深','只减载','抓深与减载','只加强末段'],
cases=[403,411,93,510],focus=['回正耗尽后夹偏','最后 9 秒门角进展','双指短时缺载','双指短时缺载'];
const esc=v=>String(v??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c])),
fmt=(v,n=2)=>v==null?'—':Number(v).toFixed(n),sum=(a,k)=>a.reduce((s,r)=>s+Number(r[k]),0),
opt=(a,all='')=>(all?'<option value="-1">'+all+'</option>':'')+a.map((n,i)=>'<option value="'+i+'">'+n+'</option>').join(''),
tag=(s,c='wait')=>'<span class="tag '+c+'">'+esc(s)+'</span>',
frac=(a,b)=>b?a+' / '+b:'—',
table=(cols,rows)=>'<div class="scroll"><table><thead><tr>'+cols.map(s=>'<th>'+s+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>',
reason=f=>({'grip_base_or_handle_error':'站位或夹偏越界','timeout:open':'开启超时','door_force_limit':'门力超限','lost_grip':'失去抓持','arm_limit':'关节越界','wheel_support_or_tilt':'轮支撑或倾角越界','persistent_grip_phase_wheel_slip':'轮滑超限','operation_station_drift':'站位漂移'}[f]||f||'未通过'),
verdict=r=>!r?tag('未结算'):r.ok?tag(r.both?'通过且连续':'通过但有缺载',r.both?'ok':'soft'):tag(reason(r.fail),'bad'),
paint=(a,k,col='')=>'<div class="ratio"><div class="bar"><i class="'+col+'" style="width:'+(a.length?100*sum(a,k)/a.length:0)+'%"></i></div><b>'+frac(sum(a,k),a.length)+'</b></div>',
median=(a,k)=>{let v=a.map(r=>r[k]).filter(x=>x!=null).sort((a,b)=>a-b),n=v.length;return n?fmt((v[(n-1)>>1]+v[n>>1])/2):'—'},
grouped=(a,id)=>{let map=new Map();for(let r of a){let k=id(r);if(!map.has(k))map.set(k,[]);map.get(k).push(r)}return [...map.values()]},
shift=(p,k)=>[p.filter(([a,b])=>!a[k]&&b[k]).length,p.filter(([a,b])=>a[k]&&!b[k]).length];
txt('stamp','D54 · '+D.at+' 北京时间　｜　离线结果快照');
html('fstate',tag(F.done?'已结算 '+F.n+' / 224':'未结算 '+F.n+' / 224',F.done?'ok':'soft'));
txt('fsub','覆盖 '+F.roots+' 个抓稳历史，新增 '+F.new+' 个条件，复用 '+F.old+' 个历史单元。另有 '+F.repeat+' 条基线复演，单独核验。');
let selected='拉403',selg=3;
function factor(){
 const scope=$('scope').value, all=F.cells.filter(r=>scope==='all'||scope==='pull'&&r.root[0]==='拉'||scope==='high'&&r.s.startsWith('high')||r.s===scope),
 groups=scope.startsWith('high')?[0,1,2,3,4,5]:[0,1,2,3],rows=all.filter(r=>groups.includes(r.g)),
 blocks=grouped(rows,r=>r.root).sort((a,b)=>Number(a[0].root.slice(1))-Number(b[0].root.slice(1))||a[0].root.localeCompare(b[0].root)),
 pairs=blocks.map(a=>[a.find(r=>r.g===0),a.find(r=>r.g===3)]).filter(v=>v.every(Boolean));
 if(!F.cells.length){txt('lead','等待分析完成，尚无可核验的矩阵。');return}
 let [s,j]=[0,1].map(i=>pairs.map(p=>p[i])),n=pairs.length;
 txt('lead',n?'同起点配对 '+n+' 组。'+(sum(s,'ok')===sum(j,'ok')?'驻车与联动各完成 '+sum(s,'ok')+' 次。':'驻车完成 '+sum(s,'ok')+' 次，联动完成 '+sum(j,'ok')+' 次。')+'再要求开启期双指持续承载，驻车通过 '+sum(s,'both')+' 次，联动通过 '+sum(j,'both')+' 次。':'暂无完整配对。');
 html('ftable',table(['控制','整程通过','通过且连续','整程失败起点','通过但有缺载','开启时长中位数¹'],groups.map(g=>{
   let z=rows.filter(r=>r.g===g),ids=a=>a.map(r=>esc(r.root)).join('、')||'—';
   let b=z.filter(r=>r.ok&&!r.both);
   return [names[g],paint(z,'ok'),paint(z,'both','sky'),ids(z.filter(r=>!r.ok)),b.length>4?'<span title="'+ids(b)+'">'+b.length+' 个起点</span>':ids(b),median(z.filter(r=>r.ok),'sec')+' s'];
 })));
 let [g,l]=shift(pairs,'ok'),[u,v]=shift(pairs,'both');
 txt('fdelta',n?'从驻车改成联动，整程救回 '+g+' 次、退化 '+l+' 次。连续判据救回 '+u+' 次、退化 '+v+' 次。¹ 时长只取各自通过的样本。':'等待同起点对照。');
 const width=blocks.length;
 $('matrix').style.gridTemplateColumns='84px repeat('+width+', minmax(19px,1fr))';
 $('matrix').style.minWidth=(84+width*22)+'px';
 let matrix='<div class="lab">起点</div>'+blocks.map(a=>'<div class="tip">'+a[0].root.slice(0,1)+'<br>'+a[0].root.slice(1)+'</div>').join('');
 for(let g of groups){
 matrix+='<div class="lab">'+names[g]+'</div>'+blocks.map((b,i)=>{
   let r=b.find(x=>x.g===g); if(!r)return '<span class="tip">·</span>';
   let label=r.root+' '+names[g]+' '+(r.ok?(r.both?'通过且连续':'缺载 '+r.loss+' 步'):reason(r.fail));
   return '<button class="tone'+(r.ok+r.both)+'" data-i="'+i+'" data-g="'+g+'" aria-label="'+esc(label)+'" title="'+esc(label)+'">'+(r.ok?(r.both?'':'!'):'×')+'</button>';
 }).join('')}
 html('matrix',matrix);
 function choose(b){
  if(!b)return;
  let r=blocks[+b.dataset.i].find(r=>r.g===+b.dataset.g);
  selected=r.root;selg=r.g;
  $('matrix').querySelector('.chosen')?.classList.remove('chosen'); b.classList.add('chosen');
  html('cellinfo','<b>'+esc(r.root)+' · '+names[r.g]+'</b>　'+verdict(r)+'　终角 '+fmt(r.deg,3)+'°　开启 '+fmt(r.sec,3)+' s　夹偏峰值 '+fmt(r.gap,4)+' mm　峰力 '+fmt(r.peak,3)+' N　机身纵移 '+fmt(r.body)+' mm　缺载 '+r.loss+' 步<div class="detail">'+(r.reuse?'复用':'新增')+' · '+esc(r.id)+' '+esc(r.fail)+'</div>');
 }
 $('matrix').onclick=e=>choose(e.target.closest('button'));
 let i=blocks.findIndex(b=>b[0].root===selected);
 choose($('matrix').querySelector('[data-i="'+i+'"][data-g="'+selg+'"]')||$('matrix').querySelector('button'));
}
$('scope').onchange=factor;factor();
let active=403, zoom=true;
const MID=D.mid; laws.push(...MID.names.map(k=>'中段修正 '+k));
const hb=H.blocks, hd=H.rows, handRows=(i,v)=>hd.find(r=>r.v===v&&r.slot===i),
state=b=>b.settled?'已结算':b.planned?'未结算':'待运行',
transfer=hd.filter(r=>r.block==='handtransfer'),
refpairs=transfer.filter(r=>r.prev).map(r=>[{ok:r.prev[0],both:r.prev[1]},r]);
html('handcounts',hb.map((b,i)=>'<div><small>'+['原版复演','手端干预','其余起点迁移'][i]+'</small><strong>'+b.n+' / '+b.expected+'</strong>'+tag(state(b),b.settled?'ok':'wait')+'</div>').join('')+
'<div><small>迁移组整程 / 已回执</small><strong>'+frac(sum(transfer,'ok'),transfer.length)+'</strong><small>其中通过且连续 '+sum(transfer,'both')+' 条</small></div>');
html('htotals',table(['开发起点',...laws.slice(0,6)],cases.map(i=>['<button class="pick" data-sample="'+i+'">拉 '+i+' ↘</button>',...laws.slice(0,6).map((v,m)=>verdict(handRows(i,m)))])));
function lawMenu(){
 const available=laws.map((n,i)=>i&& (i<6||handRows(active,i))?'<option value="'+i+'">'+n+'</option>':'').join('');
 html('law',available);$('law').value=handRows(active,6)?'6':'1';
}
lawMenu();
let midselected=MID.target||MID.names[0],firstmid=MID.rows.find(r=>r.name===midselected),back=MID.others;
let midstatus=MID.target?(MID.closed?'已结算':'已选候选，回归未结算'):(MID.closed?'筛选结束，无通过候选':'开发筛选未结算');
html('midsummary','<b>403 号中段修正</b>　'+tag(midstatus,MID.closed?'ok':'soft')+'　筛选回执 '+MID.screen.n+' / 12，其中通过 '+sum(MID.rows,'ok')+' 条。'+
 (firstmid?esc(midselected)+' '+(firstmid.ok?'通过整程':'未完成整程')+'，终角 '+fmt(firstmid.deg,3)+'°，缺载 '+firstmid.loss+' 步。':'')+
 (MID.target?(back.length?'其余已见起点回归已返回 '+back.length+' / 42 条，其中整程通过 '+sum(back,'ok')+' 条，整程且连续 '+sum(back,'both')+' 条。':'其余 42 个已见起点等待回归结果。'):'')+
 '12 个配置重复使用同一个起点，单列为开发结果。');
let bar=arr=>table(['条件','整程','终角 / °','开启 / s','缺载步','峰力 / N','夹偏 / mm','额外回正','侧向 / mm','轴向 / mm','切向 / mm'],
 arr.map(r=>[esc(r.name)+' · '+r.slot,verdict(r),fmt(r.deg,3),fmt(r.sec,3),r.loss,fmt(r.peak,3),fmt(r.gap,4),r.pulse,...r.mid.map(x=>fmt(x,3))]));
html('midtable','<p class="sub">后三列显示中段新增的参考峰值。mid00 复演组合版。'+state(MID.screen)+'。</p>'+bar(MID.rows)+
(back.length?'<h3 class="mt">候选回归 · '+state(MID.back)+'</h3>'+bar(back):''));

let graph=[];
function plot(el,key,title,unit,records){
 let cols=['#007d72','#2a64b0'];
 let lines=records.map((r,j)=>{
   let w=r&&H.traces[r.trace];if(!w||!w.time)return null;
   let [x,y]=key===7?w.body:[w.time,w.points[key]],data=[];
   for(let i=0;i<x.length;i++)if(!zoom||(x[i]>=w.focus[0]&&x[i]<=w.focus[1]))data.push([x[i],y[i]/1000]);
   if(!data.length)return null;
   return {data,miss:new Set(w.miss),color:cols[j],label:j?laws[r.v]:'原版'}
 });
 let rows=lines.filter(Boolean).flatMap(l=>l.data);
 if(!rows.length){el.innerHTML='<h3>'+title+'</h3><small>该时间段暂无实测记录。</small>';return}
 let xs=rows.map(v=>v[0]),ys=rows.map(v=>v[1]),x0=Math.min(...xs),x1=Math.max(...xs),y0=Math.min(...ys),y1=Math.max(...ys);
 let limit=key===1?5:key===2?6:null;
 if(limit!==null)y1=Math.max(y1,limit);
 if(key===3||key===4)y0=Math.min(y0,0);
 let pad=Math.max((y1-y0)*.09,.003);
 y0-=pad;y1+=pad;
 const width=530,height=195,X=x=>58+451*(x-x0)/Math.max(1,x1-x0),Y=y=>14+146*(y1-y)/(y1-y0);
 let p='<svg viewBox="0 0 530 195" role="img" aria-label="'+title+'随开启时间变化">';
 for(let i=0;i<=4;i++){
  let y=y0+i*(y1-y0)/4,x=x0+i*(x1-x0)/4;
  p+='<path stroke="#dfe8ea" d="M58 '+Y(y)+'H509"/><text x="50" y="'+(Y(y)+4)+'" text-anchor="end">'+fmt(y,(y1-y0)<.1?3:2)+'</text>';
  p+='<text x="'+X(x)+'" y="181" text-anchor="middle">'+fmt(x/1000,x1-x0<1000?3:1)+'</text>';
 }
 if(limit!==null&&limit>=y0)p+='<path d="M58 '+Y(limit)+'H509" stroke="#b64b2d" stroke-dasharray="4 4"/>';
 for(let s of lines)if(s){
  p+='<path fill="none" stroke="'+s.color+'" stroke-width="1.9" '+(s.color===cols[0]?'stroke-dasharray="5 2"':'')+' d="'+s.data.map(([x,y],i)=>(i?'L':'M')+fmt(X(x),1)+' '+fmt(Y(y),1)).join('')+'"/>';
  if(key!==7)for(let [x,y] of s.data)if(s.miss.has(x))p+='<circle cx="'+X(x)+'" cy="'+Y(y)+'" r="3.4" stroke="#fff" fill="#bf4432"/>';
 }
 p+='<line stroke="#324657" opacity=".54" y1="14" y2="160" x1="58" x2="58"/></svg>';
 el.innerHTML='<div class="row"><b>'+title+' · '+unit+'</b><small>开启时间 / s</small></div>'+p+'<div class="marker"></div>';
 let svg=el.querySelector('svg');
 function point(x){
  let line=svg.querySelector('line'), xx=X(x);
  line.style.visibility=x>=x0&&x<=x1?'visible':'hidden';
  line.setAttribute('x1',xx);line.setAttribute('x2',xx);
  el.querySelector('.marker').innerHTML=lines.map((s,j)=>{
    if(!s||x<s.data[0][0]||x>s.data[s.data.length-1][0])return '<span class="'+(j?'blue':'green')+'">—</span>';
    let [t,v]=s.data.reduce((a,b)=>Math.abs(a[0]-x)<=Math.abs(b[0]-x)?a:b);
    return '<span class="'+(j?'blue':'green')+'">'+fmt(t/1000,3)+' s　'+fmt(v,3)+' '+unit+'</span>';
  }).join('');
 }
 svg.onpointermove=e=>{
    let rect=svg.getBoundingClientRect(),x=(e.clientX-rect.left)/rect.width*530;
    let at=x0+Math.max(0,Math.min(1,(x-58)/451))*(x1-x0);
    graph.forEach(fn=>fn(at));
 };
 graph.push(point);point((x0+x1)/2);
}
function displayHand(){
 let j=cases.indexOf(active),selected=Number($('law').value);
 let a=handRows(active,0),b=handRows(active,selected),rows=[a,b];
 html('casebar',cases.map(n=>'<button class="'+(active===n?'on':'')+'" data-sample="'+n+'">拉 '+n+'</button>').join(''));
 txt('htitle',active+' 号 · '+focus[j]);txt('blue',laws[selected]);
 $('whole').className=zoom?'':'on';$('local').className=zoom?'on':'';
 html('hcompare',table(['控制','结果','终角 / °','开启 / s','缺载子步','夹偏峰值 / mm','全程峰力 / N'],
 rows.map((r,i)=>[i?laws[selected]:laws[0],verdict(r),fmt(r?.deg,3),fmt(r?.sec,3),r?.loss??'—',fmt(r?.gap,4),fmt(r?.peak,3)])));
 let msg='等待这两个方案都产生回执。';
 if(a&&b){
   let outcome=a.ok?(b.ok?'两者均完成整程。':'原版通过，新方案未完成。'):(b.ok?'新方案救回原版的失败。':'两者均未完成整程。');
   let misses=rows.map(r=>H.traces[r.trace]?.miss?.slice(0,6).map(n=>fmt(n/1000,3)).join('、')||'无');
   msg=outcome+(a.fail||b.fail?'原版与新方案分别为 '+(a.fail?reason(a.fail):'通过')+'、'+(b.fail?reason(b.fail):'通过')+'。':'')+
       (a.loss||b.loss?'开启后缺载时刻（秒），原版 '+misses[0]+'，新方案 '+misses[1]+'。':'')+
       (b.mid?'中段新增参考峰值为侧向 '+fmt(b.mid[0],3)+' mm、轴向 '+fmt(b.mid[1],3)+' mm、切向 '+fmt(b.mid[2],3)+' mm，额外回正 '+b.pulse+' 次。':'')+'手端基础修正峰值为轴向 '+fmt(b.action[0],3)+' mm、侧向减载 '+fmt(b.action[1],3)+' mm、张口收减 '+fmt(b.action[2],3)+' mm、末段牵引 '+fmt(b.action[3],3)+' mm。';
 }
 txt('hmsg',msg);
 const fields=[['门角','°'],['三维夹偏','mm'],['净门力','N'],['指垫 1 法向力','N'],['指垫 2 法向力','N'],['夹爪轴向退出量','mm'],['原回正参考','mm'],['机身实测纵移','mm']];
 let order=j<2?(j===0?[1,5,0,7]:[0,2,1,7]):[3,4,2,7];
 graph=[];html('plots',order.map(()=>'<div class="plot"></div>').join(''));
 order.forEach((v,i)=>plot($('plots').children[i],v,...fields[v],rows));
 txt('plothint','在曲线上移动查看邻近实测点。门角、接触与偏差来自 500 Hz 记录，图中保留极值和缺载子步，其余抽样显示。机身纵移为 50 Hz 世界坐标沿开启初始朝向的投影，正值向前。虚线为原版，红虚线表示 5 mm 或 6 N 参考界限。失败后不延长曲线。');
 let view=hd.filter(r=>r.slot===active).sort((x,y)=>x.v-y.v);
 html('hdetail',table(['控制','轴向 / mm','侧向 / mm','张口 / mm','末段 / mm','回执 ID'],view.map(r=>[laws[r.v],...r.action.map(x=>fmt(x,3)),esc(r.id)])));
 let [gain,loss]=shift(refpairs,'ok'),[fix,drop]=shift(refpairs,'both');
 html('transfer','<h3 class="mt">迁移组 · 旧联动 → 组合修正</h3><p class="sub">可配对 '+refpairs.length+' / 39。整程救回 '+gain+'、退化 '+loss+'。连续判据救回 '+fix+'、退化 '+drop+'。'+state(hb[2])+'。</p>'+
 (transfer.length?table(['起点','原版','组合修正','缺载子步','开启 / s','终角 / °','夹偏 / mm','峰力 / N'],
 transfer.map(r=>['拉 '+r.slot,verdict(r.prev?{ok:r.prev[0],both:r.prev[1],fail:'旧版未通过'}:null),verdict(r),r.loss,fmt(r.sec,3),fmt(r.deg,3),fmt(r.gap,4),fmt(r.peak,3)])):''));
}
$('hand').onclick=e=>{let link=e.target.closest('[data-sample]');if(link){active=Number(link.dataset.sample);lawMenu();displayHand()}};
$('law').onchange=displayHand;$('local').onclick=()=>{zoom=true;displayHand()};$('whole').onclick=()=>{zoom=false;displayHand()};displayHand();

const completed=L.blocks.filter(r=>r.settled).length;
html('loadcount',tag(completed+' / 8 批已结算 · '+L.rows.length+' / 480 条回执',completed===8?'ok':'soft'));
html('progress',L.blocks.map((b,i)=>'<div><b>第 '+(i+1)+' 批　'+b.n+'/60</b><div class="bar"><i style="width:'+100*b.n/60+'%"></i></div><small>'+state(b)+'</small></div>').join(''));
html('task',opt(tasks,'全部任务'));html('profile',opt(profiles,'全部外载'));html('ref',opt(methods));$('ref').value='1';
let sets=[];
function sample(){
 let idx=Number($('loadcase').value),s=sets[idx];
 if(!s){html('lsample','<p class="note">此条件还没有回执。</p>');return}
 let head=s[0],b=L.blocks[head.b];
 html('lsample','<p class="sub">'+b.name+' · '+state(b)+' · '+tasks[head.t]+' · '+head.slot+' · '+profiles[head.p]+'</p>'+
 table(['控制','结果','终角 / °','开启 / s','缺载子步','夹偏 / mm','峰力 / N','机身纵移 / mm','分叉后 300 ms'],methods.map((name,m)=>{
 let r=s.find(r=>r.m===m);
 return [name,verdict(r),fmt(r?.deg,3),fmt(r?.sec,3),r?.loss??'—',fmt(r?.gap,4),fmt(r?.peak,3),fmt(r?.body),!r||head.p===0?'—':r.window?'完整窗口':r.reached?'不足 300 ms':'开启未达分叉'];
 }))+'<details><summary>逐项回执标识与原始失败字段</summary>'+s.map(r=>'<div class="detail">'+esc(r.id)+'　'+esc(r.fail||'pass')+'</div>').join('')+'</details>');
}
function loads(){
 let task=+$('task').value,profile=+$('profile').value,ref=+$('ref').value,k=$('metric').value;
 let subset=L.rows.filter(r=>(task===-1||task===r.t)&&(profile===-1||profile===r.p));
 sets=grouped(subset,r=>r.slot+'_'+r.p).sort((a,b)=>a[0].slot-b[0].slot||a[0].p-b[0].p);
 let done=sets.filter(s=>L.blocks[s[0].b].settled), rows=methods.map((m,i)=>{
 let pairs=done.map(s=>[s.find(r=>r.m===ref),s.find(r=>r.m===i)]).filter(p=>p.every(Boolean));
 let [g,l]=shift(pairs,k),z=pairs.map(x=>x[1]),count=pairs.length;
 let n=pair=>pair.filter(([a,b])=>a[k]&&b[k]).length;
 let changes=pairs.filter(([a,b])=>a[k]!==b[k]).map(([a,b])=>'<button class="pick" data-row="'+sets.findIndex(s=>s.includes(b))+'">'+(a[k]?'−':'+')+b.slot+' '+profiles[b.p]+'</button>');
 return [i===ref?'<b>'+m+'（参照）</b>':m,count?paint(z,k):'—',count?g:'—',count?l:'—',
 count?n(pairs):'—',count?count-g-l-n(pairs):'—',changes.length?'<details><summary>'+changes.length+' 项</summary>'+changes.join(' ')+'</details>':'—'];
 });
 html('ltable',table(['控制器','通过 / 已配对','救回','退化','两者通过','两者失败','变动条件'],rows));
 let exposed=done.flat().filter(r=>r.p!==0),nroot=new Set(done.map(s=>s[0].slot)).size;
 txt('ldelta','仅统计有整批校验和配对记录的条件。当前筛选覆盖 '+nroot+' 个物理起点、'+done.length+' 组配对，另有 '+(subset.length-done.flat().length)+' 条回执所在批次尚未结算。'+
 '非零外载中，'+exposed.filter(r=>r.window).length+' / '+exposed.length+' 条轨迹在开启段保留完整分叉后 300 ms 窗口。另有等价复演 '+L.equiv.n+' / 4，不计入载荷对照。');
 html('loadcase',sets.length?sets.map((s,i)=>'<option value="'+i+'">'+tasks[s[0].t]+' · '+s[0].slot+' · '+profiles[s[0].p]+' · '+state(L.blocks[s[0].b])+'</option>').join(''):'<option>待运行</option>');
 let diff=sets.findIndex(s=>s.some(r=>r.ok)&&s.some(r=>!r.ok));
 if(diff>=0)$('loadcase').value=String(diff);
 sample();
}
for(let id of ['task','profile','ref','metric'])$(id).onchange=loads;
$('ltable').onclick=e=>{let b=e.target.closest('[data-row]');if(b){$('loadcase').value=b.dataset.row;sample();$('lsample').scrollIntoView({block:'center'})}};
$('loadcase').onchange=sample;loads();
</script></body></html>'''

if __name__=='__main__':
    main()
