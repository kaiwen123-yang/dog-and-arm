"""D54 stdout SVG, actual sampled trajectories. Run after the base dynamic panel."""
from pathlib import Path
import json,hashlib,sys,math
import numpy as np
D=Path('dynamic_close')
E=Path('evidence')
NAME='fresh60_728'
def read(p):return json.loads(p.read_bytes())
def trace(tag):
    r=read(D/(NAME+'_'+tag+'.json'))
    if tag=='replay':
        assert r['same_as_reference']
        u=read(E/r['reference'])
        p=E/u['array'];target=u['array_sha']
    else:p=D/r['array'];target=r['array_sha']
    assert hashlib.sha256(p.read_bytes()).hexdigest()==target
    with np.load(p,allow_pickle=False) as z:x=z['dense']
    return x
palette=['#687887','#13876f','#296dba','#c35336']
tags=['replay','light','moderate','heavy']
z=[trace(k)for k in tags]
parts=['<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="660" viewBox="0 0 1160 660">',
       '<rect width="1160" height="660" fill="#fafcfc"/>',
       '<g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif" fill="#17364a">']
def txt(x,y,v,sz=15,col='#17364a',pos='start',weight=400):
    parts.append(f'<text x="{x}" y="{y}" fill="{col}" font-size="{sz}" text-anchor="{pos}" font-weight="{weight}">{v}</text>')
def line(a,b,c,d,color,width=1,dash=''):
    dd=f' stroke-dasharray="{dash}"' if dash else ''
    parts.append(f'<line x1="{a}" y1="{b}" x2="{c}" y2="{d}" stroke="{color}" stroke-width="{width}"{dd}/>')
def X(t):return 125+(t-19.)*125
txt(26,39,'728 号前拉回弧　｜　关门受阻与突然撤力',26,weight=700)
txt(26,67,'同一握持前缀与控制器。正力矩使门趋向打开，关向速度取门角速度的相反数。',15,'#517284')
for i,t in enumerate(['无附加载荷','+0.6 N·m','+1.2 N·m','+2.4 N·m']):
    u=132+i*223
    line(u,96,u+35,96,palette[i],4)
    txt(u+44,101,t,16,palette[i],weight=700)
txt(X(21),133,'开始阻挡',14,'#8c530e',pos='middle')
txt(X(25),133,'瞬时撤力',14,'#8c530e',pos='middle')
for col,label,unit,top in [(2,'关向速度','°/s',145),(4,'净门力','N',373)]:
    curves=[]
    for a in z:
        rows=np.arange(9500,min(len(a),13501))
        v=a[rows,col]*(-1. if col==2 else 1.)
        curves.append((rows,v))
    low=min(0.,math.floor(min(min(v)for _,v in curves)))
    high=max(2.,math.ceil(max(max(v)for _,v in curves)*1.03))
    def Y(v):return top+185-185*(v-low)/(high-low)
    parts.append(f'<rect x="{X(21)}" y="{top}" width="{X(25)-X(21)}" height="185" fill="#f9f2e4"/>')
    for n in range(int(low),int(high)+1):
        line(X(19),Y(n),X(27),Y(n),'#d6dfe4')
        txt(X(19)-10,Y(n)+5,n,13,'#47677a',pos='end')
    txt(17,top+19,label,15,weight=700);txt(18,top+42,unit,15,'#517284')
    for n in [21,25]:line(X(n),top,X(n),top+185,'#af742c',1.4,'4 4')
    for j,(idx,v) in enumerate(curves):
        # Preserve min and max of every twenty-millisecond group as well as the last point.
        selected=[]
        for a in range(0,len(v),10):
            w=v[a:a+10]
            selected.extend([a+int(w.argmin()),a+int(w.argmax())])
        u=sorted(set(selected+[0,len(v)-1]))
        pts=' '.join(f'{X(idx[i]*.002):.1f},{Y(v[i]):.1f}'for i in u)
        parts.append(f'<polyline fill="none" stroke="{palette[j]}" stroke-width="1.5" stroke-linejoin="round" points="{pts}"/>')
        if idx[-1]<13500:
            parts.append(f'<circle cx="{X(idx[-1]*.002)}" cy="{Y(v[-1])}" r="4" fill="{palette[j]}"/>')
    for n in range(19,28):txt(X(n),top+205,str(n),14,'#47677a',pos='middle')
txt(625,614,'关门开始后的时间 / s',16,pos='middle',weight=600)
txt(26,645,'实测 500 Hz，每 20 ms 保留极值。若提前触发失败，曲线终止于该步。仅展示一个新起点，全部数据见配对表。',14,'#517284')
parts+=['</g>','</svg>']
sys.stdout.buffer.write(('\n'.join(parts)+'\n').encode())
