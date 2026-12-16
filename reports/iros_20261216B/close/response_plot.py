"""Force, angle and speed scheduling for 727 from the recorded physical samples."""
from pathlib import Path
import json,hashlib,sys,math
import numpy as np
D=Path('dynamic_close')
def load(key):
    j=json.loads((D/('fresh60_727_'+key+'.json')).read_bytes())
    f=D/j['array']
    assert hashlib.sha256(f.read_bytes()).hexdigest()==j['array_sha']
    with np.load(f,allow_pickle=False) as z:
        x=z['dense']
        scale=np.full(len(x),100.)
        if 'observer' in z:
            w=z['observer']
            for q in w:
                k=int(q[0])
                scale[k:k+10]=q[3]*100
    return np.c_[x[:,4],x[:,1],scale]
a,b,c=[load(q) for q in ('light','heavy','soften_heavy')]
assert b[-1,0]>6 and len(b)==10646
col=['#315da4','#c0472c','#00766b']
p=['<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="882" viewBox="0 0 1280 882">',
   '<rect width="1280" height="882" rx="12" fill="#f6f9fa"/>',
   '<g font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif">']
ink='#13374b'; muted='#476579'
def txt(x,y,t,n=14,color=ink,w=400,anchor='start'):
    p.append(f'<text x="{x}" y="{y}" font-size="{n}" text-anchor="{anchor}" font-weight="{w}" fill="{color}">{t}</text>')
def line(x1,y1,x2,y2,color,w=1,dash=''):
    opt=f' stroke-dasharray="{dash}"' if dash else ''
    p.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{w}"{opt}/>')
txt(32,40,'727 号　｜　重载冲击发生在撤力之前',27,ink,700)
txt(32,70,'同一握持状态，关门后 21.000 s 开始加载，25.000 s 撤力。红线终止于超力样本，后续没有轨迹。',16,muted)
for i,t in enumerate(['轻阻挡  +0.6 N·m','重阻挡  +2.4 N·m，原控制','重阻挡  +2.4 N·m，柔顺控制']):
    u=42+i*405
    line(u,98,u+36,98,col[i],4);txt(u+46,104,t,16,col[i],600)
for j,(start,end,x0) in enumerate([(20.95,21.5,131),(20.,26.5,734)]):
    width=482
    def X(t):return x0+width*(t-start)/(end-start)
    txt(x0,142,'加载初段 · 2 ms 实测' if j==0 else '阻挡至撤力后 · 每 20 ms 保留极值',16,ink,600)
    for v,(title,unit,ylim,lines) in enumerate([
            ('净门力','N',(0.,7.),[0.,2.,4.,6.]),
            ('实测门角','°',(22.6,24.) if j==0 else (13.,26.),[22.6,23.,23.4,23.8] if j==0 else [14,18,22,26]),
            ('速度系数','%',(0.,110.),[0,25,50,75,100])]):
        y0=180+v*204
        def Y(z):return y0+157-157*(z-ylim[0])/(ylim[1]-ylim[0])
        p.append(f'<rect x="{x0}" y="{y0}" width="{width}" height="157" fill="white"/>')
        if not j:
            txt(22,y0+26,title,15,ink,650);txt(22,y0+48,unit,14,muted)
        for value in lines:
            line(x0,Y(value),x0+width,Y(value),'#d8e3e7')
            txt(x0-8,Y(value)+5,str(value),13,muted,400,'end')
        if v==0:
            line(x0,Y(6),x0+width,Y(6),col[1],1.2,'5 5')
            txt(x0+width-5,Y(6)-6,'6 N',13,col[1],600,'end')
        marks=[(21,'加载'),(21.10,'首次干预'),(21.29,'原控制终止')] if j==0 else [(21,'加载'),(25,'撤力')]
        for t,label in marks:
            line(X(t),y0,X(t),y0+157,'#a6783a',1,'3 4')
            if v==0:txt(X(t),y0-7,label,12,'#865814',500,'middle')
        ticks=[21.,21.1,21.2,21.3,21.4,21.5] if j==0 else [20,21,22,23,24,25,26]
        for value in ticks:txt(X(value),y0+176,str(value),13,muted,400,'middle')
        for i,x in enumerate([a,b,c]):
            idx=np.arange(int(round(500*start)),min(len(x),int(round(500*end))+1))
            if j:
                points=[]
                for q in range(0,len(idx),10):
                    w=x[idx[q:q+10],v]
                    points.extend([q+int(w.argmin()),q+int(w.argmax())])
                idx=idx[np.unique(points+[len(idx)-1])]
            pts=' '.join(f'{X(k*.002):.2f},{Y(x[k,v]):.2f}'for k in idx)
            dash=' stroke-dasharray="7 3"' if i==1 else ''
            p.append(f'<polyline fill="none" stroke="{col[i]}" stroke-width="2" stroke-linejoin="round"{dash} points="{pts}"/>')
            if i==1:
                k=idx[-1];p.append(f'<circle cx="{X(k*.002)}" cy="{Y(x[k,v])}" r="4" fill="{col[i]}" stroke="white"/>')
txt(640,798,'进入关门阶段后的时间 / s',15,muted,500,'middle')
txt(32,836,'原控制在 21.290 s 触及 6.0044 N。柔顺控制用前一窗口的动力学估力调低参考速度，峰值降至 5.3666 N。',16,ink,600)
txt(32,863,'速度系数为额外调度比例，原控制恒为 100%。两种控制都有共同的门角前视约束与末段减速。曲线重叠时显示后绘制的颜色。',14,muted)
p+=['</g>','</svg>']
sys.stdout.buffer.write(('\n'.join(p)+'\n').encode())
