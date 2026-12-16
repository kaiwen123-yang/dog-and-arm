"""python smooth.py --refresh reads only verified 500 Hz records from D54. Otherwise plot offline."""
import sys,pathlib,subprocess,json
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np
base=pathlib.Path(__file__).parent
extract="""
import json,hashlib,numpy as np
from pathlib import Path as P
output=[]
for p in sorted(P('extra/substep/receipts').glob('*-reverse-*.json')):
    r=json.loads(p.read_bytes())
    k=r['off_tick']
    with np.load(p.parent.parent/'snapshots'/(p.stem+'.npz'),allow_pickle=False)as z:
        d=z['door']
        assert hashlib.sha256(z['x'].tobytes()+d.tobytes()).hexdigest()==r['trace_sha']
        assert np.array_equal(d[:r['open_steps'],0],np.arange(r['open_steps']))
        w=d[k-50:min(k+151,r['open_steps']),3]
        output.append(dict(slot=r['env'],ok=r['pass_strict'],trace=r['trace_sha'],force=[round(float(t),6)for t in w]))
assert len(output)==8
print(json.dumps(output,indent=1))
"""
if '--refresh'in sys.argv:
    records=json.loads(subprocess.check_output(['ssh','d54','cd /root/autodl-tmp/iros-dynamic-20261216 && OPENBLAS_NUM_THREADS=1 /root/autodl-tmp/.mm04-py312/bin/python -B -'],input=extract.encode()))
    (base/'filtered.json').write_bytes(json.dumps(records,indent=1).encode())
v=json.loads((base/'data.json').read_bytes())
f=json.loads((base/'filtered.json').read_bytes())
fig,ax=plt.subplots(1,3,figsize=(14,5.6))
fig.subplots_adjust(.056,.24,.974,.715,wspace=.185)
def font(b=False):
    p=pathlib.Path('C:/Windows/Fonts/'+('msyhbd.ttc'if b else 'msyh.ttc'))
    return FontProperties(fname=p) if p.exists() else FontProperties(family='Noto Sans CJK SC',weight='bold'if b else 'normal')
dark='#142942';gray='#46607B';red='#B24831';teal='#006854';ink='#315EC1'
def text(x,y,t,large=False,size=12,c=dark):
    fig.text(x,y,t,fontproperties=font(large),fontsize=size,c=c)
text(.05,.90,'从阶跃到分步执行，换向时的门力波动怎样变化',True,20)
text(.05,.821,'门净力（N）',True,12,gray)
text(.258,.821,'—  未增加让位',True,12,gray)
text(.465,.821,'—  让位，10 ms 更新',True,12,red)
text(.725,.821,'—  让位，五步插值',True,12,teal)
stat=[]
for entry,extra in zip(v,f):
    assert entry['slot']==extra['slot']
    z=[entry['old']['force_N'],entry['new']['force_N'],extra['force']]
    assert min(map(len,z))>=96
    stat.append([np.abs(np.diff(np.asarray(w[50:96]))).sum()for w in z])
    if entry['slot'] not in (1006,1007):continue
    k=entry['slot']-1006
    h=ax[k]
    for w,c,ok in zip(z,[gray,red,teal],[entry['old']['success'],entry['new']['success'],extra['ok']]):
        t=np.arange(len(w))*2-100
        h.plot(t,w,c=c,lw=1.6)
        if not ok:h.scatter(t[-1],w[-1],c=c,s=31,ec='white',lw=.5,zorder=10)
    h.set_xlim(-15,225)
    h.set_xticks([0,50,100,150,200]);h.set_ylim(1,6.35)
    h.axvspan(0,90,color='#E3EAF6',alpha=.7,zorder=0)
    h.axhline(6,c='#AA7812',ls='--',lw=1)
    h.set_title(['1006   三法均完成','1007   三法均超力'][k],fontproperties=font(True),fontsize=13,loc='left',color=dark,pad=9)
    h.set_xlabel('相对反向时刻（ms）',fontproperties=font(),fontsize=11,color=gray)
a=np.array(stat);h=ax[-1]
for row in a:h.plot(range(3),row,color='#94ACC2',lw=.9,alpha=.85,marker='o',ms=3)
h.plot(range(3),np.median(a,0),lw=2.8,color=ink,marker='o')
h.set_xticks(range(3),['无让位','让位','加插值'],fontproperties=font())
h.set_ylim(0,15);h.set_xlim(-.28,2.28)
h.set_title('八对   0–90 ms 门力总变差（N）',fontproperties=font(True),fontsize=12.5,loc='left',color=dark,pad=9)
for j,n in enumerate(np.median(a,0)):
    h.text(j,n+[1.5,1.75,1.7][j],f'{n:.2f}',ha='center',color=ink,weight='bold',fontsize=11,bbox=dict(fc='white',ec='none',alpha=.9,pad=.6))
for h in ax:
    h.grid(axis='y',color='#DDE6EA',lw=.7);h.set_axisbelow(True)
    h.tick_params(axis='both',length=0,pad=5,colors=gray)
    for q in h.spines.values():q.set_visible(False)
text(.05,.05,'阴影为共同观测窗口，虚线标出 6 N。圆点为超力终止。右图细线为各起点，蓝线为中位数。1007 在反向前已出现轨迹差异。',False,11,gray)
fig.savefig(base/'smooth.png',dpi=135)
print('medians',np.median(a,0))
