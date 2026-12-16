"""Redraw from measured trajectory samples only."""
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
import json
from pathlib import Path as P
import numpy as np
home=P(__file__).parent
def font(b=False):
    p=P('C:/Windows/Fonts/'+('msyhbd.ttc'if b else 'msyh.ttc'))
    return FontProperties(fname=p) if p.exists()else FontProperties(family='Noto Sans CJK SC',weight='bold'if b else 'normal')
navy='#112B42';grey='#475F74';teal='#007562';red='#B34C36';blue='#3C64B8';ochre='#AE7715'
def note(x,y,s,n=11,col=grey,b=False):
    fig.text(x,y,s,fontproperties=font(b),fontsize=n,color=col)
def style(a,end,lim,ticks):
    a.set_xlim(0,end);a.set_ylim(*lim)
    a.set_yticks(ticks);a.set_xticks(range(0,end+1,10))
    a.set_facecolor('#F6F9FB');a.set_axisbelow(True);a.grid(axis='y',lw=.75,c='#DBE4EA')
    for sp in a.spines.values():sp.set_visible(False)
    a.tick_params(length=0,pad=5,colors=grey,labelsize=10)
    a.set_xlabel('进入开启后的时间（s）',fontproperties=font(),fontsize=10,color=grey)
if __name__=='__main__':
    rows={(q['slot'],q['profile'],q['variant']):q for q in json.loads((home/'focus.json').read_bytes())}
    fig,axs=plt.subplots(2,2,figsize=(14,9.4));fig.subplots_adjust(.062,.135,.97,.78,hspace=.61,wspace=.165)
    note(.051,.93,'60° 前拉  |  把持续受阻与突然撤力分开看',22,navy,True)
    note(.052,.886,'浅色带表示额外阻力的作用时段。门角曲线止于实际开启末步，圆点标出该阶段结束。',12)
    for x,c,s in [(.055,grey,'原固定路径'),(.27,blue,'上轮联合分配'),(.51,teal,'同一套门控控制器'),(.785,red,'单独的卸载恢复版')]:
        fig.add_artist(Line2D([x,x+.026],[.851]*2,transform=fig.transFigure,c=c,lw=2.6))
        note(x+.033,.844,s,11,c,True)
    for j,(i,p,title,ymax)in enumerate([(906,'sustain','A   906 持续受阻     末段牵引救回',64),(908,'release','B   908 突撤     固定路径停在 17°',64),
          (908,'sustain','C   908 持续受阻     保护抓握仍会停滞',19),(908,'sustain','D   908 持续受阻     夹偏（mm）',5.45)]):
        a=axs.flat[j]
        style(a,56,(-.7,ymax)if j!=3 else (0,ymax),[0,20,40,60]if j<2 else ([0,5,10,15]if j==2 else [0,1,2,3,4,5]))
        a.set_title(title,fontproperties=font(True),loc='left',color=navy,pad=12,fontsize=13)
        a.set_ylabel('门角（°）'if j<3 else '夹偏（mm）',fontproperties=font(),fontsize=11,color=grey)
        q=rows[i,p,'admit'];a.axvspan(q['start_s'],q['clear_s'],color='#DFE9F5',alpha=.85,zorder=0)
        if j==3:a.axhline(5,c=ochre,lw=1.2,ls='--')
        for k,c in [('joint1',grey),('joint3',blue),('admit',teal),('reopen0',red)]:
            if (i,p,k) not in rows:continue
            r=rows[i,p,k];s=np.array(r['samples'])
            y=s[:,1 if j!=3 else 3]
            a.plot(s[:,0],y,lw=2.2 if k=='admit' else 1.65,c=c)
            a.scatter(s[-1,0],y[-1],s=42,c=c,zorder=6,edgecolors='white',lw=.67)
        if j==0:
            a.axvline(38.948,color=teal,ls=':',lw=1.1)
            a.text(36.8,54.8,'38.948 s 开始牵引',ha='right',color=teal,fontproperties=font(),fontsize=11)
            a.text(54.6,26.5,'32.43°',ha='right',color=blue,fontsize=11)
        if j==1:
            a.text(38,56.6,'39.446 s',ha='right',color=teal,fontsize=11)
            a.text(54.6,11.6,'17.07°',ha='right',color=grey,fontsize=11)
        if j==2:a.text(54.5,13.1,'55 s 超时，11.51°',ha='right',color=red,fontproperties=font(),fontsize=11)
        if j==3:a.text(54,4.62,'5 mm 判据',ha='right',color=ochre,fontproperties=font(),fontsize=10,bbox=dict(fc='white',ec='none',pad=1))
    note(.052,.053,'图中门角和夹偏来自同一 2 ms 物理记录，按 100 ms 抽样并保留极值。红线使用不同的接近抓取参考，不能作为只改变一个模块的因果对照。',10.8)
    fig.savefig(home/'focus.png',dpi=130,facecolor='white')
