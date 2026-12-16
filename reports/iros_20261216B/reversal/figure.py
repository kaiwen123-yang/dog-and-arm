"""Plot measured 500 Hz force only. No interpolation across terminated runs."""
from pathlib import Path
import json
from statistics import median
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
base=Path(__file__).parent
v=json.loads((base/'data.json').read_bytes())
assert len(v)==8 and all(q['new']['peak_N']<q['old']['peak_N']for q in v)
def font(b=False):
    path=Path('C:/Windows/Fonts/'+('msyhbd.ttc'if b else 'msyh.ttc'))
    return FontProperties(fname=path) if path.exists() else FontProperties(family='Noto Sans CJK SC',weight='bold'if b else 'normal')
a,b=font(),font(True)
dark='#132D45'; muted='#465E72'; red='#AA402D'; green='#007466'; gold='#B4750E'; grid='#DBE3E9'
fig, axes=plt.subplots(2,4,figsize=(16,8.4))
fig.subplots_adjust(.055,.162,.978,.748,wspace=.155,hspace=.58)
def txt(x,y,t,size=12,color=dark,bold=False,**kw):
    fig.text(x,y,t,color=color,fontproperties=b if bold else a,fontsize=size,**kw)
txt(.047,.925,'后推 25°   |   外载反向后的 300 毫秒',23,dark,True)
txt(.047,.87,'8 个新起点，同一机身与手端基础控制。四次新增成功，1007 仍超力。每格右上为整段记录的峰力（N）。',13,muted)
txt(.047,.806,'门净力（N）',12,dark,True)
for j,(t,c) in enumerate([('关闭额外让位',red),('径向估力 + 切向跟随',green),('超力判据 6 N',gold)]):
    x=[.25,.465,.728][j]
    fig.add_artist(Line2D([x,x+.032],[.814]*2,color=c,lw=2.4,ls='--' if j==2 else '-',transform=fig.transFigure))
    txt(x+.041,.806,t,12,c,True)
for j,(ax,q) in enumerate(zip(axes.flat,v)):
    ax.set_xlim(-100,300);ax.set_ylim(0,6.55)
    ax.set_yticks([0,2,4,6]);ax.set_xticks([-100,0,100,200,300])
    ax.tick_params(colors=muted,labelsize=10,length=0,pad=6)
    if j%4:ax.tick_params(labelleft=False)
    ax.grid(axis='y',color=grid,linewidth=.8)
    ax.set_facecolor('#F7F9FB')
    ax.axvline(0,color='#96A6B4',lw=.9,zorder=0)
    ax.axhline(6,color=gold,lw=1.15,ls='--')
    for k,c in [('old',red),('new',green)]:
        r=q[k];f=r['force_N'];x=[2*m-100 for m in range(len(f))]
        ax.plot(x,f,c=c,lw=1.8,alpha=.96)
        if not r['success']:ax.scatter([x[-1]],[f[-1]],s=36,c=c,ec='white',lw=.7,zorder=5)
    for spine in ('top','right','left'):ax.spines[spine].set_visible(False)
    ax.spines['bottom'].set_color(grid)
    status='通过'if q['old']['success'] else '救回'if q['new']['success'] else '均失败'
    ax.text(0,1.08,str(q['slot'])+(' *'if not q['branch_equal']else '')+'  '+status,
       transform=ax.transAxes,color=muted if q['old']['success']else green if q['new']['success']else red,fontproperties=b,fontsize=12)
    ax.text(1,1.08,f"{q['old']['peak_N']:.3f} → {q['new']['peak_N']:.3f}",transform=ax.transAxes,
        color=dark,fontproperties=b,fontsize=11,ha='right')
txt(.517,.089,'相对反向时刻的时间（ms）',12,dark,True,ha='center')
txt(.047,.033,'每 2 ms 一个实测值。圆点为超力终止，曲线到此为止。* 1003 和 1007 在反向前已有响应差异。其余六对在分叉时积分状态与先前命令摘要一致。',11,muted)
fig.savefig(base/'reversal.png',dpi=130,facecolor='white')
print('median paired peak drop',median(q['old']['peak_N']-q['new']['peak_N'] for q in v))
