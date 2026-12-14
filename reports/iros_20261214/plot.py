"""Rebuild the data plot locally. Set CJK_FONT to a Chinese font file if needed."""
import json,os
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties,fontManager

root=Path(__file__).resolve().parent
def read(f):return json.loads((root/f).read_bytes())
font=os.environ.get('CJK_FONT','C:/Windows/Fonts/msyh.ttc')
if Path(font).exists():
    fontManager.addfont(font)
    mpl.rcParams['font.family']=FontProperties(fname=font).get_name()
else:mpl.rcParams['font.family']=['Noto Sans CJK SC','WenQuanYi Zen Hei','sans-serif']
ink='#132D42';muted='#506374';good='#007A72';bad='#C24830';steel='#527899';light='#E1E9ED'
mpl.rcParams.update({'font.size':12,'axes.unicode_minus':False,'text.color':ink,'axes.labelcolor':muted,
  'xtick.color':muted,'ytick.color':muted,'axes.edgecolor':light,'axes.titleweight':'bold','axes.titlepad':14})
fig,axs=plt.subplots(2,2,figsize=(13.8,9.4),facecolor='white')
fig.subplots_adjust(hspace=.62,wspace=.29,top=.815,left=.085,right=.947,bottom=.12)
fig.text(.045,.927,'拉门 25°  |  需要把起动和保持分开解决',weight='bold',size=23)
fig.text(.047,.879,'M1 + Piper H    /    D54 仿真开发集    /    图中 E12 要求从出发到最终停车全程通过，且没有提前伸臂许可。',color=muted,size=12)
for ax in axs.flat:
    ax.spines[['top','right','left']].set_visible(False)
    ax.grid(axis='y',color=light,lw=.75);ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=6)
rows=read('native.json')
pairs={(r['job'],r['method']):r for r in rows}
a=axs[0,0]
a.set_title('A   域变化组的净增 2 条掩盖了低阻损失',loc='left')
for method,dx,col,name in [('refined',-.17,steel,'D005'),('policy',.17,good,'D006')]:
    n=[sum(r['clean']for r in rows if r['job'].startswith('dom')and r['method']==method and r['load']==l)for l in ['lo','mid','hi']]
    bar=a.bar(np.arange(3)+dx,n,.30,color=col,label=name)
    a.bar_label(bar,fmt='%d/8',padding=3,fontsize=11)
a.set(xticks=[0,1,2],xticklabels=['低阻','中阻','高阻'],yticks=[0,2,4,6,8],ylim=(0,10))
a.legend(loc='lower left',bbox_to_anchor=(.01,-.34),ncol=2,frameon=False)
a=axs[0,1]
a.set_title('B   49 号低阻刚带载就接近 5 mm',loc='left')
for i in range(4):
    j='dom49_lo_'+('00','01','10','11')[i]
    u,v=[pairs[j,m]['start4'][2]for m in ['refined','policy']]
    a.plot([i-.16,i+.16],[u,v],color=light,zorder=1,lw=3)
    for dx,val,col in [(-.16,u,steel),(.16,v,bad)]:
        a.scatter(i+dx,val,s=55,color=col,zorder=2)
        a.text(i+dx,val+(.08 if dx>0 else -.22),f'{val:.2f}',ha='center',size=10,color=col)
a.axhline(5,color=bad,ls='--',lw=1)
a.set(xticks=range(4),xticklabels=['参考','变携臂','变门','两者变'],ylim=(3,5.32),yticks=[3,3.5,4,4.5,5],ylabel='TCP 与把手距离 (mm)',xlim=(-.5,3.5))
a.text(0,-.25,'蓝点为 D005，红点为 D006。每对均取各自 E4 后首个开门子步。',transform=a.transAxes,size=10,color=muted)
a=axs[1,0]
a.set_title('C   轻载信号出现早于原有的动作调整',loc='left')
p=read('probe.json');ticks=[-15,-10,-5,0,5,10]
for col,label,key in [(steel,'低阻','lo'),(good,'中高阻','other')]:
    vs=np.array([[v['score'][str(t)] for t in ticks]for v in p['rows']if not v['calibration'] and ((v['label']=='lo')==(key=='lo'))])
    a.plot(ticks,vs.mean(0),color=col,marker='o',lw=2,label=label)
    a.fill_between(ticks,vs.min(0),vs.max(0),color=col,alpha=.16,lw=0)
a.axvline(12,color=bad,ls='--');a.text(11.5,2.20,'原判定时刻',ha='right',size=10,color=bad)
a.set(xticks=ticks+[12],xlim=(-16,13),ylim=(-.24,2.36),ylabel='三拍平均切向估力 (N)',xlabel='相对开门参考的控制拍，每拍 20 ms')
a.legend(frameon=False,ncol=2,loc='upper left',fontsize=10)
a=axs[1,1]
a.set_title('D   高阻在相同时机卸力，留下的余量不同',loc='left')
o=read('observable.json')
for n,col,style,dy in [(41,good,'-',.01),(45,bad,'-',.04),(57,good,'--',-.05),(61,bad,'--',-.04)]:
    t=[v for v in o if v['tick'] in [150,180,190,200,205,210] and v['job']==('panel'if n<50 else'relief')+str(n)+'_hi' and v['tag'] in ('policy','prior')]
    y=[5-v['actual_gap_mm']for v in t]
    a.plot([v['tick']for v in t],y,ls=style,marker='.',lw=1.9,color=col,ms=8)
    pos={41:.59,45:.085,57:.83,61:.315}[n]
    a.plot([210,213],[y[-1],pos],color=col,lw=.8)
    a.text(214,pos,f'{n}  {y[-1]:.2f}',fontsize=10,color=col,va='center')
a.set(xlim=(148,225),ylim=(-.05,2.7),xticks=[150,170,190,210],ylabel='剩余位置余量 (mm)',xlabel='相对开门参考的控制拍，第 210 拍开始卸力')
a.text(.05,.08,'绿色通过，红色保持失败',size=10,color=muted,transform=a.transAxes)
fig.text(.046,.026,'A 仅有两个物理起点。C 为六个起点的离线回看，色带为观测范围。D 实线为主组，虚线为独立时机附录。各组不合并计分。',size=11,color=muted)
fig.savefig(root/'pull25.png',dpi=145)


