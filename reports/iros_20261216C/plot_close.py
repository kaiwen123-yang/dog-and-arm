"""Matched results by held state and waveform. Each cell reads a real branch."""
from plot_focus import *
from matplotlib.patches import FancyBboxPatch,Rectangle
from statistics import median
v=json.loads((home/'closure.json').read_bytes())
names=['rise','reverse','assist','late','double','sharp','sustained','ripple']
roots=[721,722,725,726,727,728]
rows={(q['profile'],q['held'],q['policy']):q for q in v}
methods=['fixed','soft','predict']
fig=plt.figure(figsize=(15,8.75))
def note(x,y,t,n=11,col=grey,b=False):
    fig.text(x,y,t,fontproperties=font(b),fontsize=n,color=col)
note(.049,.919,'主动关门   |   同一握持状态下的八种随机外载',23,navy,True)
note(.05,.869,'每格从左到右依次为固定速度、柔顺减速、加入预测。每个起点的三种控制使用同一外力矩波形。',12)
colors={'1':teal,'0':red,'2':'#B57517','3':'#63559B'}
for i,(s,k) in enumerate([('严格通过','1'),('受载超力','0'),('夹偏越限','2'),('其他未过','3')]):
    fig.add_artist(Rectangle((.05+i*.154,.816),.013,.018,color=colors[k],transform=fig.transFigure))
    note(.07+i*.154,.817,s,10.5)
h=fig.add_axes([.044,.165,.516,.590])
h.set_xlim(-1.23,6.95);h.set_ylim(8.46,-.78);h.axis('off')
for j,i in enumerate(roots):
    h.text(j+.5,-.44,str(i),ha='center',va='center',color=navy,fontsize=12,fontweight='bold')
for i,key in enumerate(names):
    h.text(-.12,i+.5,['渐增阻力','途中反向','助推','晚段阻力','双脉冲','陡增','长时阻挡','周期波动'][i],fontproperties=font(),color=navy,fontsize=11,ha='right',va='center')
    for j,k in enumerate(roots):
        for z,m in enumerate(methods):
            q=rows[key,k,m]
            shade='1' if q['strict']else '0'if q['reason']=='loaded_force'else '2'if q['reason']=='grip_gap'else '3'
            x=j+.075+z*.29
            h.add_patch(FancyBboxPatch((x,i+.115),.259,.74,boxstyle='round,pad=0.002,rounding_size=.035',facecolor=colors[shade],edgecolor='none'))
            if shade!='1':h.text(x+.129,i+.48,'×',color='white',ha='center',va='center',fontsize=13,fontweight='bold')
    counts=[sum(rows[key,k,m]['strict']for k in roots)for m in methods]
    h.text(6.5,i+.5,'/'.join(map(str,counts)),ha='center',va='center',color=grey,fontsize=11,fontweight='bold')
h.text(6.5,-.44,'通过数',ha='center',va='center',fontproperties=font(),color=grey,fontsize=11)
for j,(key,tr,xmax,caption) in enumerate([('reverse',727,.29,'727   预定反向前，两个反馈组先超力'),('sustained',727,1.3,'727   长时阻挡，反馈组降低了初期峰力')]):
    top=.539 if j==0 else .185
    ax=fig.add_axes([.635,top,.327,.209])
    ax.set_title(caption,fontsize=12.3,loc='left',fontproperties=font(True),color=navy,pad=8)
    ax.set_xlim(-.29 if not j else -.12,xmax);ax.set_ylim(0,7)
    ax.set_ylabel('门净力（N）',fontproperties=font(),color=grey)
    ax.set_xlabel('距预定反向时刻（s）' if not j else '距阻力开始（s）',fontproperties=font(),color=grey)
    ax.tick_params(colors=grey,length=0,labelsize=9.5)
    ax.grid(axis='y',color='#D8E2E7',lw=.7);ax.set_axisbelow(True)
    for sp in ax.spines.values():sp.set_visible(False)
    ax.axhline(6,color=red,ls='--',lw=1)
    ax.axvline(0,color='#9AAABB',lw=1)
    for m,c in zip(methods,[navy,blue,'#D78322']):
        q=rows[key,tr,m]
        a=np.array(q['samples'])
        ax.plot(a[:,0],a[:,3],c=c,lw=1.8)
        if not q['strict']:ax.scatter(a[-1,0],a[-1,3],s=35,c=c,ec='white',lw=.5,zorder=8)
    if j==0:ax.text(.03,.10,'−58 ms / −52 ms',transform=ax.transAxes,fontsize=11,color=navy)
for j,(k,c) in enumerate(zip(['固定','柔顺','预测'],[navy,blue,'#D78322'])):
    note(.646+j*.104,.819,'━  '+k,11,c,True)
note(.05,.095,'三法严格通过       38 / 48                  39 / 48                  38 / 48',13,navy,True)
note(.05,.042,'六个初始状态均来自已成功开启的轨迹，48 个有载条件共享这些起点。圆点表示超力终止，不延长失败后的曲线。上图不含后加的退让版本。',10.8)
fig.savefig(home/'closing.png',dpi=122,facecolor='white')
