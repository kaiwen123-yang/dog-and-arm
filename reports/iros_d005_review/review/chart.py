import json
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib as mpl
P=Path(__file__).resolve().parent
r=json.loads((P/'trace_viz.json').read_bytes())['8']
t=r['trigger_s'];m=r['motion'];x=np.array(m['time_s'])-t
mpl.rcParams.update({'font.family':'Microsoft YaHei','font.size':10,'text.color':'#122e3c','axes.labelcolor':'#335568','xtick.color':'#456072','ytick.color':'#456072','axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'axes.unicode_minus':False})
fig=plt.figure(figsize=(13,7))
gs=fig.add_gridspec(3,2,width_ratios=[1.28,1],hspace=.67,wspace=.18,left=.067,right=.968,top=.75,bottom=.185)
ax=fig.add_subplot(gs[:,0])
def base(ax):
 ax.tick_params(length=0,pad=5)
 ax.grid(axis='y',lw=.8,color='#dde7ea')
 ax.axvline(0,color='#8198a2',lw=.85,ls=':')
 ax.set_axisbelow(True)
base(ax)
ax.set(xlim=(-1.25,5.85),ylim=(0,5.6),yticks=[0,1,2,3,4,5],xlabel='相对首次联合动作的时间（秒）')
ax.set_title('A   手端与把手的三维距离（mm）',loc='left',weight='bold',fontsize=13,pad=14)
for k,color,label in [('K','#8e9eaa','原 K'),('arm','#c75c2c','只动臂'),('joint','#007a65','联合控制')]:
 v=r[k];a=np.array(v['time_s'])-t;y=v['tcp_mm']
 ax.plot(a,y,color=color,lw=2.2,label=label)
 ax.scatter(a[-1],y[-1],marker='o' if k=='joint' else 'x',color=color,s=50,zorder=5)
ax.axhline(5,color='#aa4834',lw=.85,ls='--')
ax.text(-1.15,5.13,'5 mm  上限',color='#aa4834')
ax.legend(loc='lower left',frameon=False,ncol=3)
ax.annotate('完成保持，随后释放',xy=(r['joint']['time_s'][-1]-t,r['joint']['tcp_mm'][-1]),xytext=(2.56,2.34),color='#007a65',arrowprops=dict(arrowstyle='->',color='#007a65'))
ax.text(.1,5.13,'开始联合调节',color='#54717b')
for j,(name,txt,unit,color) in enumerate([('xy_mm','B   机身平面位置差','mm','#007a65'),('leg_deg','C   腿关节最大角差','°','#4967a0'),('arm_deg','D   臂关节最大角差','°','#935476')]):
 a=fig.add_subplot(gs[j,1]);base(a);y=np.asarray(m[name]);a.plot(x,y,color=color,lw=2)
 a.set_title(txt+'（'+unit+'）',loc='left',weight='bold',fontsize=11,pad=5)
 top=np.ceil(y.max()*1.2*10)/10
 a.set(xlim=(-.5,x[-1]+.14),ylim=(0,top),xticks=np.arange(6))
 a.text(.985,.81,'峰值 %.2f%s'%(y.max(),unit),transform=a.transAxes,ha='right',color=color)
 if j==2:a.set_xlabel('相对首次联合动作的时间（秒）')
fig.text(.043,.918,'同一扇门、同一起点，轮腿与手臂一起调节后完成拉门',fontsize=19,weight='bold')
fig.text(.044,.846,'08 号开发起点   /   拉 25°   /   门轴摩擦损失 1.6 N·m   /   21.22 秒开始联合动作。右图均与仅臂轨迹比较。',fontsize=11,color='#445f6b')
fig.text(.045,.046,'叉号为原生首败，圆点为完成保持。原版 08 号继承 236 ms 早许可，另行延后许可的复验也完成整程。这里比较的是原版。',color='#435f6a')
fig.savefig(P/'联合动作与误差.png',dpi=132)
