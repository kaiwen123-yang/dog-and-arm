"""Plot the recorded exposure at 24.28 s and the force, distance and body response."""
from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
p=Path(__file__).resolve().parent
pose=json.loads((p/'compare_pose.json').read_bytes())['posture'][0]
a=json.loads((p/'curve.json').read_bytes())['groups']['03']['series']
left,right=a['no_leg'],a['hybrid']
assert [left['label'],right['label']]==[pose['pair']['left'],pose['pair']['right']]
ink='#142f3c';sub='#455e6a';t='#00756d';o='#b74816';grid='#e0e8e8'
mpl.rcParams.update({'font.family':'Microsoft YaHei','font.size':10,'text.color':ink,'axes.labelcolor':sub,'xtick.color':sub,'ytick.color':sub,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'axes.unicode_minus':False})
fig=plt.figure(figsize=(12.7,7.1),facecolor='white')
g=fig.add_gridspec(3,2,width_ratios=[1.63,1.],hspace=.64,wspace=.17,left=.064,right=.964,top=.754,bottom=.152)
fig.text(.058,.920,'同样拉到 22.6° 左右，机身调整给手端多留了 0.86 mm',fontsize=19,weight='bold')
fig.text(.059,.866,'03 号起点    /    拉门 25°    /    3.2 N·m    /    同一估力与手臂控制，单独取消主动腿姿    /    MuJoCo 仿真',fontsize=11,color=sub)
def decorate(ax):
 ax.set_axisbelow(True)
 ax.tick_params(length=0,pad=5)
 ax.grid(axis='y',lw=.7,color=grid)
 ax.axvline(24.282,lw=1,color='#82929a',ls=':')
 ax.set_xlim(20.32,25.34)
 ax.set_xticks([20.5,21.5,22.5,23.5,24.5,25.3])
def draw(ax,j,ylabel,lim,ref=None):
 decorate(ax)
 for src,color,label,style in [(right,t,'主动调节机身','-'),(left,o,'去掉主动腿姿','--')]:
  pts=np.array(src['points'],float)
  ax.plot(pts[:,0],pts[:,j],color=color,linewidth=2.25 if style=='-'else 1.8,ls=style,label=label)
 ax.set_ylim(*lim)
 ax.set_title(ylabel,loc='left',pad=6,fontweight='bold',fontsize=11.5)
 if ref is not None:ax.axhline(ref,lw=.9,color='#ab6262',ls=(0,(4,4)))
ax=fig.add_subplot(g[:,0]);draw(ax,3,'手端与把手的距离  /  mm', (1.5,5.6),5)
ax.text(20.44,5.055,'5 mm 上限',va='bottom',color='#974747')
ax.set_xlabel('仿真时间  /  s',labelpad=6)
ax.legend(frameon=False,loc='lower left',ncol=2,borderaxespad=.15,handlelength=2)
cut=pose['snapshots'][-1]
for key,col,txt,x,y in [('passive',o,'失效  5.003 mm',22.89,5.38),('active',t,'仍可继续  4.145 mm',22.54,4.135)]:
 val=cut[key]['norm_mm'];ax.scatter([24.282],[val],s=38,color=col,edgecolors='white',zorder=5)
 ax.annotate(txt,(24.282,val),xytext=(x,y),color=col,fontsize=10.5,arrowprops={'arrowstyle':'-','color':col,'lw':1})
ax.annotate('24.52 s   开始卸力',(24.56,4.7),xytext=(24.35,2.12),ha='center',fontsize=10,color=t,arrowprops={'arrowstyle':'->','color':t,'lw':1,'connectionstyle':'arc3,rad=.24'})
for i,(j,cap,lim,ref) in enumerate([(1,'门角  /  °',(-1,27),23),(12,'机身高度相对变化  /  mm',(-2.1,.35),None),(2,'每 20 ms 内的合力峰值  /  N',(0,6.55),6)]):
 b=fig.add_subplot(g[i,1]);draw(b,j,cap,lim,ref)
 if i==2:b.set_xlabel('仿真时间  /  s')
fig.text(.059,.038,'竖线标出 24.282 s 的首次越界。距离取 20 ms 内的峰值，标注取同一 2 ms 子步。去腿姿仍保留四腿支撑。组合方案在 49.074 s 完成停车。',color=sub,fontsize=9.7)
fig.savefig(p/'姿态与手端余量.png',dpi=155)

