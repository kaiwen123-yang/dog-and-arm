from pathlib import Path
import json
import matplotlib.pyplot as plt
import numpy as np
D=Path(__file__).resolve().parent
r=json.loads((D/'check_models.json').read_bytes())['scores']
def data(n,seg):
 return np.array([r[m][seg]['mean'] for m in ([n] if n in r else [n+'_'+str(i)for i in (4101,4102,4103)])])
methods=('analytic','blend35','body1','body5','body9','body17','arm9')
labels=['原解析','轮腿补偿','全身 1 帧','全身 5 帧','全身 9 帧','全身 17 帧','仅臂 9 帧']
colors=['#718196','#426a8a','#738598','#087968','#738598','#738598','#93623a']
plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':11,'text.color':'#102a40','axes.labelcolor':'#375669','xtick.color':'#365466','ytick.color':'#365466','axes.spines.top':False,'axes.spines.bottom':False,'axes.spines.left':False,'axes.spines.right':False})
fig,axs=plt.subplots(1,2,figsize=(12.8,5.7))
fig.subplots_adjust(left=.121,right=.97,bottom=.205,top=.704,wspace=.34)
for ax,tag,title in zip(axs,('moving','loaded'),('行驶且未接触门  ·  709 窗','开门与保持  ·  1,117 窗')):
 ax.set_title(title,loc='left',fontsize=13,pad=10,weight='bold')
 ax.set_xlim(0,.166);ax.set_xticks([0,.04,.08,.12,.16])
 ax.grid(axis='x',color='#d9e2e8',lw=.75);ax.set_axisbelow(True)
 ax.set_yticks(range(len(methods)),labels);ax.set_ylim(6.6,-.65)
 ax.tick_params(length=0,pad=7)
 for i,m in enumerate(methods):
  v=data(m,tag)
  ax.barh(i,v.mean(),height=.52,color=colors[i],alpha=.93)
  if len(v)>1:
   ax.plot([min(v),max(v)],[i,i],c='#143043',lw=1)
   ax.scatter(v,np.full(len(v),i),facecolor='w',edgecolor='#143043',s=14,zorder=3)
  ax.text(max(v)+.003,i,f'{np.mean(v):.3f}',va='center',color=colors[i],weight='bold')
fig.text(.044,.914,'D004   历史估力改善了带载误差，窗口越长并不总是越好',fontsize=19,weight='bold')
fig.text(.045,.824,'四个中阻开发起点  /  估计上一完整 20 ms 区间的平均力  /  柱长为三维向量误差的均值（N），小点为三个训练种子',color='#456378')
fig.text(.045,.084,'输入含机身与机械臂历史的五帧残差模型在带载组最低。仅臂模型同时改变了解析补偿。时钟与直接回归的结果见全表。',size=10,color='#395970')
fig.text(.045,.038,'所有估计均为离线旁路。每项任务目前只有一个开发起点，重叠窗口不构成独立试验。',size=10,color='#395970')
fig.savefig(D/'初批估力.png',dpi=140)
