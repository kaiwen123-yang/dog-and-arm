from pathlib import Path
import json,numpy as np,matplotlib.pyplot as plt
D=Path(__file__).resolve().parent
r=json.loads((D/'train_ablation.json').read_bytes())['summary']
plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':10,'text.color':'#102a40','axes.labelcolor':'#375669','xtick.color':'#365466','ytick.color':'#365466','axes.spines.top':False,'axes.spines.bottom':False,'axes.spines.left':False,'axes.spines.right':False,'axes.unicode_minus':False})
fig,axs=plt.subplots(1,2,figsize=(12.8,5.8))
fig.subplots_adjust(left=.064,right=.97,top=.68,bottom=.23,wspace=.2)
labels=['名义组','只变臂姿','只变门参数','两者都变'];panels=('reference','motion','environment','mixed')
for ax,key,title,top in zip(axs,['loaded','pull_high'],['A   全部带载段  /  4 个开发起点','B   高阻拉门  /  2 个开发起点'],[.22,.51]):
 ax.set_title(title,loc='left',fontsize=12,pad=12,weight='bold')
 ax.set(ylim=(0,top),xticks=range(4),xticklabels=labels,ylabel='平均力向量误差（N）')
 ax.set_axisbelow(True);ax.grid(axis='y',color='#e1e6ed',lw=.8);ax.tick_params(length=0,pad=6)
 for m,c,x in [('body5','#087968',-.173),('body9','#5274a3',.173)]:
  for i,p in enumerate(panels):
   v=r[m][key]['matched_seed'][p]
   ax.bar(i+x,np.mean(v),width=.327,color=c)
   ax.scatter(i+x+np.array([-.062,0,.062]),v,s=13,facecolor='white',edgecolor='#19354e',linewidth=.8,zorder=3)
   ax.text(i+x,max(v)+.018*top,f'{np.mean(v):.3f}',ha='center',color=c,fontsize=9,weight='bold')
fig.text(.038,.913,'门参数与携臂动作的训练对照',weight='bold',size=19)
fig.text(.04,.821,'■  五帧残差',color='#087968',size=11,weight='bold')
fig.text(.16,.821,'■  九帧残差',color='#5274a3',size=11,weight='bold')
fig.text(.285,.821,'白点为 3 个训练种子，柱高为均值。先对每条轨迹求均值，再按场景根等权汇总。',size=10.5,color='#486278')
fig.text(.038,.088,'所有方案共用 36 条开发轨迹。每模型每种子 512 次更新，训练记录数依次为 4、12、12、36。',size=10,color='#486278')
fig.text(.038,.032,'误差对应上一完整 20 ms 的反力，越低越好。新估计器没有参与原生开门控制。',size=10,color='#486278')
fig.savefig(D/'域与携臂训练对照.png',dpi=143)
