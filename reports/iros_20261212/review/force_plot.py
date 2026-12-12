from pathlib import Path
import matplotlib.pyplot as plt
import json, numpy as np
D=Path(__file__).resolve().parent
j=json.loads((D/'translation_audit.json').read_bytes())
plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':11,'text.color':'#0f2941','axes.labelcolor':'#456073','xtick.color':'#38596d','ytick.color':'#38596d','axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False})
fig,axs=plt.subplots(1,2,figsize=(12,5.1))
fig.subplots_adjust(left=.071,right=.978,top=.68,bottom=.22,wspace=.22)
labels=['原估计','轮速差分','真值纵向','真值三轴']
methods=['base','encoder_x','oracle_x','oracle_xyz']
colors=['#436893','#ba5228','#31877a','#17665c']
for ax,key,title in zip(axs,['moving','high_pull'],['A   无门接触，机身速度 > 50 mm/s','B   高阻拉门，底盘保持原站']):
 ax.tick_params(length=0,pad=7)
 ax.text(0,1.14,title,transform=ax.transAxes,size=14,weight='bold')
 ax.text(0,1.025,'16 根  /  2,794 个窗口' if key=='moving' else '4 根  /  469 个窗口',transform=ax.transAxes,c='#476578')
 ax.grid(axis='y',color='#deeaef',lw=.9);ax.set_axisbelow(True)
 vals=[j[key][m]['mean'] for m in methods]
 ax.bar(labels,vals,color=colors,width=.62)
 for i,val in enumerate(vals):ax.text(i,val+.011,f'{val:.3f}',ha='center',size=12,fontweight='bold',color=colors[i])
 ax.set_ylim(0,.45);ax.set_yticks([0,.1,.2,.3,.4])
 ax.set_ylabel('平均力向量误差（N）',fontsize=10)
fig.text(.036,.915,'机身运动对估力有多大影响？',size=20,weight='bold')
fig.text(.037,.84,'固定原动作，只重算估计器。纵向与三轴真值使用仿真速度，作为诊断上界，不可在线读取。',c='#416376')
fig.text(.038,.072,'误差为上一完整 20 ms 周期的三维力差范数，按窗口平均。同一起点内有重叠。所有柱均为解析估计，未训练神经网络。',size=10,c='#486574')
fig.savefig(D/'机身运动与估力.png',dpi=150)
