from pathlib import Path
import json,numpy as np,matplotlib.pyplot as plt
D=Path(__file__).resolve().parent
r=json.loads((D/'arc_sign.json').read_bytes())
plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':10,'text.color':'#102a40','axes.labelcolor':'#375669','xtick.color':'#365466','ytick.color':'#365466','axes.spines.top':False,'axes.spines.bottom':False,'axes.spines.left':False,'axes.spines.right':False,'axes.unicode_minus':False})
fig,axs=plt.subplots(1,2,figsize=(12,5.3))
fig.subplots_adjust(left=.065,right=.965,top=.695,bottom=.215,wspace=.19)
for ax,title,col,lim in zip(axs,['A   手端相对把手的切向偏差（mm）','B   三维位置误差（mm）'],[2,5],[(-5.6,5.7),(0,5.7)]):
 ax.set_title(title,loc='left',fontsize=12,pad=12,weight='bold')
 ax.set(xlim=(-.08,6.28),ylim=lim,xticks=range(7),xlabel='进入带载阶段后的时间（秒）')
 ax.grid(axis='y',color='#dce6ed',lw=.8);ax.tick_params(length=0,pad=6)
 ax.axhline(5 if col==5 else 0,color='#6f8090',lw=1,ls='--')
 for key,name,color,offset in [('low','低阻','#23709b',(-40,8)),('mid','中阻','#08725f',(-20,-16)),('high','高阻','#bb481d',(7,5))]:
  z=np.asarray(r[key]['samples']);t=z[:,0];a=z[:,col]
  ax.plot(t,a,c=color,lw=2.1)
  ax.scatter(t[-1],a[-1],s=42,c=color,zorder=7,marker='o' if key=='mid' else 'x')
  ax.annotate(name,(t[-1],a[-1]),xytext=offset,textcoords='offset points',color=color,weight='bold')
fig.text(.046,.91,'同一起点拉门 15°    低阻与高阻向相反方向越界',fontsize=18,weight='bold')
fig.text(.047,.82,'训练根 pull15-00  /  固定门轴阻尼 0.296846 N·m·s/rad  /  三种摩擦损失 0.161、1.675、2.702 N·m',fontsize=10.5,color='#456378')
fig.text(.046,.06,'叉号为原生首败，圆点为完成保持。红、蓝两组均先超过 5 mm，力峰未越 6 N。中阻组在保持后继续释放、退离并完成 E12。',color='#456378')
fig.savefig(D/'拉门偏差方向.png',dpi=142)
