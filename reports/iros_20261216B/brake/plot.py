"""Local plot of the verified 620 reverse window. No simulation."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

base=Path(__file__).resolve().parent
d=json.loads((base/'verified.json').read_bytes())['rows']
font=FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
fig,axs=plt.subplots(3,1,figsize=(10.5,5.9),sharex=True)
fig.subplots_adjust(left=.095,right=.96,top=.82,bottom=.20,hspace=.2)
fig.text(.03,.931,'620 号反向加载后，实发命令先分开，制动门控随后才越阈',fontproperties=font,fontsize=17,color='#142b46')
fig.text(.03,.872,'同一抓稳起点，曲线由原始记录按 2 ms 重建。竖线依据分叉后时钟标记。',fontproperties=font,fontsize=11,color='#425574')
for ax,method,label,ink in zip(axs,('noforce','proposed','whole'),('固定路径，去增量','固定路径，含增量','全身分配，含增量'),('#4768b2','#008677','#9b4f2e')):
    r=d[method+'/620/reverse']
    b=r['post300']
    ax.set(xlim=(0,300),ylim=(-.04,1.),yticks=[0,.25,.75])
    ax.spines[:].set_visible(False)
    ax.axhline(.25,ls='--',c='#8a95a4',lw=.8)
    ax.axvline(r['vs_sustain']['arm_ms'],c='#4f5863',lw=1.3)
    ax.axvline(b['decisions'][0]['ms'],c='#b9871e',lw=1.2)
    ax.plot(range(0,300,2),r['brake_at_2ms'],c=ink,lw=2.3)
    ax.plot(b['first_ms'],r['brake_at_2ms'][b['first_ms']//2],marker='o',c=ink)
    ax.text(295,.73,label+'    '+str(b['first_ms'])+' ms 越阈',ha='right',color=ink,fontproperties=font,fontsize=11)
    ax.tick_params(colors='#425574',length=0,pad=5)
axs[-1].set_xlabel('相对分叉时刻  /  ms',fontproperties=font,fontsize=11)
axs[1].set_ylabel('制动系数',fontproperties=font,fontsize=11)
fig.text(.03,.044,'灰线  18 ms   臂与轮指令已不同于持续受阻组',fontproperties=font,fontsize=11,color='#4f5863')
fig.text(.52,.044,'金线  138 ms   采到越阈，机身新增请求为零',fontproperties=font,fontsize=11,color='#906715')
fig.savefig(base/'620.png',dpi=140)
