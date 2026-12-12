from pathlib import Path
import json
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
D=Path(__file__).resolve().parent
a=json.loads((D/'phase.json').read_text(encoding='utf-8-sig'))['rows']
plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'text.color':'#102b40','axes.labelcolor':'#365062','xtick.color':'#365062','ytick.color':'#365062','axes.unicode_minus':False})
def data(x,j):return np.array([[float(t)*.02,d[j]] for t,d in x['samples'].items()])
def series(ax,x,j,c,alpha=1,m='o',lw=1.7,ls='-'):
 b=data(x,j)
 ax.plot(b[:,0],b[:,1],color=c,marker=m,lw=lw,ms=3.4,alpha=alpha,ls=ls)
def setup(ax,title,unit):
 ax.set_title(title,loc='left',fontsize=13,pad=28,fontweight='bold')
 ax.text(0,1.03,unit,transform=ax.transAxes,c='#476376',fontsize=9)
 ax.grid(axis='y',color='#dae5eb',lw=.8)
 ax.set_axisbelow(True)
 ax.tick_params(length=0,pad=5)
 ax.set_xlabel('相对开门模板启动的时间（秒）',labelpad=10)
fig,axs=plt.subplots(1,3,figsize=(15.2,5.6))
fig.subplots_adjust(left=.045,right=.982,bottom=.215,top=.685,wspace=.22)
fig.text(.036,.905,'拉门时，手端相对把手的偏差怎样累积？',size=21,fontweight='bold')
fig.text(.037,.84,'D002、D003 开发仿真  /  固定原站  /  实线连接日志采样点，断在实际观测结束前，未补齐失败后的数据',color='#476376',size=11)
p=[x for x in a if x['task'].startswith('pull')]
c={'lo':'#247864','mid':'#325ea3','hi':'#c34726'}
ax=axs[0];setup(ax,'A   开始加载时的反力估计','两次五拍均值，覆盖过去 180 ms（N）')
for x in p:
 if x['panel']!='recovery':series(ax,x,0,c[x['load']],.65)
ax.set(xlim=(.17,1.55),ylim=(-.15,5),xticks=[.2,.4,.6,.8,1.,1.2,1.4])
ax.axvline(.9,color='#819cab',ls='--',lw=.85)
for lab,y,k in [('高阻',4.45,'hi'),('中阻',2.52,'mid'),('低阻',.53,'lo')]:ax.text(1.25,y,lab,color=c[k],weight='bold')
ax=axs[1];setup(ax,'B   中阻下的切向偏差','离线真值，有符号距离（mm）')
for x in p:
 if x['load']=='mid':series(ax,x,2,'#bf4d23' if x['task']=='pull25' else '#247864',.48,lw=1.4)
ax.axhline(0,lw=.8,c='#7390a2')
ax.set(xlim=(0,6.8),ylim=(-4,5.7),xticks=range(0,7),yticks=[-4,-2,0,2,4,5])
ax.text(4.25,4.65,'拉 25°',color='#bf4d23',weight='bold')
ax.text(5.95,2.18,'拉 15°',color='#247864',weight='bold',ha='right')
ax=axs[2];setup(ax,'C   撤清复测后与原轨迹的差值','同根、同模板时刻，受扰减无扰（mm）')
for x in p:
 if x['panel']=='recovery' and x['task']=='pull25' and 'clean' not in x['case']:
  y=next(y for y in p if y['root']==x['root'] and 'clean' in y['case'])
  b=data(x,2);diff=b[:,1]-data(y,2)[:len(b),1]
  ax.plot(b[:,0],diff,marker='o',ms=3,ls='--' if 'alternate' in x['case'] else '-',color='#2b5d9d' if '001' in x['case'] else '#954572',lw=1.6)
ax.set(xlim=(0,6.8),ylim=(0,.7),xticks=range(0,7))
ax.text(.15,.631,'001',color='#2b5d9d',weight='bold');ax.text(.91,.631,'005',color='#954572',weight='bold')
ax.text(1.78,.631,'实线 +245 拍    虚线 +230 拍',color='#476376',size=9)
fig.text(.037,.039,'A 用 D002 的 4 个拉门根 × 三档阻力。B 每个角度 4 个根、8 条轨迹。C 两个拉 25° 根共 4 对。切向分量仅供诊断，原判使用三维误差。',size=10,color='#476376')
fig.savefig(D/'拉门分段复核.png',dpi=160,facecolor='white')
