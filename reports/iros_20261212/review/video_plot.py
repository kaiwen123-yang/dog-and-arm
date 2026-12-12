"""Build the event chart from the exported, unrounded trace data only."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np


d = Path(__file__).resolve().parent
rows = list(csv.DictReader((d / "video_trace_check.csv").open(encoding="utf-8-sig")))
rec = [x for x in rows if x['group']=='recovery' and x['case'].endswith('_recover')]
assert len(rec)==24 and len(set(x['root']for x in rec))==8
f = Path("C:/Windows/Fonts/msyh.ttc")
if f.is_file():
    font_manager.fontManager.addfont(str(f))
    plt.rcParams['font.family'] = font_manager.FontProperties(fname=f).get_name()
else:
    plt.rcParams['font.family'] = ['Noto Sans CJK SC','Source Han Sans SC','sans-serif']
plt.rcParams.update({'axes.unicode_minus':False,'font.size':11, 'text.color':'#172D42',
                     'axes.labelcolor':'#40576d','xtick.color':'#526A80','ytick.color':'#172D42'})
navy,red,teal,slate,grid = '#16324C','#BA4829','#006F71','#526A80','#DFE7EC'
fig = plt.figure(figsize=(13.6,8.8),facecolor='white')
fig.text(.055,.944,'中阻拉门 25°  |  进入保持之前，位置余量已不足 0.5 mm',weight='bold',fontsize=20,color=navy)
fig.text(.056,.897,'D003   •   固定原站   /   门轴摩擦损失 1.6 N·m   /   2 个起点 × 3 种条件   /   500 Hz 仿真记录',color=slate,fontsize=12)
fig.text(.055,.838,'A     从 TCP 偏差首次达到 4.5 mm 到越过 5 mm，六条轨迹均只剩约 0.6 秒',fontsize=14,weight='bold')
ax=fig.add_axes([.207,.51,.60,.25])
ax.spines[:].set_visible(False)
ax.tick_params(length=0,pad=8)
ax.set_axisbelow(True)
ax.xaxis.grid(True,color=grid,linewidth=1)
ax.set_xlim(-560,575)
ax.set_ylim(-.7,5.7)
ax.set_xticks(np.arange(-500,501,100))
ax.set_xlabel('相对 E5 的时间（ms）     0 表示达到开门判据，随后进入保持',labelpad=8)
ax.axvline(0,color=navy,lw=1.25)
ax.text(-498,6.15,'●   首次达到 4.5 mm',color=teal,va='center')
ax.text(100,6.15,'×   首次越过 5 mm',color=red,va='center')
ax.text(635,6.15,'E5 时余量',color=slate,va='center')
labels=[]
for j,(root,cond,tag) in enumerate((s,c,t) for s in ('001','005') for c,t in [('clean','无扰动'),('alternate','+230 拍'),('original','+245 拍')]):
    r,=[x for x in rec if x['case']==f'dev-{root}_{cond}_recover']
    length=int(r['first_4p5_to_load_end_ms'])
    assert length+2==int(r['last_run_4p5_ms'])
    end=int(r['hold_time_ms'])
    start=end-length
    y=5-j
    labels.append(f'{root}     {tag}')
    ax.plot([start,0],[y,y],color=teal,lw=4,solid_capstyle='butt')
    ax.plot([0,end],[y,y],color=red,lw=4,solid_capstyle='butt')
    ax.scatter([start],[y],s=35,color=teal)
    ax.scatter([end],[y],marker='x',s=60,color=red,linewidths=2.5)
    ax.text(start-18,y,str(start),va='center',ha='right',fontsize=10,color=teal)
    ax.text(end+18,y,'+'+str(end),va='center',ha='left',fontsize=10,color=red)
    ax.text(635,y,f"{5-float(r['E5_tcp_mm']):.3f} mm",va='center',fontsize=11)
ax.set_yticks(np.arange(5,-1,-1),labels)
fig.text(.055,.376,'B     比较成功的拉门 15°，只看 E5 门速会得出相反判断',weight='bold',fontsize=14)
for j,(col,mult,title,lim,ref) in enumerate([('E5_tcp_mm',1,'E5 时 TCP 偏差（mm）',(2.,5.2),5.),('E5_speed_rad_s',1000,'E5 时门轴角速度（mrad/s）',(5.,43.),10.)]):
    ax=fig.add_axes([.147+.475*j,.173,.32,.119])
    ax.spines[:].set_visible(False)
    ax.xaxis.grid(True,color=grid)
    ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=7,labelsize=10)
    ax.set_ylim(-.6,1.6);ax.set_xlim(*lim)
    ax.set_yticks([0,1],['拉 25°   0/6','拉 15°   6/6'])
    ax.set_title(title,fontsize=11,pad=8)
    ax.axvline(ref,color=slate,ls='--',lw=1)
    for task,base,clr in [('pull15',1,teal),('pull25',0,red)]:
        r=[float(x[col])*mult for x in rec if x['task']==task]
        assert len(r)==6
        ax.scatter(r,base+np.linspace(-.18,.18,len(r)),s=38,c=clr,edgecolors='white',linewidths=.8,zorder=3)
    if j:
        ax.text(10.6,.5,'保持需连续 500 ms 低于 10',fontsize=9,color=slate,va='center')
fig.text(.055,.072,'每点代表一条轨迹。15° 和 25° 各有两个不同起点，同起点重复三种条件。各自任务下的比率为 E12 整程完成数。',color=slate,fontsize=10.5)
fig.text(.055,.038,'+230、+245 为首次许可后的控制拍，单拍给估计位置加 22 mm 偏差。4.5 mm 是事后诊断参照，在线控制器不读取真实 TCP 偏差。',color=slate,fontsize=10.5)
fig.savefig(d/'视频-保持时序.png',dpi=155)
