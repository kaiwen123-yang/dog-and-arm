"""Rebuild the two MM07 review figures from the repository root (Noto CJK)."""
from pathlib import Path
import json, re
from datetime import datetime
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt, font_manager
import numpy as np

base=Path(__file__).resolve().parents[2]
src=base/'results/multimodal/mm07_20261203'
dst=base/'results/planning/mm08_20261210'
audit=json.loads((dst/'audit.json').read_text())
mpl.rcParams.update({'font.family':font_manager.FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc').get_name(),
    'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#ccd6dc','axes.unicode_minus':False,
    'axes.axisbelow':True,'xtick.color':'#43596d','ytick.color':'#43596d','font.size':11,'text.color':'#153147'})
def rows(name):
    with (src/name).open() as f:
        for l in f:yield json.loads(l)
def title(fig,t,sub):
    fig.text(.08,.94,t,fontsize=19,fontweight='bold')
    fig.text(.08,.89,sub,fontsize=11,color='#43596d')
r=[x for x in rows('cases.jsonl') if re.match(r'panels/[AC]/\d+/u(131072|262144|524288)/',x['id']) and (x['first_failure'] or {}).get('reason')=='timeout:reach_handle']
fig,axes=plt.subplots(2,1,figsize=(11,7.2));fig.subplots_adjust(left=.08,right=.97,bottom=.14,top=.80,hspace=.47)
title(fig,'MM07   |   大部分到把手超时发生在预抓距离附近','A、C 两族 ≥131,072 次更新的评测面板，含重复起点。柱高为每 2 mm 的案例数，深色部分为其中的终测。')
for ax,k,txt,m in zip(axes,['pull','push'],['拉门','推门'],[80,105]):
    w=[x for x in r if x['side']==k]
    d=np.array([x['first_failure']['tcp_handle_m']*1000 for x in w]);e=d[[x['split']=='final_test' for x in w]]
    count=int(sum(abs(d-m)<=15));assert count==audit['late_AC_panels'][k]['within_15mm']
    ax.grid(axis='y',color='#e6edf1');ax.axvspan(m-15,m+15,color='#fae9cd')
    for dd,col in [(d,'#77b8cc'),(e,'#10537a')]:ax.hist(np.minimum(dd,159.9),bins=np.arange(0,162,2),color=col,rwidth=.92)
    ax.axvline(m,ls='--',color='#b45313');ax.axvline(5,ls=':',color='#7d426e')
    ax.set_xlim(0,160);ax.set_xticks(np.arange(0,161,20))
    ax.set_title(f'{txt}   |   名义 {m} mm，±15 mm 内 {count:,} / {len(d):,}    ·    中位数 {np.median(d):.2f} mm    ·    ≥160 mm 共 {sum(d>=160)} 案',loc='left',fontsize=12)
axes[1].set_xlabel('超时末点 TCP 与把手的直线距离（mm）')
fig.text(.08,.027,'橙色带只用于诊断。紫色点线为 5 mm 到达距离条件。≥160 mm 并入末格。末点距离无法确定停留时长与朝向。',fontsize=10)
fig.savefig(dst/'standoff.png',dpi=150);plt.close(fig)
s=[x for x in rows('resources/timeseries.jsonl') if 'cpu_stat' in x]
t=np.array([datetime.fromisoformat(x['at']).timestamp() for x in s])
origin=datetime.fromisoformat(s[0]['at']).replace(hour=0,minute=0,second=0).timestamp()
dt=np.diff(t);dt[dt<=0]=0
a=np.diff([int(re.search(r'usage_usec (\d+)',x['cpu_stat'])[1])/1e6 for x in s])/np.maximum(dt,1e-9)
bins=((t[:-1]-origin)//600).astype(int)
span=np.arange(bins.min(),bins.max()+1)
def means(vals):
    den=np.bincount(bins,dt)[span];return np.bincount(bins,dt*vals)[span]/np.where(den>0,den,np.nan)
fig,axes=plt.subplots(4,1,figsize=(11,8.8),sharex=True);fig.subplots_adjust(left=.085,right=.97,top=.82,bottom=.118,hspace=.52)
title(fig,'MM07   |   高 GPU 读数和实验实际推进并不同步','北京时间，10 分钟分组。浅橙色为无任务预留且整卡 GPU 低于 5% 的连续时段，仅标超过 1 小时的区间。')
for i,(ax,vals,label,col,ylim) in enumerate(zip(axes,[a,[x['native_reserved'] for x in s[:-1]],[x['gpu_pct'] for x in s[:-1]],[100*x['memory_current']/x['memory_limit'] for x in s[:-1]]],
    ['共享 cgroup 实际 CPU（核）','原生任务预留（槽）','整卡 GPU 利用率（%）','共享 cgroup 主存占比（%）  ·  虚线为 85% 准入红线，新增任务还需预留内存'],
    ['#09696b','#3277a4','#644389','#99551f'],[25,20,100,100])):
    for l,r,_ in audit['resources']['zero_reservation_low_gpu_ge1h']:
        ax.axvspan(*[(datetime.fromisoformat(z).timestamp()-origin)/86400 for z in (l,r)],color='#faead6')
    ax.plot((span+.5)/144,means(vals),color=col,lw=1.25)
    ax.set_title(label,loc='left',fontsize=11);ax.set_ylim(-.025*ylim,ylim*1.04);ax.set_xlim((t[0]-origin)/86400,(t[-1]-origin)/86400)
    ax.grid(color='#dee6eb',lw=.6)
    if i==3:ax.axhline(85,ls='--',color='#aa4c40')
axes[3].set_xticks(range(1,8),[f'12/{k}' for k in range(4,11)])
fig.text(.085,.036,'同期存在其他负载。预留数不能替代实际工作量，主存占比也无法单独区分进程内存与文件缓存。',fontsize=10)
fig.savefig(dst/'runtime.png',dpi=150)
