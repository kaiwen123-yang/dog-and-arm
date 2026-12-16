"""Five controlled interventions, scores and failure phases. No synthesized observations."""
from plot_focus import *
from matplotlib.patches import FancyBboxPatch,Rectangle
data=json.loads((home/'mix_table.json').read_bytes())
s=data['summary']['all']
fig=plt.figure(figsize=(14.8,7.9))
def h(x,y,t,n=11,c=grey,b=False):fig.text(x,y,t,fontproperties=font(b),fontsize=n,color=c)
h(.045,.913,'64 个新推门条件   |   先避免超力，再判断何时松手',22,navy,True)
h(.045,.855,'15° 和 25° 各八个母起点，每个起点配四种外载。所有版本使用相同机身策略、初态、噪声和扰动。',12)
h(.045,.777,'整程且开启双指连续',14,navy,True)
h(.553,.777,'5 个反向条件   |   只有完整组合通过',14,navy,True)
ax=fig.add_axes([.044,.302,.45,.415]);ax.set_xlim(-22,73);ax.set_ylim(4.65,-.65);ax.axis('off')
for j,(label,n)in enumerate(zip(['基础','让位','让位＋插值','反馈松手','完整组合'],s['ok'])):
    col=[grey,blue,blue,'#7860A6',teal][j]
    ax.text(-1.7,j,label,ha='right',va='center',fontproperties=font(j==4),color=navy,fontsize=11.3)
    ax.barh(j,64,height=.50,color='#E4EBEF')
    ax.barh(j,n,height=.50,color=col)
    ax.text(n-1.2,j,str(n),ha='right',va='center',color='white',fontsize=12,fontweight='bold')
    ax.text(65,j,'/ 64',ha='left',va='center',color=grey,fontsize=10)
ax=fig.add_axes([.55,.29,.43,.477]);ax.set_xlim(-.84,3);ax.set_ylim(5.0,-.9);ax.axis('off')
for j,label in enumerate(['基础','让位＋插值','完整组合']):
    ax.text(j+.5,-.4,label,fontproperties=font(True),color=navy,ha='center',fontsize=11)
special=[q for q in data['cases']if not any(x['ok']for x in q['arms'][:4]) and q['arms'][-1]['ok']]
assert len(special)==5
for i,row in enumerate(special):
    ax.text(-.05,i+.44,str(row['slot']),color=navy,fontweight='bold',fontsize=11,ha='right',va='center')
    for j,k in enumerate([0,2,4]):
        a=row['arms'][k]
        assert a['fail']==['door_force_limit','timeout:release',None][j] and row['profile']=='reverse'
        x=j+.037;y=i+.06
        ax.add_patch(FancyBboxPatch((x,y),.93,.79,boxstyle='round,pad=.005,rounding_size=.048',fc=[red,'#966C22',teal][j],ec='none'))
        ax.text(j+.50,i+.44,['超力','释放超时','通过'][j],ha='center',va='center',fontproperties=font(True),color='white',fontsize=10)
h(.048,.226,'反向组通过  3 / 16 → 14 / 16',13,navy,True)
h(.549,.226,'完整组合仍失败  1301、1305 反向',13,navy,True)
h(.048,.153,'16 对反向后 0–90 ms 门力总变差中位数',11,grey)
h(.048,.104,'基础 3.54 N       让位 5.56 N       让位加插值 2.44 N',11,navy,True)
h(.549,.153,'右表中，单独增加反馈松手仍在开启时超力。',11,grey)
h(.549,.104,'五步插值降低力波动，单独加入时没有新增整程成功。',11,navy,True)
h(.048,.044,'两任务等权的仿真开发对照。图中五组不含事后补充的无插值对照。仅凭该图无法证明插值是五个成功条件的必要部分。',10.3,grey)
fig.savefig(home/'mix.png',facecolor='white',dpi=120)
