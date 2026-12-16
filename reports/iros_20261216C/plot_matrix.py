"""Compare old paired strict outcomes. Rows retain common load histories."""
from plot_focus import *
from matplotlib.patches import FancyBboxPatch,Rectangle
d=json.loads((home/'matrix.json').read_bytes())
fig=plt.figure(figsize=(13.4,6.8))
h=fig.add_axes([.02,.14,.96,.645]);h.set_xlim(-1.15,14.82);h.set_ylim(8.67,-1.22);h.axis('off')
def note(x,y,t,n=11,col=grey,b=False):
    fig.text(x,y,t,fontproperties=font(b),fontsize=n,color=col)
note(.05,.906,'同一组 32 个前拉条件   |   持续受阻改善，其他后继退化',20,navy,True)
note(.05,.844,'每个编号对应一个母起点。严格通过要求整程退出且开启阶段双指连续。',11.7)
for x,col,t in [(.635,teal,'通过'),(.745,red,'失败'),(.844,'#BB7714','整程过，缺指')]:
    fig.add_artist(Rectangle((x,.844),.013,.021,color=col,transform=fig.transFigure));note(x+.017,.844,t,10.4)
for g,label in enumerate(['上轮联合    18 / 32','回正门控    19 / 32','回退后再分配    17 / 32']):
    left=g*5.15
    h.text(left+2.0,-.91,label,color=navy,fontproperties=font(True),fontsize=13,ha='center')
    for j,k in enumerate(['无载','持续','突撤','反向']):
        h.text(left+.49+j,-.25,k,color=navy if j!=1 else blue,fontproperties=font(j==1),fontsize=11,ha='center')
        n=0
        for i in range(8):
            v=d['cases'][4*i+j]['values'][g]
            if v['strict']:n+=1
            x=left+j
            if g==j==0:h.text(-.17,i+.48,str(i+901),ha='right',va='center',color=navy,fontsize=11)
            col=teal if v['strict']else'#BB7714'if v['full']else red
            h.add_patch(FancyBboxPatch((x+.043,i+.065),.90,.81,boxstyle='round,pad=0.001,rounding_size=.065',facecolor=col,ec='none'))
            if not v['strict']:h.text(x+.49,i+.47,'×'if not v['full']else '!',color='white',ha='center',va='center',fontweight='bold',fontsize=14)
        h.text(left+j+.49,8.51,f'{n}/8',ha='center',color=navy if j!=1 else blue,fontsize=12,fontweight='bold')
note(.049,.052,'回退后再分配在 901、902、903、905、906、908 的持续组成功。907 的三个加载分支都在计划分叉前失败。未将三组最佳表现合并。',10.7)
fig.savefig(home/'matrix.png',dpi=123,facecolor='white')
