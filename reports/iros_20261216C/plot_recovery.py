"""Display actual contact and progress in the two controlled comparisons. No simulated data generation."""
from plot_focus import *
if __name__=='__main__':
    rows={(q['slot'],q['variant']):q for q in json.loads((home/'successful.json').read_bytes())}
    fig,ax=plt.subplots(2,2,figsize=(14,8.2),sharex=True)
    fig.subplots_adjust(.063,.15,.966,.782,wspace=.17,hspace=.22)
    def title(x,y,t,n=11,b=False,col=grey):
        fig.text(x,y,t,fontproperties=font(b),fontsize=n,color=col)
    title(.049,.926,'持续受阻的两种恢复过程   |   906 与 908',22,True,navy)
    title(.050,.875,'同一套最终参数。906 没有触发新恢复，908 在回退、卸载之后切换腕姿与运动分配。',12)
    for x,c,t in [(.05,grey,'旧联合分配'),(.27,blue,'预置抓深和卸载恢复'),(.545,teal,'增加回退后的动作分配'),(.825,ochre,'外载存在时段')]:
        fig.add_artist(Line2D([x,x+.023],[.837,.837],transform=fig.transFigure,c=c,lw=3.2))
        title(x+.029,.831,t,10.7,True,c)
    for j,number in enumerate([906,908]):
        y=rows[number,'shear4']
        for i in range(2):
            h=ax[i,j]
            style(h,56,(-1,64)if i==0 else (0,5.39),[0,20,40,60] if i==0 else [0,1,2,3,4,5])
            h.axvspan(y['start_s'],y['clear_s'],color='#FAE8BF',alpha=.58,zorder=0)
            if i==0:h.set_xlabel('')
            else:h.axhline(5,color=red,ls='--',lw=1.1)
            h.set_ylabel('门角（°）'if i==0 else '夹偏（mm）',fontproperties=font(),fontsize=11,color=grey)
            if number==908:h.axvline(11.732,color=teal,ls=':',lw=1.22)
            for key,c in [('joint3',grey),('reopen0',blue),('shear4',teal)]:
                a=np.array(rows[number,key]['samples']); t=a[:,0];v=a[:,1 if i==0 else 3]
                h.plot(t,v,lw=2.2 if key=='shear4'else 1.9,c=c,ls='--'if key=='shear4' and number==906 else '-',alpha=.95)
                h.scatter(t[-1],v[-1],s=43,c=c,edgecolors='white',zorder=7,lw=.7)
        ax[0,j].text(.035,.872,f'{number}  '+('两种恢复轨迹重合' if j==0 else '11.732 s 后分化'),transform=ax[0,j].transAxes,
                       fontproperties=font(True),color=navy,fontsize=12)
        ax[0,j].text(y['open_s']-1.1,59.1,f"{y['open_s']:.3f} s",color=teal,ha='right',fontsize=11,
                       bbox=dict(fc='#f6f9fb',ec='none',alpha=.8,pad=1))
    ax[0,1].text(53,5.6,'11.51° 超时',fontproperties=font(),fontsize=11,ha='right',color=blue)
    title(.053,.043,'纵向虚线为 908 的附加恢复触发时刻，横向虚线为 5 mm 夹偏界限。曲线只覆盖真实开启记录。旧联合与新方法接近抓取动作不同。',10.5)
    fig.savefig(home/'progress.png',dpi=122,facecolor='white')
