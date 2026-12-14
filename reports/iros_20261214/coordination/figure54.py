"""Paper development plot. Only use D54 receipts with matching raw trace digests."""
from pool54 import *
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def read(stem):
    row=load(ROOT/'receipts'/(stem+'.json'))
    with np.load(ROOT/'snapshots'/(stem+'.npz'),allow_pickle=False) as z:
        d=z['door']
        assert sha(z['x'].tobytes()+d.tobytes())==row['trace_sha']
    return row,d

def main():
    check()
    gray,red,blue,teal='#647785','#b6502f','#2858a1','#007b6b'
    ink='#193142'
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
        'axes.edgecolor':'#bbcbd1','xtick.color':'#384e5b','ytick.color':'#384e5b',
        'axes.labelcolor':ink,'text.color':ink,'axes.titlecolor':ink,'font.family':'DejaVu Sans'})
    f,axs=plt.subplots(2,2,figsize=(12.5,8.4))
    f.subplots_adjust(left=.082,right=.968,bottom=.123,top=.836,hspace=.58,wspace=.22)
    f.text(.06,.937,'Force-guided door pushing',size=22,weight='bold')
    f.text(.06,.89,'M1 + Piper H     /     P6 simulation     /     Development cases and two new starts     /     14 Dec 2026',size=11,color=gray)
    for ax in axs.flat:
        ax.grid(axis='y',color='#e5ebef',zorder=0)
        ax.set_axisbelow(True)
    ax=axs[0,0]
    ax.set_title('A    High friction, no additional load  ·  04',loc='left',pad=11,weight='bold',size=12)
    for stem,label,c in [('legacy-push25-4-both-quiet-p6','Original P6',gray),('recheck-push25-4-both-quiet-GA','Arm GA',blue),('recheck-push25-4-both-quiet-GE','Joint GE',teal)]:
        r,d=read(stem)
        ax.plot(d[:,0]*.002,np.rad2deg(d[:,1]),color=c,lw=2,label=label)
        ax.scatter(d[-1,0]*.002,np.rad2deg(d[-1,1]),color=c,marker='o',s=17)
    ax.axhline(25,ls='--',color=gray,lw=.8)
    ax.text(30,25.6,'Target 25°',size=9,color=gray)
    ax.text(39,14.4,'Timeout 13.26°',color=gray,size=9)
    ax.legend(loc='lower right',fontsize=9,frameon=False)
    ax.set(xlim=(0,56),ylim=(0,28),xlabel='Time since opening began (s)',ylabel='Door angle (deg)')
    ax=axs[0,1]
    ax.set_title('B    Load rises before the release  ·  06',loc='left',pad=11,weight='bold',size=12)
    for stem,l,c in [('preflight-push25-6-both-release-E','First joint E',red),('recheck-push25-6-both-release-GE','Revised GE',teal)]:
        r,d=read(stem);x=(d[:,0]-r['case']['env']['onset'])*2
        ax.plot(x,d[:,3],color=c,lw=1.65,label=l+'   %.3f N'%r['peak_N'])
        if not r['pass_strict']:ax.scatter(x[-1],d[-1,3],marker='x',s=54,color=c,zorder=4)
    ax.axhline(6,color=red,ls='--',lw=1)
    ax.text(246,6.24,'Limit',color=red,size=9)
    ax.set(xlim=(-50,300),ylim=(0,6.65),xlabel='Time since resistance onset (ms)',ylabel='Net force (N)')
    ax.legend(loc='lower right',fontsize=9,frameon=False)
    ax=axs[1,0]
    ax.set_title('C    Full-task success  ·  40 and 44',loc='left',pad=11,weight='bold',size=12)
    records=load(ROOT/'delivery/probe_new.gate.json')['table']
    labels=['arm','A','D','E','GA','GE']
    values=[next(r['pass_count']for r in records if r['law']==l) for l in labels]
    ax.bar(labels,values,color=[gray,'#a9bdd2','#a9bdd2','#a9bdd2',blue,teal],width=.63)
    for i,y in enumerate(values):ax.text(i,y+.21,str(y)+'/8',ha='center',size=10)
    ax.set(ylim=(0,9.6),yticks=[0,2,4,6,8],ylabel='Completed trials',xlabel='Controller  ·  2 starts × 4 load profiles')
    ax=axs[1,1]
    ax.set_title('D    Peak speed after abrupt release  ·  300 ms',loc='left',pad=11,weight='bold',size=12)
    for i,l in enumerate(('GA','GE')):
        vals=[next(a[2]for a in next(r['matched_speed300_deg_s'] for r in records if r['law']==l) if a[0]==root) for root in (40,44)]
        for x,y in zip(np.arange(2)+(.17 if i else -.17),vals):
            ax.bar(x,y,.32,color=teal if i else blue)
            ax.text(x,y+.03,'%.3f'%y,ha='center',fontsize=10)
    ax.set(ylim=(0,1.92),xticks=[0,1],xticklabels=['40','44'],ylabel='Peak absolute speed (deg/s)',xlabel='Physical start')
    ax.legend(handles=[matplotlib.patches.Patch(color=c,label=l) for c,l in [(blue,'Arm GA'),(teal,'Joint GE')]],loc='upper right',frameon=False,fontsize=9)
    f.text(.06,.03,'A ends at the last sampled opening/hold step. B shows the original 6 N criterion. C and D share the same two starts, not eight independent doors.',fontsize=9,color=gray)
    for ext in ('png','svg'):
        f.savefig('delivery/responses.'+ext,dpi=155,bbox_inches='tight',pad_inches=.22)
    plt.close(f)

if __name__=='__main__':main()

