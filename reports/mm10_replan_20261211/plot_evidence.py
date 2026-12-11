"""Reproduce the four-panel figure from published MM09 500 Hz waveforms."""
from pathlib import Path
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SOURCES = {
 'estimated-0016': '0006695-0006752',
 'estimated-0058': '0006753-0006825',
 'pilot-V1-A-c1-r0-test-0006': '0001700-0001804',
 'pilot-V1-A-c1-r0-arm-0006': '0004946-0005050',
 'hybrid-0069': '0003065-0003131',
}

def main():
 p=argparse.ArgumentParser()
 p.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[2])
 p.add_argument('--wave-dir',type=Path)
 a=p.parse_args()
 def read(name):
  f=(a.wave_dir/f'film-{name}-loads.npz') if a.wave_dir else a.repo/'results/multimodal/mm09_20261210/batches'/SOURCES[name]/f'film-{name}-loads.npz'
  with np.load(f) as z:return z['wave'].astype(float)
 plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
 fig,axes=plt.subplots(2,2,figsize=(12,7.6),constrained_layout=True)
 w=read('estimated-0016');t=np.arange(1,len(w)+1)*.002
 ax=axes[0,0];ax.plot(t,w[:,6]*1000,color='#276587',label='Actual station error')
 ax.axhline(10,color='#c43b32',ls='--',label='Approach threshold: 10 mm')
 ax.set(title='A. estimated-0016: arm approaches before base qualifies',xlabel='Elapsed physical time (s)',ylabel='Station error (mm)',ylim=(0,110))
 ax.text(.97,.65,f'Minimum: {w[:,6].min()*1000:.3f} mm\nJudge events: 0/12',ha='right',transform=ax.transAxes)
 ax.legend(loc='upper right',fontsize=8)
 w=read('estimated-0058');t=np.arange(1,len(w)+1)*.002;j=int(w[:,1].argmin());s=(t>t[j]-1)&(t<t[j]+1)
 ax=axes[0,1];ax.plot(t[s],w[s,1]*1000,color='#276587');ax.axhline(5,color='#c43b32',ls='--',label='Reach threshold: 5 mm for 60 ms')
 ax.scatter([t[j]],[w[j,1]*1000],s=25,color='#276587')
 ax.set(title='B. estimated-0058: near contact is not a qualified reach',xlabel='Elapsed physical time (s)',ylabel='TCP-to-handle distance (mm)',ylim=(4,20))
 ax.text(.97,.8,f'Minimum: {w[j,1]*1000:.4f} mm\nNo sample inside 5 mm',ha='right',transform=ax.transAxes);ax.legend(fontsize=8)
 ax=axes[1,0]
 for suffix,color,label in [('test','#b45624','Student arm + student base'),('arm','#14836f','Teacher arm + student base')]:
  w=read(f'pilot-V1-A-c1-r0-{suffix}-0006');t=np.arange(1,len(w)+1)*.002
  ax.semilogy(t,np.maximum(.001,w[:,1]*1000),color=color,label=label)
 ax.axhline(5,color='#c43b32',ls='--');ax.set(title='C. Same settled snapshot: changing the arm enables grasp',xlabel='Time since settled snapshot (s)',ylabel='TCP-to-handle distance (mm)',ylim=(.001,500));ax.legend(fontsize=8)
 w=read('hybrid-0069');t=np.arange(1,len(w)+1)*.002;remaining=t-t[-1];mask=remaining>=-.25
 ax=axes[1,1];ax.plot(remaining[mask],w[mask,3],color='#9c315d',marker='.',markersize=2,label='Net door force (2 ms samples)');ax.axhline(6,color='#c43b32',ls='--',label='Original limit: 6 N')
 ax.set(title='D. hybrid-0069: force spikes at each control update',xlabel='Time relative to termination (s)',ylabel='Net door force (N)',ylim=(0,7))
 ax.text(.03,.96,f'Terminal force: {w[:,3].max():.4f} N\nNo post-termination force data',va='top',transform=ax.transAxes,bbox=dict(facecolor='white',alpha=.85,edgecolor='none'));ax.legend(fontsize=8,loc='lower left')
 for ax in axes.flat:ax.grid(alpha=.18)
 fig.suptitle('MM09 evidence: four different physical failure patterns',fontsize=15)
 out=Path(__file__).with_name('physical_evidence.png');fig.savefig(out,dpi=170);print(out)
if __name__=='__main__':main()
