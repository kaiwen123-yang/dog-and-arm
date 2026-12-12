"""D006 paired record. The actor cannot access the reconstructed state. No run is issued."""
import numpy as np, json
from scipy.spatial.transform import Rotation
from n6_check import load,pair,G,read,sha

def video(k,filename):
    d=G/'jobs'/k
    r=read(d/'result.json')
    assert sha(d/'result.json')==read(G/'receipts'/(k+'.json'))['result_sha']
    assert r['sha256']==sha(d/'movie.mp4')and r['bytes']==(d/'movie.mp4').stat().st_size
    x=r['metadata']
    assert r['render_only'] and r['training_updates']==r['physics_steps']==0
    assert x['speed']==1 and x['fps']==25 and x['frames']==r['frames']
    for side,k2 in zip(('left','right'),x['pair'].split('|')):
        m,v,a=load(k2)
        assert m['root']==x['root'] and v['from_zero'] and not v['truncated']
        assert x[side]['full']==v['full']
    return {k:r[k]for k in ('key','frames','sha256','bytes')}|dict(name=filename,source=x['pair'],stream=r['stream'])

if __name__=='__main__':
    jobs={'film06':'06-pregrasp','leg06':'06-legs','wheel06':'06-wheel','film41':'41-high','film45':'45-failure'}
    print(json.dumps([video(key,'D006-'+tail+'.mp4')for key,tail in jobs.items()]))
