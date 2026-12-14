"""Reproduce the counts in the review from compact evidence. Python 3, stdlib only."""
from pathlib import Path
import collections
import json, statistics, math
import design

def read(name):
    return json.loads((Path(__file__).parent/name).read_bytes())

def main():
    assert __debug__
    rows=read('native.json')
    assert len(rows)==254 and len({a['hash'] for a in rows})==208
    assert len({a['root'] for a in rows})==22
    assert sum(a['steps'] for a in rows)==5398352
    pairs={}
    for a in rows:
        m=pairs.setdefault(a['job'],{})
        assert a['method'] not in m
        m[a['method']]=a
        assert a['clean']==(a['E']==12 and not a['early'])
    def score(prefix,key):
        r=[v[key] for j,v in pairs.items() if j.startswith(prefix) and key in v]
        return [sum(a['success'] for a in r),sum(a['clean'] for a in r),len(r)]
    assert [score('panel',k)[1] for k in ['K','refined','policy']]==[18,20,21]
    assert [score('dom',k)[1] for k in ['refined','policy']]==[12,14]
    assert [score('cut',k)[1] for k in ['analytic','arm','conv','tx9','time','no_leg','no_wheel','clock','fixed','zeroD','no_trim']]==[4,4,5,5,5,2,5,2,4,4,5]
    assert all(score("newshort",k)==[3,1,6] for k in ("refined","earlier","pull8"))
    assert all(score("relief",k)==[5,5,6] for k in ("prior","convD","fixed6","adaptive"))
    assert sum(r['release_over_ms'] for r in rows if r['method']=='pull8')==62
    out={}
    for prefix in ('panel','dom'):
        delta=collections.Counter()
        by_load=collections.defaultdict(lambda:[0,0,0])
        for j,p in pairs.items():
            if not j.startswith(prefix):continue
            x,y=p['refined'],p['policy']
            assert x['root']==y['root'] and x['start']==y['start']
            delta[int(y['clean'])-int(x['clean'])]+=1
            load=by_load[x['load']]
            load[0]+=x['clean'];load[1]+=y['clean'];load[2]+=1
        out[prefix]=dict(changes=delta,by_load=by_load)
    assert out["dom"]["by_load"]=={'lo':[8,2,8],'mid':[4,8,8],'hi':[0,4,8]}
    assert out['dom']['changes']=={1:8,-1:6,0:10}
    assert out['panel']['changes']=={1:1,0:23}
    matched=[(v['refined'],v['policy']) for v in pairs.values() if 'policy' in v and v['policy']['task']=='pull25']
    assert len(matched)==30 and len({x['root'] for x,y in matched})==4
    assert all(y['time_to_permit_ms']-x['time_to_permit_ms']==400 for x,y in matched)
    gaps=[y['start4'][2]-x['start4'][2] for x,y in matched]
    assert min(gaps)>0 and all(y['start4'][3]<x['start4'][3] for x,y in matched)
    out["entry_delta_mm"]=[min(gaps),statistics.median(gaps),max(gaps)]
    obs=read('observable.json')
    assert len(obs)==822
    for tag in ('policy','refined'):
        z=[x for x in obs if x['tag']==tag and x['tick']==0]
        assert len(z)==30 and {r['age_ms'] for r in z}=={9920}
        out[tag+'_world_error_mm']=statistics.mean(math.sqrt(sum(v*v for v in r['position_error_trz_mm'])) for r in z)
    pre=read('prefix.json')
    assert len(pre)==30 and all(x["rgbd_equal"] and x["sensors"]>=-13 for x in pre)
    test=read('probe.json')
    assert [v['dev']['correct'] for v in test['comparison']]==[21,28,36,36,36,36]
    for testrow in test['comparison']:
        t=str(testrow['tick'])
        err=[z['job'] for z in test['rows'] if not z['calibration'] and
             ((z['score'][t]*testrow['sign']<testrow['signed_threshold_N'])!=(z['label']=='lo'))]
        assert sorted(err)==sorted(testrow['dev']['errors'])
    out['proposal']=design.check(list(design.make()))
    return out

if __name__=="__main__":
    print(json.dumps(main(),indent=2))

