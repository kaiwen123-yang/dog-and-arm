"""Fresh public matched development checks. No access to the untouched confirmation split."""
from midrun import f,P,FILES,MidArc,case,source,sets,patch,fcntl,base_save
from collections import Counter
import sys,random,json,hashlib,math
from statistics import median
GROUPS={'refStill':(False,False),'refMoving':(False,True),'newStill':(True,False),'newMoving':(True,True)}
def fixed_choice():
    p=P('delivery/middle.scores.json')
    assert p.is_file()
    res=f.read(p)
    assert len(res)==len(sets)==12
    def rank(r):
        return (not r['passed'],r['loss']>0,round(-r['deg'],1) if not r['passed'] else 0,
                    r['peak'],round(r['open_s']*500),int(r['id'][3:5]))
    best=min((r for r in res if r['id'][:5]!='mid00'),key=rank)
    assert best['passed']
    return int(best['id'][3:5])
def samples(best):
    out={}
    for i in range(48):
        ident=701+i
        parent=(92,93)[i%2]
        c=source[parent]
        e=dict(c['env'])
        g=random.Random(916122000+ident)
        u=lambda a,b:round(g.uniform(a,b),7)
        if i<24:
            for k,spread in [('dx',.003),('dy',.003),('yaw_deg',.55),('mass_scale',.065),
                 ('damping_Nms',.035),('finger_mu',.04),('wheel_mu',.05),('friction_Nm',.03)]:
                e[k]=round(e[k]+u(-spread,spread),7)
            tag='local'+str(parent)
        else:
            tag='broader'
            e.update(dx=u(-.014,.014),dy=u(-.014,.014),yaw_deg=u(-2.25,2.25),mass_scale=u(.95,1.75),
              friction_Nm=u(.78,1.36),damping_Nms=u(.26,.64),finger_mu=u(.74,1.04),wheel_mu=u(.75,1.15))
        e.update(blind_sensor_seed=780000+ident,slot=ident,delay=g.randrange(4),bias_N=u(-.13,.13),
             split='transfer16_'+tag,sigma_N=u(.03,.125))
        block='transfer%02d'%(1+i//12)
        for group,(new,moving) in GROUPS.items():
            j=case(parent,best if new else 0)
            out.setdefault(block,[]).append(dict(j,group=group,env=e,wheels=moving,posture=moving,
                          intervention='combined' if new else 'base'))
    for n,j in enumerate(out.values()):random.Random(101616+n).shuffle(j)
    assert len(set(f.key(c)for a in out.values()for c in a))==192
    return out
def freeze():
    win=fixed_choice()
    spec=dict(source_winner=win,options=sets[win],samples=samples(win),source_build=f.pool.stamp(FILES+['src/transfer16.py'])[0],
              input_digest=f.sha(P('delivery/middle.scores.json').read_bytes()))
    dest=P('delivery/transfer-registry.json')
    if dest.exists():assert f.read(dest)==spec
    else:f.save(dest,spec)
    return spec
def check(r):
    assert r['applied_peak_Nm']==0 and r['task']=='pull60'
    if r['open_steps']:assert r['prefix']
def compare(cases):
    by={}
    for r in cases:
        by.setdefault(r['env'],{})[r['group']]=r
    assert all(set(a)==set(GROUPS) for a in by.values())
    for v in by.values():
        for r in v.values():
            f.same(r,v['refStill'],['initial','prefix','opening','profile','task'])
            assert r['case']['env']==v['refStill']['case']['env']
    out=dict(roots=len(by),steps=sum(r['steps']for r in cases),scores={},pairs={})
    for g in GROUPS:
        group=[x[g] for x in by.values()]
        out['scores'][g]=dict(full=sum(r['pass_strict'] for r in group),
                 strict=sum(r['pass_strict'] and not r['off_fingers'] for r in group),
                 failures={str(r['env']):r['failure'] or 'arm' for r in group if not r['pass_strict']})
    for a,b in [('refStill','newStill'),('refMoving','newMoving'),('refStill','refMoving'),('newStill','newMoving')]:
        comp={}
        for strict in [False,True]:
            def y(r):return r['pass_strict'] and (not strict or r['off_fingers']==0)
            gain=[i for i,v in by.items() if not y(v[a]) and y(v[b])]
            loss=[i for i,v in by.items() if y(v[a]) and not y(v[b])]
            n=len(gain)+len(loss)
            p=min(1.,2*sum(math.comb(n,k) for k in range(min(len(gain),len(loss))+1))/2**n)
            comp['strict' if strict else 'full']=dict(gain=gain,loss=loss,p_exact=p)
        pairs=[v for v in by.values() if v[a]['pass_strict'] and v[b]['pass_strict']]
        comp['n_shared']=len(pairs)
        if pairs:comp['seconds_delta']=median([(v[b]['open_steps']-v[a]['open_steps'])*.002 for v in pairs])
        out['pairs'][a+'_'+b]=comp
    return out
def alt_save(name,data):
    return base_save('transfer-status.json' if str(name)=='status.json' else name,data)
if __name__=='__main__':
    f.integrity()
    spec=freeze()
    print('frozen',spec['source_winner'],spec['options'],flush=True)
    if sys.argv[1:]==['--freeze']:sys.exit(0)
    assert f.read('delivery/mid.done.json')['winner']==spec['source_winner']
    assert P('delivery/hand.done.json').is_file()
    with P('transfer.lock').open('a') as lock,patch.object(f,'save',alt_save):
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        f.boot(MidArc)
        data=[]
        for stage,arr in spec['samples'].items():
            rows=f.wave(stage,arr,FILES+['src/transfer16.py'],check)
            f.save('delivery/'+stage+'.pairs.json',compare(list(rows.values())))
            data.extend(rows.values())
        bytag={k:compare([r for r in data if pred(r['env'])])for k,pred in
              [('local',lambda x:x<725),('broader',lambda x:x>=725),('all',lambda x:True)]}
        f.save('delivery/transfer.done.json',dict(at=f.now(),n=192,winner=spec['source_winner'],panels=bytag,training=0))
