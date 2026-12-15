"""Static, sampled M1 leg and wheel geometry. Includes no plant or rollout."""
from baseline_geometry import *
from functools import lru_cache

legs=('FAR','FBL','RAR','RBL')
home=vec(mech.find('.//key[@name="home"]'),'qpos')
names=('ABAD','HIP','KNEE','FOOT')
def ry_mat(a):
    co,si=np.cos(a),np.sin(a)
    return np.array([[co,0,si],[0,1,0],[-si,0,co]])
def leg(i):
    return [link('m1_'+legs[i]+'_'+j+'_LINK') for j in names]
@lru_cache(None)
def data(i):
    ls=leg(i)
    o=np.array([vec(v,'pos') for v in ls])
    q=home[7+i*4:10+i*4]
    assert q[0]==0.
    A=Rotation.from_quat(np.fromstring(ls[2].get('quat','1 0 0 0'),sep=' ')[[1,2,3,0]]).as_matrix()
    assert abs(A[1,1]-1)<1e-12 and all(np.array_equal(vec(v.find('joint'),'axis'),[0,1,0]) for v in ls[1:])
    H=o[0]+o[1];lo,hi=np.array([vec(v.find('joint'),'range') for v in ls[:3]]).T
    def position(r):
        return H+ry_mat(r[1])@(o[2]+A@ry_mat(r[2])@o[3])
    return position(q),q,position,lo,hi
def legs_at(heave,pitch):
    # Keep the wheel centers fixed in the yaw frame; solve all three components.
    res=[];smallest=np.inf
    for i in range(4):
        w,q,fk,lo,hi=data(i)
        target_center=ry_mat(-pitch)@(w-[0,0,heave])
        value=q.copy()
        for j in range(6):
            e=fk(value)-target_center
            if np.linalg.norm(e)<1e-10:break
            J=np.stack([(fk(value+d*1.e-6)-fk(value-d*1.e-6))/2e-6 for d in np.eye(3)[1:]],axis=1)
            value[1:]-=np.linalg.lstsq(J,e,rcond=None)[0]
        assert np.linalg.norm(fk(value)-target_center)<1e-8
        smallest=min(smallest,float(np.min(np.minimum(value-lo,hi-value))))
        res.append(value)
    return np.array(res),smallest
@lru_cache(None)
def wheel_bound(i):
    name='m1_'+legs[i]+'_FOOT_LINK'
    a=mech.find('.//mesh[@name="'+name+'"]')
    assert a.get('scale') is None
    content=(ROOT/'assets/converted'/Path(a.get('file')).name).read_bytes()
    # Use native binary STL vertices; a containing cylinder covers all wheel spins.
    digest=['1d9c5a3a1660d5aea7e9344d24e7a3d21d306a8d5163786bacc3fb27803ef9ee',
     '89ed1de4f7ea2a76b0ba336ad43fcca33e5a525deed56fae9ca8af53e2b80a30',
     '9a0036a490a20880990c40ea203ecf9622d9b08a182d0ea7fef3066bb22262c9',
     '775c0d08a1c1e822c8439cf570ed45c029f37d36ed0dc7d921ce4605969d8f40']
    assert hashlib.sha256(content).hexdigest()==digest[i]
    n=int.from_bytes(content[80:84],'little')
    assert len(content)==84+50*n
    V=np.frombuffer(content,dtype=[('normal','<3f4'),('v','<9f4'),('attr','<u2')],offset=84)['v'].reshape(-1,3).astype(float)
    return np.array([np.max(np.linalg.norm(V[:,[0,2]],axis=1)),np.max(np.abs(V[:,1]))])
def obstacles(a):
    X=door['door_plane_x'];t=door['leaf']['thickness'];f=door['frame'];g=door['clearance']
    Y=width/2+g['frame_side']+f['post_width']/2
    for s in (-1,1):
        yield 'post'+str(s),np.array([X+t/2+g['frame_rear']+f['depth']/2,s*Y]),np.eye(2),np.array([f['depth'],f['post_width']])/2
    u,v=g['hinge_edge'],width-g['single_free_edge'];M=rz(a)[:2,:2]
    yield 'panel',np.array([X,-width/2])+M[:,1]*(u+v)/2,M,np.array([t,v-u])/2

def separating_gap(P,A,h,Q,B,k):
    # Max of projections onto 4 unit normals. Positive values certify a lower bound.
    N=np.hstack((A,B)).T
    return float(np.max(np.abs(N@(P-Q))-np.abs(N@A)@h-np.abs(N@B)@k))

def screen(side,goal,param,n):
    c=settings(side)
    travel,turn,lift,pitch=param
    peak_lateral=peak_long=0.
    margin=np.inf;peak_leg=0.
    gaps={'panel':(np.inf,),'post':(np.inf,)}
    q0=legs_at(0,0)[0]
    for s in np.linspace(0,1,n):
        b=blend(s);a=np.deg2rad(s*goal)
        x,R=body(s,c,*param)
        rate=30*s*s*(1-s)**2*c['angle_rate_deg_s']/goal
        yaw=rz(c['base_yaw_rad']+np.deg2rad(turn)*b)
        pose,limit=legs_at(lift*4*b*(1-b),np.deg2rad(pitch)*4*b*(1-b))
        margin=min(margin,limit)
        peak_leg=max(peak_leg,float(abs(pose-q0).max()))
        for i in range(4):
            w=data(i)[0];p=x[:2]+yaw[:2,:2]@w[:2]
            peak_lateral=max(peak_lateral,abs(rate*np.deg2rad(turn)*w[0]))
            peak_long=max(peak_long,abs(rate*(travel-np.deg2rad(turn)*w[1])))
            for name,cen,O,dim in obstacles(a):
                dist=separating_gap(p,yaw[:2,:2],wheel_bound(i),cen,O,dim)
                which='panel' if name=='panel' else 'post'
                gaps[which]=min(gaps[which],(dist*1000,legs[i],name,goal*s))
    return dict(leg_margin_deg=float(np.rad2deg(margin)),max_leg_change_deg=float(np.rad2deg(peak_leg)),
        peak_yaw_lateral_proxy_mm_s=float(1000*peak_lateral),peak_longitudinal_proxy_mm_s=float(1000*peak_long),
        wheel_gap_bound_mm_wheel_object_angle=gaps)
