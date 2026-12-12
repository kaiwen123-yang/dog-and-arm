"""D001 simulated wrist depth reference. Only for a closed, vertical, calibrated door.
Input is a single time-aligned observation in SI units. No world or state is loaded.
"""
import numpy as np


def _rotation(w,x,y,z):
    w,x,y,z = np.array([w,x,y,z])/np.linalg.norm([w,x,y,z])
    return np.array([[1-2*y*y-2*z*z,2*(x*y-z*w),2*(x*z+y*w)],
                     [2*(x*y+z*w),1-2*x*x-2*z*z,2*(y*z-x*w)],
                     [2*(x*z-y*w),2*(y*z+x*w),1-2*x*x-2*y*y]])


# sim/scenes/assembly_preview.xml, as composed in p6_scene.py. Body-frame FK.
_JOINTS = np.array([[.11,0,.2175],[0,0,0],[.28503,0,0],[-.02198,-.25575,0],
                    [0,0,0],[0,-.0963,0]])
_RX = _rotation(.707106790659974,.707106771713121,0,0)
_FIXED = (np.eye(3),_rotation(.0479709575834103,-.0479709210623824,-.705477694515071,-.70547771084752),
          _rotation(.6240159902922,0,0,-.781411571362778), _RX, _RX.T, _RX)
_CAM_TRANSLATION = np.array([-.092,0,.0465])
_CAM_AXES = np.array([[0.,1,0],[-1.,0,0],[0.,0,1]])  # columns: right, down, optical axis
_V, _U = np.mgrid[:128,:128]
_F = 64./np.tan(np.pi/6.)
# MM08 wrist depth calibration at render sample (-1/8,+3/8) px from pixel center.
_RAYS = np.stack(((_U-63.625)/_F,(_V-63.125)/_F,np.ones_like(_V)),axis=-1)


def _camera(q):
    t,r = np.zeros(3),np.eye(3)
    for d,R,c,s in zip(_JOINTS,_FIXED,np.cos(q),np.sin(q)):
        t += r@d
        r = r@R@np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])
    return t+r@_CAM_TRANSLATION, r@_CAM_AXES


def _level(up):
    f = np.array([1.,0.,0.])-up[0]*up
    f /= np.linalg.norm(f)
    return np.stack((f,np.cross(up,f),up),axis=0)


def _wheel_height(q,up):
    """Wheel axle FK with a round 96 mm rolling radius and level support surface."""
    a,h,k=q.reshape(4,3).T
    lr=np.array([-1.,1,-1,1])
    fr=np.array([1.,1,-1,-1])
    x=fr*.3285-.26*np.sin(h)-.28*np.sin(h+k)
    y=lr*(.045+.0522+.0088+.04379)
    z=-.26*np.cos(h)-.28*np.cos(h+k)
    center=np.stack((x,lr*.065+np.cos(a)*y-np.sin(a)*z,np.sin(a)*y+np.cos(a)*z),axis=1)
    return .096-center@up


# Fixed pair proposals for a 2-D vertical-plane fit. No dependence on roll-out seed.
_PAIRS = np.random.default_rng(2601).random((96,2))


def _panel(x,y):
    """Fit x cos(d) + y sin(d) = plane distance, rejecting clutter and partial views."""
    if len(x)<200:
        return None
    i,j = (_PAIRS*len(x)).astype(int).T
    dx,dy = x[i]-x[j],y[i]-y[j]
    keep=(np.abs(dy)>.03)&(np.abs(dx)<.55*np.abs(dy))
    if not np.any(keep):
        return None
    m = dx[keep]/dy[keep]
    b = x[i[keep]]-m*y[i[keep]]
    step = max(1,len(x)//400)
    errors = np.abs(x[None,::step]-m[:,None]*y[None,::step]-b[:,None])
    best = np.count_nonzero(errors<.002,axis=1).argmax()
    slope,offset = m[best],b[best]
    for tol in (.002,.001,.001):
        used = np.abs(x-slope*y-offset)<tol
        if used.sum()<max(180,.12*len(x)):
            return None
        sx,sy = x[used],y[used]
        dy=sy-sy.mean()
        if dy.std()<.016:
            return None
        slope = dy@(sx-sx.mean())/(dy@dy)
        offset = sx.mean()-slope*sy.mean()
    angle = -np.arctan(slope)
    if abs(angle)>np.deg2rad(25) or np.std(sx-slope*sy)>.0006:
        return None
    return float(angle),float(offset*np.cos(angle))


def _bar(x,y,z,eye,guess):
    """Solve the lateral coordinate of the observed cylindrical handle surface."""
    # Use only the vertical bar. Exclude the upper and lower mounting struts.
    use = (np.abs(x)<.015)&(np.abs(z)<.073)&(np.abs(y-guess)<.48)
    if use.sum()<18:
        return None
    x,y,z=x[use],y[use],z[use]
    # The back-side jamb can intersect the bar-depth slice. Test each
    # disconnected component against the cylinder, rejecting ambiguity.
    order=np.argsort(y)
    groups=np.split(order,np.where(np.diff(y[order])>.014)[0]+1)
    centers=[]
    for ids in groups:
        if len(ids)<18 or np.ptp(y[ids])>.035 or np.ptp(y[ids])<.003:
            continue
        c=_fit_bar(x[ids],y[ids],z[ids],eye)
        if c is not None:
            centers.append(c)
    return centers[0] if len(centers)==1 else None


def _fit_bar(x,y,z,eye):
    c=np.median(y)
    c-=.009*(eye[1]-c)/max(np.hypot(eye[0],eye[1]-c),1e-6)
    for _ in range(6):
        radius=np.maximum(np.hypot(x,y-c),1e-6)
        r=radius-.012
        grad=(c-y)/radius
        w=.001/np.maximum(np.abs(r),.001)
        c-=np.clip((w*grad)@r/max((w*grad)@grad,.5),-.004,.004)
    radial=np.abs(np.hypot(x,y-c)-.012)
    face=x*eye[0]+(y-c)*(eye[1]-c)
    ok=(radial<=.003)&(face>=0.)
    if ok.sum()<max(18,.72*len(x)) or np.ptp(z[ok])<.012:
        return None
    if np.median(radial)>.0016 or np.ptp(y[ok])<.003:
        return None
    return float(c)


class DepthPose:
    """Known closed door and nominal stand-off priors. Returns body xy, yaw error, handle xyz."""
    def __init__(self,side):
        if side not in ('pull','push'):
            raise ValueError('side must be pull or push')
        self.side=side
        # Handle relative to original station expressed in inward normal, left tangent.
        self.forward,self.lateral,deg = (.805,-.001,-45) if side=='pull' else (.340,-.299,85)
        self.alpha=np.deg2rad(deg)
        c,s=np.cos(self.alpha),np.sin(self.alpha)
        self.nominal=np.array([[c,s,0.],[-s,c,0.],[0.,0.,1.]])

    def estimate(self,p,depth,valid):
        """Exposure-synchronous joint/IMU vector, axial depth in m, validity mask."""
        if p is None or depth is None or valid is None:
            return None
        p=np.asarray(p,dtype=float)
        depth=np.asarray(depth)
        valid=np.asarray(valid)
        if p.shape!=(52,) or depth.shape!=(128,128) or valid.shape!=depth.shape:
            return None
        if not np.isfinite(p).all() or valid.dtype.kind not in 'buif':
            return None
        up=-p[46:49]
        if abs(np.linalg.norm(up)-1.)>.01 or up[2]<.97:
            return None
        up/=np.linalg.norm(up)
        height=_wheel_height(p[:12],up)
        if np.ptp(height)>.008 or abs(height.mean()-.54)>.06:
            return None
        # Effective loaded support correction from MM08 train 516 & 518, in m.
        hz=.85-(height.mean()-.0014)
        mask=(valid==1)&(depth>=.05)&(depth<=1.8)&np.isfinite(depth)
        if mask.sum()<200:
            return None
        eye,axes=_camera(p[16:22])
        B=self.nominal@_level(up)
        eye=B@eye
        xyz=(_RAYS[mask]*depth[mask,None])@(B@axes).T+eye
        x,y,z=xyz.T
        near=(np.abs(z-hz)<.52)&(x>self.forward-.28)&(x<self.forward+.56)
        plane=_panel(x[near],y[near])
        if plane is None:
            return None
        yaw,d=plane
        a=d-.075
        c,s=np.cos(yaw),np.sin(yaw)
        u,v=c*x+s*y,-s*x+c*y
        eye_xy=np.array([c*eye[0]+s*eye[1]-a,-s*eye[0]+c*eye[1]])
        b=_bar(u-a,v,z-hz,eye_xy,self.lateral)
        if b is None or np.hypot(a-self.forward,b-self.lateral)>.45:
            return None
        rot=np.array([[c,s,0.],[-s,c,0.],[0.,0.,1.]])@B
        xy=(rot.T@np.array([a-self.forward,b-self.lateral,0.]))[:2]
        handle=rot.T@np.array([a,b,hz])
        return np.r_[xy,yaw,handle]
