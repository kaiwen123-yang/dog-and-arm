"""Offline reference operators, Python/NumPy/SciPy. No simulator, robot bridge or training.
Matrices and units in demo.py are synthetic. A physical controller needs measured dynamics.
"""
import numpy as np
from scipy.optimize import linprog
from scipy.special import softmax


def _solve(cost, lhs, rhs, bounds):
    res=linprog(cost, A_ub=lhs, b_ub=rhs, bounds=bounds, method="highs")
    if not res.success:
        raise ValueError("No certified optimum: "+res.message)
    return res


def arm_reserve(A,D,w,h,arm_bounds,b):
    """Maximize signed common reserve with fixed base plan b.
    Constraints are A a + D b + w r <= h. Set w=0 for hard constraints.
    Negative r is a failed diagnostic, never permission to execute.
    The returned supergradient is local to this particular linearization.
    """
    A,D,w,h,b=map(lambda x: np.asarray(x,float),(A,D,w,h,b))
    if np.any(w<0) or not np.any(w>0):
        raise ValueError("invalid reserve weights")
    sol=_solve(np.r_[np.zeros(A.shape[1]),-1.],np.c_[A,w],h-D@b,
               list(arm_bounds)+[(None,None)])
    price=-sol.ineqlin.marginals
    return sol.x[:-1],float(sol.x[-1]),-D.T@price,price


def joint_reserve(A,D,w,h,arm_bounds,base_bounds):
    """Centralized LP for comparison at the same frozen linearization."""
    sol=_solve(np.r_[np.zeros(A.shape[1]+D.shape[1]),-1.],np.c_[A,D,w],h,
               list(arm_bounds)+list(base_bounds)+[(None,None)])
    return sol.x[:-1],float(sol.x[-1])


def by_cuts(A,D,w,h,arm_bounds,base_bounds,start,tol=1e-8,max_iter=50):
    """Exchange arm value-function cuts with a base master problem.
    Assumes feasible arm hard constraints throughout the tested base domain.
    Infeasible subproblems fail closed. This solver does not generate feasibility cuts.
    """
    b=np.asarray(start,float)
    if not all(lo<=x<=hi for x,(lo,hi) in zip(b,base_bounds)):
        raise ValueError("initial point is not in the base box")
    L=[]; R=[]; best=-np.inf; point=None
    for k in range(max_iter):
        a,r,g,_=arm_reserve(A,D,w,h,arm_bounds,b)
        if r>best:
            best,point=r,np.r_[a,b]
        L.append(np.r_[-g,1.])
        R.append(r-g@b)
        m=_solve(np.r_[np.zeros_like(b),-1.],np.stack(L),R,
                 list(base_bounds)+[(None,None)])
        if m.x[-1]<best-tol:
            raise ArithmeticError("inconsistent bounds")
        if m.x[-1]-best<=tol:
            return point,best,k+1
        b=m.x[:-1]
    raise RuntimeError("cut budget exhausted without convergence")


def incidence(mask):
    """One column per admissible (arm,body) edge, in C order."""
    mask=np.asarray(mask,bool)
    if mask.ndim!=2 or not mask.any():
        raise ValueError("empty support")
    i,j=np.where(mask)
    B=np.zeros((sum(mask.shape),len(i)))
    B[i,np.arange(len(i))]=1
    B[len(mask)+j,np.arange(len(i))]=1
    return B


def projector(B):
    """Project edge features onto changes with zero row and column sums."""
    return np.eye(B.shape[1])-np.linalg.pinv(B,rcond=1e-12)@B


def cycle_attention(B,Q,K,V,available):
    """One cross-attention head for the interaction channel only.
    Inputs Q are per-edge features after the nonlinear arm-body query map.
    K,V contain history tokens, all edges see the same timestamp mask.
    No trainable weights, normalization layers or policy heads are assumed.
    """
    P=projector(B)
    if not np.any(available):
        return np.zeros((B.shape[1],V.shape[1]))
    logits=(P@Q)@K.T/np.sqrt(Q.shape[1])
    logits[:,~np.asarray(available,bool)]=-np.inf
    return P@(softmax(logits,axis=1)@V)


def coupling(mask,base,z,temperature=1.,tol=1e-12):
    """Positive, frozen reference mass on the admissible edges is required.
    Solve max <z,p> - temperature KL(p||base), Bp=B base. Off-support mass is zero.
    """
    mask=np.asarray(mask,bool);B=incidence(mask)
    p0=np.asarray(base,float);z=np.asarray(z,float)
    if (p0.shape!=(mask.sum(),) or z.shape!=p0.shape or np.min(p0)<=0 or
        not np.isclose(p0.sum(),1.,atol=1e-10,rtol=0) or temperature<=0):
        raise ValueError("invalid support, temperature or reference mass")
    if np.linalg.matrix_rank(B)==B.shape[1]:
        return p0.copy()
    target=B@p0
    i,j=np.where(mask)
    nr,nc=mask.shape
    logx=np.log(p0)+z/temperature
    x=np.exp(logx-logx.max())
    if not np.isfinite(x).all() or (x<=0).any():
        raise ValueError("invalid mass, need log-domain scaling")
    for _ in range(3000):
        x*=target[:nr][i]/np.bincount(i,weights=x,minlength=nr)[i]
        x*=target[nr:][j]/np.bincount(j,weights=x,minlength=nc)[j]
        if np.max(np.abs(B@x-target))<tol:
            return x
    raise RuntimeError("no converged coupling")


def jacobian(B,p,temperature=1.):
    """dp/dz for the fixed-marginal layer. Assumes unchanged positive support."""
    W=np.diag(p)
    return (W-W@B.T@np.linalg.pinv(B@W@B.T,rcond=1e-12)@B@W)/temperature


def clipped_gradient(mask,base,z,old,actions,adv,actor_mask,temperature=1.,eps=.2):
    """Single-state PPO objective and logit gradient for a frozen proposal table.
    Use only genuine sampled joint indices. Counterfactual labels are not PPO data.
    """
    p=coupling(mask,base,z,temperature)
    idx=np.asarray(actions)[np.asarray(actor_mask,bool)]
    v=np.asarray(adv,float)[np.asarray(actor_mask,bool)]
    old=np.asarray(old,float)
    if not len(v):
        return 0.,np.zeros_like(p)
    if np.any(idx<0) or np.any(idx>=len(p)) or np.any(old[idx]<=0):
        raise ValueError("invalid action or support")
    ratio=p[idx]/old[idx]
    value=np.minimum(ratio*v,np.clip(ratio,1.-eps,1.+eps)*v).mean()
    use=np.where(v>=0,ratio<1+eps,ratio>1-eps)
    dp=np.bincount(idx,weights=v*use/old[idx],minlength=len(p))/len(v)
    return float(value),jacobian(incidence(mask),p,temperature).T@dp

