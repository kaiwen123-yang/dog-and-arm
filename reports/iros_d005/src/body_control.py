"""D005 body posture. Nominal kinematic calibration, no live pose/force inputs."""
import numpy as np
import mujoco as mj

LIMIT = np.asarray([.004, .006, .002, .0025])  # vx, yaw rate, height, +Y pitch


def basis(model, mp):
    """Per-leg linearization at the fixed home stance, in body coordinates.

    Preserve each nominal contact point under infinitesimal body translation
    along +Z and rotation about +Y. Yaw trim belongs to the original executor.
    """
    d = mj.MjData(model)
    mj.mj_resetDataKeyframe(model, d, model.key('home').id)
    mj.mj_forward(model, d)
    root = model.body('m1_base_link').id
    rot = d.xmat[root].reshape(3,3)
    gains = np.empty((12,2))
    jac = np.empty((3, model.nv))
    for i in range(4):
        indices = slice(3*i,3*i+3)
        wheel = model.joint(mp.names[12+i])
        assert all(name.split('_')[1]==wheel.name.split('_')[1] for name in mp.names[indices])
        body = int(wheel.bodyid[0])
        point = d.xanchor[wheel.id] - .096*rot[:,2]
        x, _, z = rot.T @ (point-d.xpos[root])
        mj.mj_jac(model, d, jac, None, point, body)
        A = rot.T @ jac[:,mp.dof[indices]]
        assert np.linalg.cond(A)<100
        gains[indices] = np.linalg.solve(A, [[0.,-z], [0.,0.], [-1.,x]])
    return gains


class Body:
    """Install once on a native World. Set the two posture references before each tick.

    The public high9 interface still carries the velocity, yaw rate and arm.
    The native clamp, velocity PI, leg yaw trim and bias feedforward are unchanged.
    The caller supplies the temporal envelope. Zero reference is an exact bypass.
    """
    def __init__(self, w):
        assert not hasattr(w.actual,'_d005_body') and w.cfg['rolling_radius_m']==.096
        mp = w.writer.mapping
        self.gains = basis(w.m, mp)
        self.request, self.delta = np.zeros(2), np.zeros(12)
        self.raw = self.nominal = None
        prior = w.actual.update

        def update(data, request, *, emit=True):
            u = prior(data, request, emit=emit)
            if emit:
                self.nominal = u.copy()
                if np.any(self.delta):
                    u = u.copy()
                    u[:12] += self.delta/mp.scale[:12]
                self.raw = u.copy()
            return u

        w.actual.update = update
        w.actual._d005_body = True

    def set(self, dz_m, pitch_rad):
        target = np.asarray([dz_m, pitch_rad], dtype=float)
        assert target.shape==(2,) and np.isfinite(target).all()
        assert np.all(abs(target)<=LIMIT[2:]+1.e-12)
        self.request = target
        self.delta = self.gains @ target
