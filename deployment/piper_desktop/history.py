"""Bridge a stationary Piper's real six angles and full jaw width into the u1 history."""
import numpy as np


class DeskHistory:
    def __init__(self, manifest, root_quat):
        self.home = np.asarray(manifest["home_q24"], dtype=np.float32)
        names = manifest["joint_names24"]
        self.arm = [names.index(f"piper_joint{i}") for i in range(1, 7)]
        self.fingers = [names.index(f"piper_gripper_joint{i}") for i in (1, 2)]
        w, x, y, z = root_quat
        if not np.isclose(np.linalg.norm(root_quat), 1., atol=1e-5):
            raise ValueError("Expected unit virtual-root quaternion wxyz")
        self.gravity = np.array([2*(w*y-x*z), -2*(w*x+y*z), 2*(x*x+y*y)-1])
        self.offset = np.asarray(manifest["action_offset"], dtype=np.float32)
        self.scale = np.asarray(manifest["action_scale"], dtype=np.float32)
        self.previous = np.zeros(23, np.float32)
        self.rows = None

    def applied_target(self, target):
        """Call only after an accepted physical or simulated seven-channel command."""
        target = np.asarray(target)
        a = (target-self.offset[16:])/self.scale[16:]
        if a.shape != (7,) or not np.isfinite(a).all() or np.max(np.abs(a)) > 1.00001:
            raise ValueError("Applied target outside source action mapping")
        # Home-position legs and stationary wheels map to normalized zero.
        self.previous[16:] = a

    def update(self, joints, width, joint_velocity, width_velocity):
        q = self.home.copy()
        v = np.zeros_like(q)
        q[self.arm], v[self.arm] = joints, joint_velocity
        q[self.fingers] = [width/2, -width/2]
        v[self.fingers] = [width_velocity/2, -width_velocity/2]
        row = np.r_[self.gravity, np.zeros(3), q-self.home, v, self.previous].astype(np.float32)
        if row.shape != (77,) or not np.isfinite(row).all():
            raise ValueError("Invalid real feedback")
        if self.rows is None:
            self.rows = np.repeat(row[None], 10, axis=0)
        else:
            self.rows[:-1] = self.rows[1:].copy()
            self.rows[-1] = row
        return self.rows
