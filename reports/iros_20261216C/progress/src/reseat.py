"""Causal position corrections for frozen pull60, installed via high92.boot(Reseat)."""
import math
import numpy as np
import guard92


def ramp(x):
    x = max(0., min(1., x))
    return x*x*x*(10.+x*(-15.+6.*x))


def slew(x, target, speed):
    return x + max(-.002*speed, min(.002*speed, target-x))


class Reseat(guard92.Balance):
    def __init__(self, c):
        self.variant = c['intervention']
        if self.variant not in ('base', 'depth', 'finish', 'combined', 'relief', 'reserve'):
            raise ValueError(self.variant)
        if c['task'] != 'pull60' or c['law'] != 'p6':
            raise ValueError('pull60 P6 only')
        super().__init__(c)
        self.ztrim = self.yrelief = self.assist = 0.
        self.width_trim = self.dz = self.da = self.err = self.angle = 0.
        self.old_z = None
        self.actions = {k: dict(first=None, peak_mm=0., active_steps=0, integral_mm_s=0.)
                        for k in ('axial', 'side_relief', 'jaw_relief_reduction', 'finish')}
        self.peak_z = self.peak_err = self.post_budget_peak_z = 0.
        self.budget_at = self.late_at = None

    def observe(self, m, d, t, q, v, target, phase, c):
        super().observe(m, d, t, q, v, target, phase, c)
        if phase != 'open':
            return
        # Same completed FK and joint sample as the P6 grip observer.
        self.angle = math.degrees(float(q[self.qid]))
        self.err = float(np.linalg.norm(d.site_xpos[self.hand]-d.site_xpos[self.tcp]))*1000.
        if self.old_z is not None:
            self.dz += .04*((self.contact_z-self.old_z)/.002-self.dz)
        self.da += .02*(math.degrees(float(v[self.dof]))-self.da)
        self.old_z = self.contact_z
        self.peak_z = max(self.peak_z, self.contact_z)
        self.peak_err = max(self.peak_err, self.err)
        if self.count >= 16 and self.step0 < 0:
            if self.budget_at is None:
                self.budget_at = self._stamp()
            self.post_budget_peak_z = max(self.post_budget_peak_z, self.contact_z)
        if self.angle >= 55. and self.late_at is None:
            self.late_at = self._stamp()

    def _stamp(self):
        return dict(t_s=(self.k-1-self.start)*.002, angle_deg=self.angle,
                    speed_deg_s=self.da, z_mm=self.contact_z, dz_mm_s=self.dz,
                    gap_mm=self.err, pulses=self.count, pulse_mm=float(self.depth),
                    side_mm=float(self.yshift))

    def _record(self, name, value):
        if value <= 1.e-9:
            return
        record = self.actions[name]
        record['integral_mm_s'] += value*.002
        record['peak_mm'] = max(record['peak_mm'], value)
        if value > .01:
            record['active_steps'] += 1
            if record['first'] is None:
                record['first'] = self._stamp()

    def goal(self, phase, xy, yaw, theta, goal):
        moved = super().goal(phase, xy, yaw, theta, goal)
        if self.variant == 'base' or self.old_z is None:
            return moved
        axial = relief = finish = 0.
        self.width_trim = 0.
        if phase == 'open' and self.latched:
            if self.variant in ('depth', 'combined', 'reserve'):
                # Maintain depth after the last finite regrip. Anticipate only outward
                # drift, and do not impose a lateral manipulation during recovery.
                if self.count >= 16 and self.step0 < 0:
                    expected = self.contact_z + .10*min(4., max(0., self.dz))
                    axial = 2.9*ramp((expected-2.86)/1.12)*ramp((goal-self.angle-6.)/5.)
            if self.variant in ('depth', 'combined', 'relief'):
                # Suppress side traction and a fraction of jaw relaxation together.
                # Normal load is an audit signal only, never a controller input.
                overlap = ramp((self.yshift-1.70)/.65)*ramp(self.depth/3.50)
                relief = .60*overlap
                self.width_trim = .36*overlap*self.opening_delta
                self.opening_delta -= self.width_trim
            if self.variant in ('finish', 'combined'):
                # Slow final arc only. Taper with actual progress and available gap.
                remaining = goal-self.angle
                finish = (.65*ramp((self.angle-54.)/3.)*ramp((1.50-self.da)/.95)
                          *ramp((remaining-.12)/.36)*ramp((4.40-self.err)/1.10))
        self.ztrim = slew(self.ztrim, axial, 5.0)
        self.yrelief = slew(self.yrelief, relief, 4.0)
        self.assist = slew(self.assist, finish, 1.6)
        self._record('axial', self.ztrim)
        self._record('side_relief', self.yrelief)
        self._record('jaw_relief_reduction', self.width_trim)
        self._record('finish', self.assist)
        return moved

    def tweak(self, phase, p, R, a):
        p, R = super().tweak(phase, p, R, a)
        if phase not in ('open', 'hold'):
            return p, R
        if self.assist:
            radius = p[:2] - [1.5, -.425]
            tangent = np.array([-radius[1], radius[0], 0.])/np.linalg.norm(radius)
            p = p + (.001*self.assist)*tangent
        if self.ztrim:
            p = p + (.001*self.ztrim)*R[:, 2]
        if self.yrelief:
            p = p + (.001*self.yrelief)*R[:, 1]
        return p, R

    def finalize(self, r, flag):
        if self.dense:
            r = super().finalize(r, flag)
        else:
            r = super(guard92.Balance, self).finalize(r, flag)
            if r['open_steps'] or r['both_steps']:
                raise RuntimeError('missing contact data')
            sample = np.empty((0, 9), dtype='<f4')
            path = guard92.ROOT/'contacts'/(r['id']+'.npz')
            with path.with_suffix('.part').open('wb') as stream:
                np.savez_compressed(stream, sample=sample)
            path.with_suffix('.part').replace(path)
            r.update(off_fingers=0, during_return_and_press=0, missing_first_last_deg=[],
                     contact_trace_sha=guard92.sha(sample.tobytes()))
        r['reseat'] = dict(intervention=self.variant, actions=self.actions,
                           has_open=bool(r['open_steps']), after_last_pulse=self.budget_at,
                           peak_exit_mm=self.peak_z, peak_gap_mm=self.peak_err,
                           peak_exit_after_last_mm=self.post_budget_peak_z, at55=self.late_at)
        return r
