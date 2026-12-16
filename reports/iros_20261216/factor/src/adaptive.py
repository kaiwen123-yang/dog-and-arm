"""Body scheduling on top of the frozen P6/Balance arm. Install high92.boot(Adaptive).

No training or simulator launch here. Missing policy preserves legacy factorial cases.
Only the new body scheduler is isolated from privileged contact and door state.
"""
import math
import numpy as np
import guard92


DT = .002
FIXED = ('station_feedback', 'fixed_path_feedback')
TRIGGERS = ('geometric_trigger', 'motion_only_trigger', 'contact_trigger')


def smooth(x):
    x = min(1., max(0., x))
    return x*x*x*(10. + x*(-15. + 6.*x))


class Adaptive(guard92.Balance):
    def __init__(self, c):
        self.policy = c.get('policy')
        if self.policy is not None:
            if self.policy not in FIXED + TRIGGERS:
                raise ValueError('unknown body policy: ' + str(self.policy))
            if c['task'] not in ('push15', 'push25', 'pull60') or c['law'] != 'p6':
                raise ValueError('requires frozen P6 push15/push25/pull60')
            roll = self.policy != 'station_feedback'
            c = dict(c, wheels=roll, posture=roll)
        self.dynamic = self.policy in TRIGGERS
        if self.dynamic and (c.get('path') or not 0. < abs(c['length']) <= .10):
            raise ValueError('triggered motion requires a signed straight reference')
        if self.dynamic and ((c['task'] == 'pull60') != (c['length'] < 0)):
            raise ValueError('wrong longitudinal direction for task')
        super().__init__(c)
        self._geom = self._advance = self._motion = self._load = 0.
        self._speed = self._force_x = self._s = self._v = 0.
        self._prev_tcp = self._arm0 = self._axis = None
        self._hold_step = None
        self._n = 0
        self._stats = dict(policy=self.policy or 'legacy', ticks=0, geometric_ticks=0,
                           missing_control_ticks=0, end_ref_mm=None, end_body_mm=None,
                           motion_ticks=0, lead_ticks=0, first_geometry_s=None,
                           first_lead_s=None, first_ref_1mm_s=None, first_body_1mm_s=None,
                           first_wheel_s=None, first_lead=None, peak_abs_ref_mm=0.,
                           peak_body_mm=0., peak_wheel_rad_s=0., peak_leg_scale=0.,
                           peak_abs_vff_mm_s=0., peak_lead_mm=0., min_margin_deg=None,
                           peak_rel_reach_mm=0., range_force_x_N=None)

    def _decide(self, k, arm, tcp, xy, force_x):
        # Completed robot sample at k. The earliest command it affects is k+1.
        # Neither a door angle nor a contact label is an input to this function.
        t = (k - self.start)*DT
        stats = self._stats
        rel = tcp - xy
        if self._arm0 is None:
            self._arm0 = rel.copy()
        reach = float(np.linalg.norm(rel-self._arm0))*1000.
        margin = math.degrees(float(np.minimum(arm-self.limits[:, 0],
                                                self.limits[:, 1]-arm).min()))
        self._geom = max(smooth((reach-15.)/75.), smooth((25.-margin)/15.))
        prev = stats['min_margin_deg']
        stats['min_margin_deg'] = margin if prev is None else min(prev, margin)
        stats['peak_rel_reach_mm'] = max(stats['peak_rel_reach_mm'], reach)
        if self._geom > .1:
            stats['geometric_ticks'] += 1
            if stats['first_geometry_s'] is None:
                stats['first_geometry_s'] = t
        if self.policy == 'geometric_trigger':
            return

        # Actual world TCP travel over successive 20 ms FK samples, not commanded motion.
        if self._prev_tcp is not None:
            speed = float(np.linalg.norm(tcp-self._prev_tcp)) * (1000./(10*DT))
            self._speed += .20*(speed-self._speed)
        self._prev_tcp = tcp.copy()
        ready = smooth((t-.45)/.45)
        self._motion = ready*smooth((23.-self._speed)/16.)
        self._advance = self._motion
        if self.policy == 'contact_trigger':
            if force_x is None:
                self._advance = 0.
                stats['missing_control_ticks'] += 1
                return
            # Resistance on the hand starts toward world +X on both opening sides.
            # This is a delayed model estimate, not a wrist sensor or a true force.
            self._force_x += .25*(force_x-self._force_x)
            self._load = smooth((self._force_x-.55)/.90)
            self._advance *= self._load
            lo, hi = stats['range_force_x_N'] or [self._force_x, self._force_x]
            stats['range_force_x_N'] = [min(lo, self._force_x), max(hi, self._force_x)]
        stats['motion_ticks'] += int(self._motion > .1)
        if self._advance > .1:
            stats['lead_ticks'] += 1
            if stats['first_lead_s'] is None:
                stats['first_lead_s'] = t
                stats['first_lead'] = dict(sample_step=k, speed_mm_s=self._speed,
                    x_N=self._force_x if force_x is not None else None, gate=self._advance)

    def goal(self, phase, xy, yaw, theta, goal):
        # Advance the frozen arm, history, phase, and common P6 path clock once.
        moved = super().goal(phase, xy, yaw, theta, goal)
        if phase == 'open' and self._axis is None:
            self._axis = np.array([math.cos(yaw), math.sin(yaw)])
        if not self.dynamic or not self.rolling:
            return moved
        length = abs(self.c['length'])
        sign = 1. if self.c['length'] > 0. else -1.
        if phase == 'open':
            u = self.last_u
            lead = .20*length*(1.-u)*self._advance
            wanted = length*u*self._geom + lead
            self._stats['peak_lead_mm'] = max(self._stats['peak_lead_mm'], lead*1000.)
            # No backwards correction when a load disappears. Brake at bounded rate.
            target_v = min(.010, max(0., 4.*(wanted-self._s)))
            fade = 1.
        else:
            if self._hold_step is None:
                self._hold_step = self.k
            target_v = 0.
            fade = 1.-smooth((self.k-self._hold_step)*DT/.6)
        self._v += max(-.026*DT, min(.026*DT, target_v-self._v))
        self._s = min(length, self._s + DT*self._v)
        p = self._s/length
        self.refpoint = sign*self._s
        self.vff = sign*self._v
        self.bump = 4.*p*(1.-p)*fade
        return xy + self.refpoint*self._axis

    def observe(self, m, d, t, q, v, target, phase, c):
        super().observe(m, d, t, q, v, target, phase, c)
        if phase != 'open':
            return
        k = self.k-1
        stats = self._stats
        elapsed = (k-self.start)*DT
        # q is q0 from the just-finished step. d.site_xpos is the robot FK at q0.
        if k % 10 == 0:
            self._n += 1
            if self.dynamic:
                force_x = None
                if self.policy == 'contact_trigger' and self.ctrl.log:
                    obs = self.ctrl.log[-1]
                    if int(obs[0]) != k:
                        raise RuntimeError('stale force packet')
                    force_x = float(obs[40])
                self._decide(k, q[23:29], d.site_xpos[self.tcp, :2], q[:2], force_x)
        ref = float(abs(self.refpoint)*1000.)
        dx = float((q[:2]-self.opening_state[:2]) @ self._axis)*1000.
        wheel = float(np.abs(d.ctrl[3:16:4]).max())
        if abs(dx) > abs(stats['peak_body_mm']):
            stats['peak_body_mm'] = dx
        stats['peak_abs_ref_mm'] = max(stats['peak_abs_ref_mm'], ref)
        stats['peak_wheel_rad_s'] = max(stats['peak_wheel_rad_s'], wheel)
        stats['peak_leg_scale'] = max(stats['peak_leg_scale'], float(self.bump))
        if self.rolling:
            stats['peak_abs_vff_mm_s'] = max(stats['peak_abs_vff_mm_s'], float(abs(self.vff)*1000.))
        if ref >= 1. and stats['first_ref_1mm_s'] is None:
            stats['first_ref_1mm_s'] = elapsed
        if abs(dx) >= 1. and stats['first_body_1mm_s'] is None:
            stats['first_body_1mm_s'] = elapsed
        if wheel > 1.e-6 and stats['first_wheel_s'] is None:
            stats['first_wheel_s'] = elapsed
        stats['end_ref_mm'] = float(self.refpoint*1000.)
        stats['end_body_mm'] = dx

    def finalize(self, r, flag):
        if self.dense:
            r = super().finalize(r, flag)
        else:
            # Balance.finalize indexes the empty array as if it were 2-D.
            # Run its parent chain unchanged so pre-open failures keep all receipts.
            r = super(guard92.Balance, self).finalize(r, flag)
            if r['open_steps'] or r['both_steps']:
                raise RuntimeError('nonempty opening lacks its contact trace')
            empty = np.empty((0, 9), dtype='<f4')
            r.update(off_fingers=0, during_return_and_press=0, missing_first_last_deg=[],
                     contact_trace_sha=guard92.sha(empty.tobytes()))
            path = guard92.ROOT/'contacts'/(r['id']+'.npz')
            with path.with_suffix('.part').open('wb') as stream:
                np.savez_compressed(stream, sample=empty)
            path.with_suffix('.part').replace(path)
        self._stats['ticks'] = self._n
        self._stats['has_open'] = bool(r['open_steps'])
        self._stats['has_control'] = bool(r['obs_count'])
        r['adaptive'] = dict(self._stats)
        return r
