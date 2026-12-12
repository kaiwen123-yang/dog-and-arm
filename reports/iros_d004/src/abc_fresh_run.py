"""Conditional D004 worker. The frozen ABC switches are pull-only.

The draft constructor checks non-overlap of A and C even on an inactive push.
Push15 has only 71 ticks from begin4 to decel, versus 105 required for active A.
Use the exact K actor for this negative control; preserve its trace diagnostics.
The gate checks unchanged applied commands, physical states and all substeps.
"""
import re
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import abc_run
from regular import Regular


class InactivePush15(Regular):
    def __init__(self,w,s,job):
        assert s['side']=='push' and s['goal']==15 and job['variant'] in abc_run.ARMS
        super().__init__(w,s,dict(pull=job['pull'],push=job['push']))
        phases = self.nav.phases
        self.begin4 = int(np.flatnonzero(phases==4)[0])
        self.begin6 = int(np.flatnonzero(phases==6)[0])
        self.finish = self.begin6 - abc_run.factors.PARAM['hold_tail']
        self.decel = self.finish - abc_run.factors.PARAM['terminal_span']
        assert self.decel-self.begin4 == 71
        self.jaw_ticks = 0

    def act(self,a):
        self.elapsed = int(self.nav.obs.cursor)-self.begin4
        p = a['p']
        self.jaw_ticks = self.jaw_ticks+1 if .012<=p[22]<=.035 and abs(p[45])<.04 else 0
        return super().act(a)

    def diag(self):
        return [self.elapsed,0.,0.,0.,0.,0.,0.,0.,0.,0.,self.jaw_ticks,False,self.safety]

    def report(self):
        return dict(**super().report(),intervention=dict(A=None,B=None,C=None),
                    duration=dict(A=0,B=0,C=0),begin4=self.begin4,decel=self.decel,
                    finish=self.finish,release=self.begin6,armed_a=False,
                    inactive_push15=True,effective_controller='K')


def main(name,d):
    assert re.fullmatch(r'abc_fresh_[0-9]{2}_(K|selected)',name)
    plan, _ = abc_run.inputs(name)
    job = plan['jobs'][name]
    scene = plan['scenes'][job['scene']]
    if job['controller']!='K' and scene['side']=='push' and scene['goal']==15:
        with patch.object(abc_run.factors,'build',InactivePush15):
            return abc_run.main(name,d)
    return abc_run.main(name,d)


if __name__=='__main__':
    main(sys.argv[1],Path(sys.argv[2]).resolve())
