"""Supplementary 20transfer recheck. No changes to the first checker or to measurements.

Native body_control retained the 16 post-allocation requests in binary64 before
the normal [-1,1] clip. The policy's next observation and the 23-channel result
are binary32. The solver consumed the higher precision values. Compare both.
"""
import argparse
import json
import sys
from unittest.mock import patch

import numpy as np
import fresh2_check as frozen
from native5_check import F,sha,same,first


def compare(a,b):
    n=min(len(a['applied']),len(b['applied']))
    m=min(len(a['signals']),len(b['signals']))
    diff={}
    for name,sl in [('base',slice(0,2)),('arm',slice(2,8)),('jaw',slice(8,9))]:
        diff[name]=first(a['applied'][:,sl],b['applied'][:,sl])
    # Native local executor emits float64. Reapply the exact original clip and
    # check every binary32 saved low-level action before any prefix comparison.
    x=a['low'][:,30:46].clip(-1.,1.)
    y=b['low'][:,30:46].clip(-1.,1.)
    assert x.dtype==y.dtype==np.float64
    assert same(x.astype('f'),a['low'][:,46:62]) and same(y.astype('f'),b['low'][:,46:62])
    diff['leg']=first(x[:,:12],y[:,:12])
    diff['wheel']=first(x[:,12:],y[:,12:])
    command=min([n]+[i for i in diff.values() if i is not None])
    reported=first(a['low'][:,46:62],b['low'][:,46:62])
    native=first(x,y)
    if reported is not None: assert native is not None and native<=reported
    diff['drive_2ms']=first(a['drive'],b['drive'])
    diff['state']=first(a['qpos'],b['qpos'])
    diff['signals_2ms']=first(a['signals'],b['signals'])
    count=min(len(a['image_sha']),len(b['image_sha']),command//5+1)
    assert same(a['image_sha'][:count],b['image_sha'][:count])
    assert same(a['exposure'][:count],b['exposure'][:count])
    for field in ('signals','wheel','drive','applied','sensor','qpos','qvel'):
        if field in ('signals','wheel','drive'): end=min(m,command*10)
        elif field in ('qpos','qvel'): end=command+1
        elif field=='sensor': end=min(n,command+1)
        else: end=command
        assert same(a[field][:end],b[field][:end]),(field,command)
    assert same(x[:command],y[:command])
    if command==n: assert len(a['signals'])==len(b['signals'])
    if diff['drive_2ms'] is not None: assert diff['drive_2ms']>=command*10
    return dict(changed=command<n,first=diff,prefix_decisions=command,prefix_steps=min(m,command*10),
                common_images=count,image_count_delta=len(b['image_sha'])-len(a['image_sha']),
                identical_physical_trace=command==n,low16_binary32=reported,low16_binary64=native,
                low16_first_abs_delta=None if native is None else float(abs(x[native]-y[native]).max()))


def audit(pin=None):
    assert __debug__
    assert sha(F/'src/fresh2_check.py')=='52aec8d4c2eb9494ed820e977ffc2da91662418cb036b3501fd6db7a97ca4ca0'
    with patch.object(frozen,'compare',compare):
        report=frozen.audit(pin)
    exceptions=[]
    for r in report['primary_rows']+report['ablation_rows']:
        for key in ('comparison','vs_K'):
            if key not in r:continue
            cmp=r[key]
            if cmp['low16_binary32']!=cmp['low16_binary64']:
                exceptions.append(dict(job=r['key'],arm=r.get('ablation','K'),comparison=key,**cmp))
    report['low16_precision_differences']=exceptions
    report['definitions']['precision']='The first low16 command difference uses stored binary64 requests with the original clip. Feedback, stored applied controls and drive_2ms are binary32. All prefixes use strict equality.'
    return report


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--complete',action='store_true')
    cli.add_argument('--plan-sha')
    args=cli.parse_args()
    report=audit(args.plan_sha)
    print(json.dumps(report,allow_nan=False))
    if report['invalid'] or (args.complete and not report['verified_complete']):sys.exit(1)
