"""Replay frozen original actor inputs on the selected device, then time full batch-one inference."""
import argparse
import json
from pathlib import Path
import platform
from time import perf_counter_ns

import numpy as np
import torch

from .policy import Policy, file_sha256, source_history


def verify(args):
    torch.set_num_threads(args.threads)
    policy = Policy(args.bundle, args.device)
    sample_path = args.samples or args.bundle/'source_samples.npz'
    with np.load(sample_path, allow_pickle=False) as samples:
        records = {k:samples[k] for k in samples.files}
    rows, inputs = [], []
    for idx, (clip, frame) in enumerate(zip(records['clip'],records['frame'])):
        q, v, a = (records[k][idx] for k in ('qpos','qvel','previous'))
        history = source_history(q,v,a,policy.manifest['home_q24'])
        goal = policy.goal(str(clip),int(frame),q[-1,:3],q[-1,3:7])
        raw, clipped, physical = policy.predict(history,goal)
        err = {k:float(np.max(np.abs(y-records[k][idx]))) for k,y in
               [('history',history),('goal',goal),('raw',raw),('clipped',clipped)]}
        delta = np.abs(physical-records['target7'][idx])
        err.update(arm_rad=delta[:6].tolist(), max_arm_rad=float(delta[:6].max()), jaw_width_m=float(delta[6]))
        historic = float(records['historic_raw_max_abs'][idx])
        rows.append(dict(clip=str(clip), frame=int(frame), observed_frame=int(records['observed_frame'][idx]),
                         phase=str(records['phase'][idx]), error=err,
                         original_vs_logged_raw_max_abs=historic if np.isfinite(historic) else None))
        inputs.append((str(clip),int(frame),q[-1,:3],q[-1,3:7],history))
    bounds = dict(goal=2e-5,history=2e-5,raw=2e-5,clipped=2e-5,max_arm_rad=5e-5,jaw_width_m=1e-6)
    maxima = {k:max(row['error'][k] for row in rows) for k in bounds}
    passed = all(maxima[key]<=limit for key,limit in bounds.items())
    samples = []
    for i in range(args.warmup+args.iterations):
        clip, frame, xyz, quat, history = inputs[i%len(inputs)]
        start = perf_counter_ns()
        goal = policy.goal(clip,frame,xyz,quat)
        t_goal = perf_counter_ns()
        policy.predict(history,goal)  # mandatory device-to-host copy synchronizes CUDA
        finish = perf_counter_ns()
        if i >= args.warmup:
            samples.append([(t_goal-start)/1e6, (finish-t_goal)/1e6, (finish-start)/1e6])
    times = np.asarray(samples)
    percentiles = {name:dict(zip(('p50','p95','p99','max'),np.percentile(times[:,i],[50,95,99,100]).tolist()))
                   for i,name in enumerate(('goal','actor_mapping','goal_to_target7'))}
    return dict(device=args.device, machine=platform.machine(), node=platform.node(), python=platform.python_version(),
                torch=str(torch.__version__), cuda=torch.version.cuda, threads=args.threads,
                manifest_sha256=file_sha256(args.bundle/'manifest.json'), samples_sha256=file_sha256(sample_path), passed=passed, maxima=maxima,
                tolerances=bounds, rows=rows, latency_ms=percentiles, warmup=args.warmup, repetitions=args.iterations,
                exceeded_20ms=int((times[:,2]>20).sum()), measurement='unpaced batch-one FP32; goal, model, host transfer and physical mapping; hardware acquisition, scheduling and disk excluded')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', required=True,type=Path)
    parser.add_argument('--samples', type=Path, help='Optional separate original-implementation fixtures')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--threads',type=int,default=1)
    parser.add_argument('--warmup',type=int,default=30)
    parser.add_argument('--iterations',type=int,default=300)
    parser.add_argument('--output',required=True,type=Path)
    args = parser.parse_args()
    if args.iterations<1 or args.warmup<0 or args.threads<1:
        parser.error('Invalid benchmark counts')
    report = verify(args)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write('\n')
    print(json.dumps({k:report[k] for k in ('device','passed','maxima','latency_ms','exceeded_20ms')}))
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
