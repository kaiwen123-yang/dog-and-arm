"""Verify MM06 source locks and recover small MM05 receipts without running old code."""
import gzip
import hashlib
import json
import os
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np
from scripts.multimodal.mm05_common import read, write, digest

REPO = Path(__file__).resolve().parents[2]
RUN = Path('/root/autodl-tmp/mm06-20261203')
OLD = RUN.with_name('mm05-20261202')
HISTORY = REPO / 'results/multimodal/mm06_20261203/mm05-readback'
REG = REPO / 'results/planning/multimodal_mm06_20261203/registration.json'
MM05_PUBLISHED = RUN.with_name('dog-and-arm-mm05') / 'results/multimodal/mm05_20261202'

def retrieve():
    reg = read(REG)
    parents = read(MM05_PUBLISHED/'A1.json')['selected']
    assert parents == reg['source_parents']
    for item in parents.values():
        for field, lock in [('high','high_sha'),('low','actuation_low_sha')]:
            assert digest(item[field]) == item[lock], item[field]
    identity = {'registration_sha256':digest(REG), 'main_at_start':'d9ba52796479245a9ebc8161bd75ed5686cb8ff5',
                'root':str(RUN),'source_parents':parents, 'MM05_reference_files':{
                n:digest(MM05_PUBLISHED/(n+'.json')) for n in ('A1','formal','final-ledger','manifest','retention')}}
    origin = RUN/'F/origin.json'
    if origin.exists() and read(origin) != identity:
        raise RuntimeError('run identity differs from existing source lock')
    write(origin,identity)
    inventory = {}
    def recover(rel):
        path = OLD / rel
        if not path.is_file():
            inventory[str(rel)] = {'state':'NA','reason':'no such saved receipt'}
            return None
        dest = HISTORY / rel
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(path,dest)
        inventory[str(rel)] = {'sha256':digest(dest),'bytes':dest.stat().st_size,'source':str(path)}
        return read(dest)
    for name in ['F/GPU-result.json','A/GPU-handoff.json','F/performance/main-training-window.json',
                 *(f'E/{s}/fit.json' for s in reg['seeds'])]:
        recover(name)
    pairs = []
    for s in reg['seeds']:
        for b in (3,4):
            for method,folder in [('M05-CUR','main'),('M05-CUR-MEM','MEM')]:
                base=Path(f'D/{folder}/{method}/{s}/block{b}')
                row={'method':method,'seed':s,'block':b}
                for mode in ('development','regression'):
                    cases=recover(base/mode/'cases.json')
                    row[mode]=None
                    if cases:
                        row[mode]={k:cases[k] for k in ('denominator','success','ordered_events','settled','event_reach_counts','p95_station_m','physics_substeps')}
                        for src in cases['cases']:
                            recover(Path(src).relative_to(OLD))
                pairs.append(row)
    write(HISTORY/'same-block.json',pairs)
    windows=defaultdict(list)
    src=OLD/'F/resources.jsonl'
    if src.is_file():
        with src.open() as stream:
            for line in stream:
                r=json.loads(line)
                windows[','.join(sorted(r['running'])) or 'idle'].append(r)
    def stats(rs):
        return {'samples':len(rs),'first':rs[0]['at'],'last':rs[-1]['at'],
                'GPU_busy_pct_p50_p95':np.percentile([r['busy_pct'] for r in rs],[50,95]).tolist(),
                'max_GPU_MiB':max(r['used_MiB'] for r in rs)}
    write(HISTORY/'resource-windows.json',{'source':str(src),'sha256':digest(src) if src.is_file() else None,
          'grouping':'exact set of simultaneously active jobs; noncontiguous samples grouped',
          'by_active_jobs':{k:stats(rs) for k,rs in windows.items()}})
    write(HISTORY/'inventory.json',{'source':str(OLD),'retrieved':inventory,'new_physics_substeps':0})
    write(RUN/'F/MM05-readback.json',{'local':str(HISTORY),'files_available':sum('sha256' in x for x in inventory.values()),
          'missing':[k for k,v in inventory.items() if 'sha256' not in v]})
if __name__ == '__main__':
    retrieve()
