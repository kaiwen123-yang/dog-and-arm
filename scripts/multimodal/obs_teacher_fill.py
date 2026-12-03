"""Borrow free native slots for a bounded group of the already registered 512 teacher identities."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import multiprocessing as mp
from scripts.multimodal.obs_budget import read,put,result_root
from scripts.multimodal.obs_teacher import run_one

def run(root,batch,width):
    gate=read(root/'B/gate.json');pre=read(root/'B/prefix.json')
    if not gate['passed'] or not pre['passed']:raise ValueError('Expansion is not admitted')
    high=512-8*batch;indices=range(high-8,high)
    if min(indices)<64:raise ValueError('Not a post-gate teacher identity')
    # The producer uses the same case lock and identity. Whichever job arrives later reads the completed receipt.
    with ProcessPoolExecutor(max_workers=width,mp_context=mp.get_context('spawn')) as pool:
        rows=list(pool.map(run_one,[(root,'initial',i,gate['look']) for i in indices]))
    put(root/f'B/borrowed/{batch:02d}.json',dict(indices=list(indices),workers=width,
          existing_teacher_ids=True,results=[r['path'] for r in rows]))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--batch',required=True,type=int);p.add_argument('--workers',type=int,default=4)
    a=p.parse_args();run(result_root(a.root),a.batch,a.workers)
