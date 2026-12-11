"""Read-only MM09 media audit. Output optional CSV to stdout. No upload or deletion."""
import argparse, csv, json, subprocess, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256

import numpy as np


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit(directory, jobs=3, output=False, missing=False):
    rows = [json.loads(line) for path in sorted(directory.glob('*/receipts.jsonl'))
            for line in path.read_text().splitlines() if line.strip()]
    require([x['seq'] for x in rows] == list(range(1, 7947)), 'Expected MM09 receipts 1..7946')
    done = {x['receipt']['job']: x for x in rows if x['receipt']['verdict'] == 'done'}
    movies = {k:x['result'] for k,x in done.items() if x['result']['kind'] == 'video'}
    require(len(movies)==744, 'Unexpected MM09 movie count')
    files = sorted(directory.glob('*/film-*-movie.mp4'))
    paths = {p.name.removesuffix('-movie.mp4'):p for p in files}
    require(len(paths)==len(files) and paths.keys()<=movies.keys(), 'Duplicate or unregistered clip')
    require({p.name.removesuffix('-loads.npz') for p in directory.glob('*/film-*-loads.npz')}==paths.keys(),
            'Unpaired loads or MP4')
    for k,m in movies.items():
        rec = done[m['source']]
        v = rec['result']
        require(v['kind']=='native' and m['result_sha']==rec['receipt']['evidence_sha']
                and m['trajectory_sha']==v['files']['motion.npz'] and m['actor_sha']==v['actor_sha']
                and m['draw']==v['draw'] and m['event_log']==v['event_log'] and m['failure']==v['failure']
                and m['decoded']==m['frames']==v['decisions']//2+1 and m['fps']==25,k)

    def verify(k):
        p = paths[k]
        m = movies[k]
        v = done[m['source']]['result']
        loads = p.with_name(k+'-loads.npz')
        for f, name in [(p,'movie.mp4'),(loads,'loads.npz')]:
            require(sha256(f.read_bytes()).hexdigest()==m['files'][name],str(f))
        with np.load(loads, allow_pickle=False) as z:
            a = z['wave']
        require(a.shape==(v['substeps'],8) and np.isfinite(a).all()
                and abs(float(a[:,1].min())-v['nearest_tcp_m'])<1e-6
                and abs(float(a[:,3].max())-v['force_peak'])<1e-5
                and int(2*np.sum(a[:,1]<=.005))==v['dwell5_ms'],k)
        result = subprocess.run(['ffprobe','-v','error','-threads','1','-select_streams','v:0',
                '-count_frames','-show_entries','stream=nb_read_frames,width,height,r_frame_rate',
                '-of','json',str(p)],capture_output=True,text=True,check=True)
        stream = json.loads(result.stdout)['streams'][0]
        require(not result.stderr and stream['r_frame_rate']=='25/1' and stream['width']==800
                and stream['height']==404 and int(stream['nb_read_frames'])==m['frames'],k)
        return len(a)

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        samples = sum(pool.map(verify,paths.keys()))
    print(json.dumps(dict(receipts=len(rows), registered_films=len(movies),
          listed_frames=sum(m['frames'] for m in movies.values()), verified_pairs=len(paths),
          decoded_frames=sum(movies[k]['frames'] for k in paths), load_samples=samples,
          absent_from_batches=len(movies)-len(paths))),file=sys.stderr)
    if missing:
        writer = csv.writer(sys.stdout, lineterminator='\n')
        writer.writerow(['film_job','source_job','mp4_sha256','loads_npz_sha256',
                         'mp4_same_hash_published','loads_npz_same_hash_published'])
        keys = ['movie.mp4','loads.npz']
        seen = [{movies[k]['files'][key] for k in paths} for key in keys]
        for k in sorted(set(movies)-paths.keys()):
            m = movies[k]
            hashes = [m['files'][key] for key in keys]
            writer.writerow([k,m['source'],*hashes,*[int(h in s) for h,s in zip(hashes,seen)]])
    elif output:
        writer = csv.writer(sys.stdout)
        writer.writerow(['film','source','draw','task','mode','intervention','inherited','events','failure',
                         'frames','mp4_sha256','loads_sha256','in_batch'])
        for k,m in sorted(movies.items()):
            v = done[m['source']]['result']
            writer.writerow([k,m['source'],m['draw'],v['task'],v['mode'],v['intervention'],v['inherited'],
                             v['events'],v['failure'],m['frames'],m['files']['movie.mp4'],m['files']['loads.npz'],
                             paths[k].parent.name if k in paths else ''])


if __name__=='__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--batches',type=Path,default=Path('results/multimodal/mm09_20261210/batches'))
    ap.add_argument('--jobs',type=int,default=3)
    op = ap.add_mutually_exclusive_group()
    op.add_argument('--csv',action='store_true')
    op.add_argument('--unpublished',action='store_true')
    args = ap.parse_args()
    audit(args.batches,args.jobs,args.csv,args.unpublished)
