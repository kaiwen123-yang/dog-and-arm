"""Read-only comparison. No network requests, changes, removal permissions or shell calls."""
import argparse, csv, hashlib, json
from collections import Counter
from pathlib import Path

REPO=Path(__file__).resolve().parents[2]
GROUP=REPO/'results/multimodal/mm08_20261210/storage/release-groups.json'
MEDIA=REPO/'reports/mm09_20261211/unpublished.csv'

def read(p):return json.loads(p.read_text())
def require(x):
    if not x:raise ValueError('Missing, duplicated or mismatched receipt/remote object. Leave all sources in place.')

def check_receipts(groups,history,assets):
    matched=set()
    proofs=Counter()
    index={x['id']:x for x in assets}
    require(len(index)==len(assets))
    for x in history['receipts']:
        i=x['index']
        require(i not in matched and 0<=i<len(groups))
        g=groups[i];a=index.get(x['asset_id'])
        method=x.get('proof','download')
        require(method in ('download','github_digest') and isinstance(x.get('sha256'),str)
                and len(x['sha256'])==64 and all(k in '0123456789abcdef' for k in x['sha256']))
        if method=='download':require(x.get('readback_sha256')==x['sha256'])
        else:require(x.get('github_digest')=='sha256:'+x['sha256'])
        if 'readback_sha256' in x:require(x['readback_sha256']==x['sha256'])
        if 'github_digest' in x:require(x['github_digest']=='sha256:'+x['sha256'])
        proofs[method]+=1
        require(a and a['state']=='uploaded' and x['name']==g['name']==a['name'] and
                a['size']==x['bytes'] and x['members']==len(g['files']) and x['verified'] is True and
                a['digest']=='sha256:'+x['sha256'] and
                x['group']==hashlib.sha256(json.dumps(g,sort_keys=True,separators=(',',':')).encode()).hexdigest())
        matched.add(i)
    require(len(matched)==history['batches'])
    missing=[g for i,g in enumerate(groups) if i not in matched]
    remote_names=set(a['name'] for a in assets)
    return dict(matched=len(matched),proofs=dict(proofs),other_release_assets=len(assets)-len(matched),
            remaining_groups=len(missing),remaining_weights=sum(len(g['files']) for g in missing),
            remaining_bytes=sum(x['bytes'] for g in missing for x in g['files']),
            already_named_unreconciled=[g['name'] for g in missing if g['name'] in remote_names],
            recorded_removed=history['removed'],recorded_removed_bytes=history['source_logical_bytes_removed'])

def media(path,root=None):
    candidates={}
    with path.open() as f:
        for row in csv.DictReader(f):
            for field,file in [('mp4','movie.mp4'),('loads_npz','loads.npz')]:
                if int(row[field+'_same_hash_published']):continue
                sha=row[field+'_sha256']
                candidates.setdefault(sha,[]).append((row['film_job'],file))
    tally=Counter(pairs[0][1] for pairs in candidates.values())
    output=dict(unique_to_locate=dict(tally),scanned=False)
    if root:
        root=root.resolve(strict=True)
        seen=Counter()
        for sha,pairs in candidates.items():
            match=False
            for name,file in pairs:
                p=root/name/file
                if p.is_symlink() or p.resolve()!=p or not p.is_file() or not p.is_relative_to(root):continue
                prior=p.stat()
                with p.open('rb') as f:actual=hashlib.file_digest(f,'sha256').hexdigest()
                post=p.stat()
                if actual==sha and (prior.st_dev,prior.st_ino,prior.st_mtime_ns,prior.st_size)==(post.st_dev,post.st_ino,post.st_mtime_ns,post.st_size):
                    match=True;break
            seen['same' if match else 'missing_or_changed']+=1
        output.update(scanned=True,local=dict(seen))
    return output

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('receipts',type=Path,help='MM08 release-receipts.json from current main, not historic run')
    p.add_argument('assets',type=Path,help='Flat release metadata array, all pages, for mm08-recovery-20261210')
    p.add_argument('--jobs',type=Path,help='Optional MM09 jobs directory for read-only media hashing')
    a=p.parse_args()
    print(json.dumps(dict(legacy=check_receipts(read(GROUP),read(a.receipts),read(a.assets)),
                          MM09=media(MEDIA,a.jobs),removed_by_this_script=0),indent=2))
