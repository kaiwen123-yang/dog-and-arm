"""Check the complete pinned Git object set offline. Needs full history and all 16 pinned tips.
Run from inside a full checkout, using Python 3. No remote access or training.
"""
from pathlib import Path
import collections
import hashlib
import json
import os
import subprocess

def check():
    os.environ.update(GIT_NO_LAZY_FETCH="1",GIT_OPTIONAL_LOCKS="0")
    ref=json.loads(Path(__file__).with_name("repo.json").read_bytes())
    refs=[v["tip"] for v in ref["refs"].values()]
    cmd=["git","rev-list","--objects","--no-object-names",*refs]
    ids=sorted(set(subprocess.check_output(cmd).splitlines()))
    summary=hashlib.sha256()
    counts=collections.Counter()
    sizes=collections.Counter()
    with subprocess.Popen(["git","cat-file","--batch"],stdin=subprocess.PIPE,stdout=subprocess.PIPE) as git:
        for oid in ids:
            git.stdin.write(oid+b"\n")
            git.stdin.flush()
            header=git.stdout.readline().split()
            if len(header)!=3 or header[0]!=oid:
                raise RuntimeError("Full clone required, unavailable object "+oid.decode())
            _,kind,n=header
            obj=hashlib.sha1(kind+b" "+n+b"\0")
            content=hashlib.sha256()
            left=int(n)
            while left:
                buf=git.stdout.read(min(2**20,left))
                if not buf:
                    raise EOFError(oid)
                obj.update(buf)
                content.update(buf)
                left-=len(buf)
            if git.stdout.read(1)!=b"\n" or obj.hexdigest()!=oid.decode():
                raise ValueError(oid)
            summary.update(oid+b" "+content.hexdigest().encode()+b"\n")
            counts[kind.decode()]+=1
            sizes[kind.decode()]+=int(n)
        git.stdin.close()
    if dict(counts)!=ref["counts"] or dict(sizes)!=ref["bytes_by_type"] or summary.hexdigest()!=ref["hash_of_sorted_ids_and_sha256"]:
        raise ValueError("Inventory mismatch")
    return len(ids),summary.hexdigest()

if __name__=="__main__":
    print(check())

