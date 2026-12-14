"""Restore individual D004-D006 files from the supplemental public Release manifest.
From the repository root: python reports/iros_20261214/restore_trace.py RELATIVE_PATH OUTPUT
Use --check to verify index structure without a network request. Never unpickle a weight.
"""
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import sys
import zipfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from scripts.mm08.recover_release import download, require

PREFIX = "https://github.com/kaiwen123-yang/dog-and-arm/releases/download/iros-dev-20261212/"


def locate(manifest):
    require(manifest["release_id"] == 479398782, "wrong release")
    paths = {}
    for pack in manifest["parts"]:
        name = pack["name"]
        require(re.fullmatch(r"door-D00[456]-(?:data|model|trace)-[0-9]{3}\.zip", name), "invalid asset")
        require(0 < pack["size"] <= 110*1024*1024 and pack["state"] == "uploaded", "size or state")
        require(re.fullmatch("sha256:[0-9a-f]{64}", pack["digest"]), "asset digest")
        for key, meta in pack["inputs"].items():
            require(key not in paths and ".." not in PurePosixPath(key).parts and
                    re.fullmatch(r"iros-d00[456]-20261212/jobs/[a-zA-Z0-9_./-]+\.(npz|pt|json)", key),
                    "invalid path")
            require(re.fullmatch("[0-9a-f]{64}", meta["sha256"]) and 0 < meta["size"] <= pack["size"],
                    "member digest or size")
            paths[key] = pack, key, meta
    for alias, src in manifest["aliases"].items():
        require(alias not in paths and src in paths and src not in manifest["aliases"], "invalid alias")
        paths[alias] = paths[src]
    require(len(paths) == 6321 and len(manifest["parts"]) == 96, "incomplete supplemental index")
    return paths


def restore(paths, key, out):
    pack, src, meta = paths[key]
    out = Path(out)
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    data = download(dict(url=PREFIX+pack["name"], bytes=pack["size"]))
    require(len(data)==pack["size"] and "sha256:"+hashlib.sha256(data).hexdigest()==pack["digest"],
            "bad downloaded part")
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        require(sorted(z.namelist())==sorted(pack["inputs"]), "part contains unexpected entries")
        require(z.getinfo(src).file_size==meta["size"], "bad member size")
        raw = z.read(src)
    require(hashlib.sha256(raw).hexdigest()==meta["sha256"], "bad member digest")
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("xb") as stream:
        stream.write(raw)
    return meta


if __name__=="__main__":
    paths=locate(json.loads((HERE/"d004-d006-index.json").read_bytes()))
    if sys.argv[1:]==["--check"]:
        print(len(paths), "paths validated")
    elif len(sys.argv)==3:
        print(restore(paths, sys.argv[1], sys.argv[2]))
    else:
        raise SystemExit(__doc__)

