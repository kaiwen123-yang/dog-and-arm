"""Restore one MM07 deploy checkpoint from either verified receipt format.

This reads public Release data, verifies the actual download and never overwrites.
"""
import hashlib
import io
from http.client import IncompleteRead
import json
import os
from pathlib import Path, PurePosixPath
import re
import sys
import time
import urllib.request
import zipfile

BASE = "https://github.com/kaiwen123-yang/dog-and-arm/releases/download/mm08-recovery-20261210/"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def validate(group, rec):
    name = group["name"]
    require(re.fullmatch(r"mm07-[A-Za-z0-9._-]+\.zip", name), "unexpected asset name")
    require(rec["verified"] is True and rec["name"] == name and rec["url"] == BASE + name,
            "unverified or unexpected release")
    expected = hashlib.sha256(json.dumps(group, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    require(rec["group"] == expected and rec["members"] == len(group["files"]), "wrong source group")
    digest = rec["sha256"]
    require(re.fullmatch("[0-9a-f]{64}", digest) and 0 < rec["bytes"] < 2**31, "invalid metadata")
    require("readback_sha256" in rec or "github_digest" in rec, "missing verification proof")
    if "readback_sha256" in rec:
        require(rec["readback_sha256"] == digest, "wrong readback digest")
    if "github_digest" in rec:
        require(rec["github_digest"] == "sha256:" + digest, "wrong GitHub digest")


def download(rec, chunk_size=8 * 1024 * 1024):
    """Resume at a verified response boundary. Always verify the entire asset afterwards."""
    total = rec["bytes"]
    chunks = []
    for start in range(0, total, chunk_size):
        end = min(start + chunk_size, total) - 1
        length = end - start + 1
        headers = {"User-Agent": "MM08-restore", "Range": f"bytes={start}-{end}"}
        req = urllib.request.Request(rec["url"], headers=headers)
        for i in range(4):
            try:
                with urllib.request.urlopen(req, timeout=60) as stream:
                    if getattr(stream, "status", 200) == 200:
                        require(start == 0, "range ignored after first chunk")
                        return stream.read(total + 1)
                    require(stream.status == 206, "unexpected download status")
                    require(stream.headers.get("Content-Range") == f"bytes {start}-{end}/{total}",
                            "wrong range")
                    part = stream.read(length + 1)
                    if len(part) != length:
                        raise OSError("incomplete range")
                    chunks.append(part)
                    break
            except (OSError, IncompleteRead):
                if i == 3:
                    raise
                time.sleep(2 ** i)
    return b"".join(chunks)


def restore(directory, relative, out):
    if relative.startswith("/") or ".." in PurePosixPath(relative).parts or "\\" in relative:
        raise ValueError("unsafe path")
    directory = Path(directory)
    groups = json.loads((directory / "release-groups.json").read_bytes())
    receipts = json.loads((directory / "release-receipts.json").read_bytes())["receipts"]
    matches = [(i, g, v) for i, g in enumerate(groups) for v in g["files"] if v["path"] == relative]
    require(len(matches) == 1, "missing or ambiguous checkpoint")
    index, group, member = matches[0]
    proof = [r for r in receipts if r["name"] == group["name"]]
    require(len(proof) == 1 and proof[0]["index"] == index, "missing or ambiguous receipt")
    rec = proof[0]
    validate(group, rec)
    out = Path(out)
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    data = download(rec)
    require(len(data) == rec["bytes"] and hashlib.sha256(data).hexdigest() == rec["sha256"],
            "wrong archive length or digest")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        require(sorted(archive.namelist()) == sorted(["manifest.json"] + [v["path"] for v in group["files"]]),
                "unexpected archive contents")
        require(json.loads(archive.read("manifest.json"))["files"] == group["files"], "manifest mismatch")
        require(archive.getinfo(relative).file_size == member["bytes"], "wrong checkpoint length")
        raw = archive.read(relative)
    require(hashlib.sha256(raw).hexdigest() == member["sha256"], "wrong checkpoint digest")
    out.parent.mkdir(exist_ok=True, parents=True)
    with out.open("xb") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    return member


if __name__ == "__main__":
    folder = Path(__file__).resolve().parents[2] / "results/multimodal/mm08_20261210/storage"
    print(restore(folder, sys.argv[1], sys.argv[2]))

