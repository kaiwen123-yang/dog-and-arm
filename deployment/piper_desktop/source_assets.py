"""Verify historical u1 assets or extract the two successful nominal runs by member."""

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
import zipfile


EVIDENCE = Path(__file__).resolve().parent / "evidence"
NOMINAL_ROOT = Path("results/raw_large/b0/recovery_b_stance_u1_native_r1")


def digest_stream(stream, output=None):
    digest = hashlib.sha256()
    size = 0
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        size += len(block)
        digest.update(block)
        if output is not None:
            output.write(block)
    return size, digest.hexdigest()


def check(stream, row, output=None):
    if digest_stream(stream, output) != (row["bytes"], row["sha256"]):
        raise ValueError(f"Size or SHA-256 mismatch for {row.get('path', row.get('original'))}")


def verify_source(root):
    records = json.loads((EVIDENCE / "source_inventory.json").read_bytes())["files"]
    for row in records:
        with (root / row["path"]).open("rb") as src:
            check(src, row)
    return len(records)


def install_verified(src, target, row):
    if target is None:
        check(src, row)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        with temporary.open("wb") as staged:
            check(src, row, staged)
        # Installing by link never overwrites a concurrent recovery.
        try:
            os.link(temporary, target)
        except FileExistsError:
            with target.open("rb") as existing:
                check(existing, row)
    finally:
        temporary.unlink()


def read_tar_members(path, members, destination):
    # Uncompressed bytes are streamed through a pipe. No temporary tar is created.
    zstd = shutil.which("zstd")
    if zstd:
        command = [zstd, "-qdc", str(path)]
    else:
        bsdtar = shutil.which("bsdtar") or (shutil.which("tar") if os.name == "nt" else None)
        if bsdtar is None:
            raise RuntimeError("Reading .tar.zst requires zstd or bsdtar")
        command = [bsdtar, "--format", "pax", "-cf", "-", "@" + str(path)]
    pending = members.copy()
    with subprocess.Popen(command, stdout=subprocess.PIPE) as proc:
        try:
            with tarfile.open(fileobj=proc.stdout, mode="r|") as archive:
                for item in archive:
                    row = pending.pop(item.name, None)
                    if row is None:
                        continue
                    if not item.isfile() or item.size != row["bytes"]:
                        raise ValueError(f"Unexpected member type or size for {item.name}")
                    with archive.extractfile(item) as stream:
                        install_verified(stream, destination / row["path"] if destination else None, row)
            while proc.stdout.read(1024 * 1024):
                pass
        finally:
            proc.stdout.close()
        if proc.wait() or pending:
            raise ValueError(f"Archive incomplete: {path}, missing {list(pending)}")


def recover_source(archive_root, destination):
    records = json.loads((EVIDENCE / "source_inventory.json").read_bytes())["files"]
    packs = defaultdict(dict)
    count = 0
    for row in records:
        if "archive" not in row:
            continue
        count += 1
        if destination is not None and (destination / row["path"]).exists():
            with (destination / row["path"]).open("rb") as existing:
                check(existing, row)
            continue
        location = row["archive"]
        packs[location["pack"]][location["member"]] = row
    for relative, members in packs.items():
        path = archive_root / relative
        if path.suffix != ".zip":
            read_tar_members(path, members, destination)
            continue
        with zipfile.ZipFile(path) as archive:
            for name, row in members.items():
                with archive.open(name) as stream:
                    install_verified(stream, destination / row["path"] if destination else None, row)
    return count


def recover_nominal(archive_root, destination):
    evidence = json.loads((EVIDENCE / "source_nominal_trajectories.json").read_bytes())
    for row in evidence["files"]:
        relative = Path(row["original"]).relative_to("/home/kaiwen/research/dog-and-arm-b0-contact")
        relative.relative_to(NOMINAL_ROOT)
        target = destination / relative
        if target.exists():
            with target.open("rb") as existing:
                check(existing, row)
            continue
        with zipfile.ZipFile(archive_root / row["archive"]) as archive:
            with archive.open(row["member"]) as src:
                install_verified(src, target, row)
    return len(evidence["files"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="command", required=True)
    verify = actions.add_parser("verify", help="check all live files against the frozen inventory")
    verify.add_argument("source_root", type=Path)
    source = actions.add_parser("recover-source", help="verify the archived checkpoint, config and both references")
    source.add_argument("archive_root", type=Path)
    source.add_argument("--destination", type=Path, help="also extract the verified files into this directory")
    recover = actions.add_parser("recover-nominal", help="recover the two recorded successful source runs")
    recover.add_argument("archive_root", type=Path, help="root containing 02_第二开发平台历史数据")
    recover.add_argument("destination", type=Path, help="root for the original results/raw_large tree")
    args = parser.parse_args()
    if args.command == "verify":
        count = verify_source(args.source_root)
    elif args.command == "recover-source":
        count = recover_source(args.archive_root, args.destination)
    else:
        count = recover_nominal(args.archive_root, args.destination)
    print(f"{count} files verified")


if __name__ == "__main__":
    main()
