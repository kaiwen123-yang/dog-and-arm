"""Read-only, one explicit project root per invocation. Keep the JSONL ledger private."""
import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import time

SENSITIVE = re.compile(r"(^|[._ -])(id_(rsa|ed25519|ecdsa)|env|ssh|gnupg|aws|gcloud|kube|credentials?|passwords?|passwd|secrets?|tokens?|auth|cookies?|private|api[_-]?key|netrc|npmrc|pypirc|docker|login data|kaggle)([._ -]|$)|\.(pem|p12|pfx|key|kdbx|jks|ppk)$", re.I)
VOLUME = re.compile(r"(\.\d{3,}|\.part\d+(\.rar)?|\.[rz]\d{2,}|[-_.]part[-_.]?\d+.*|\.split.*|\.partial.*|\.tmp)$", re.I)
DATABASE = re.compile(r"\.(sqlite3?|db|mdb|duckdb)(-wal|-shm|-journal)?$|\.(wal|shm)$", re.I)
RUNTIME = re.compile(r"(^|/)(ledger|runs?|episodes?|checkpoints?|data|shards|snapshots?|frozen|weights?|venv|\.venv|components|resources|resume|splits|models?)(/|$)|\.(mjb|np[yz]|pt|pth|ckpt|safetensors|pkl|zst|lock|pid|sock|bin)$", re.I)
VCS = {'.git', '.hg', '.svn'}
REPARSE = getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0x400)

def link(s):
    return stat.S_ISLNK(s.st_mode) or bool(getattr(s, 'st_file_attributes', 0) & REPARSE)

# On Windows lstat and fstat can disagree on ctime. Compare creation time, file ID, size and last write.
def identity(s):
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, (getattr(s, "st_birthtime_ns", s.st_ctime_ns) if os.name == "nt" else s.st_ctime_ns), s.st_nlink

def digest(path, before):
    fd = os.open(path, os.O_RDONLY | getattr(os, 'O_BINARY', 0) | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0))
    with os.fdopen(fd, 'rb') as f:
        if identity(os.fstat(fd)) != identity(before):
            raise OSError('changed before hashing')
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
        if identity(os.fstat(fd)) != identity(before) or identity(path.lstat()) != identity(before):
            raise OSError('changed during hashing')
        return h.hexdigest()

def worktree(path):
    for marker in VCS:
        try:
            (path / marker).lstat()
            return True
        except FileNotFoundError:
            pass
    return False

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', required=True, type=Path, help='one project folder, never a disk or shared parent')
    ap.add_argument('--out', required=True, type=Path, help='new ledger outside the scan root')
    ap.add_argument('--hash', choices=('none', 'small', 'all'), default='none', help='small hashes files up to 8 MiB')
    args = ap.parse_args()
    if link(args.root.lstat()):
        ap.error('root is a link or reparse point')
    root = args.root.resolve(strict=True)
    out = args.out.parent.resolve(strict=True) / args.out.name
    if not root.is_dir() or root == root.parent or root in (Path.home(), Path('/root/autodl-tmp'), Path('/mnt'), Path('/home'), Path('/root')):
        ap.error('select one explicit project subdirectory')
    if SENSITIVE.search(root.name) or root.name.lower() in VCS:
        ap.error('refuse sensitive or version-control metadata root')
    if root == out or root in out.parents:
        ap.error('ledger must be outside the scan root')
    root_stat = root.lstat()
    mounts = set()
    if Path('/proc/self/mountinfo').is_file():
        with open('/proc/self/mountinfo', encoding='utf-8', errors='surrogateescape') as f:
            for line in f:
                mounts.add(re.sub(r'\\([0-7]{3})', lambda m: chr(int(m[1], 8)), line.split()[4]))
    count, sizes = collections.Counter(), collections.Counter()
    is_repo = worktree(root)
    fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, 'w', encoding='utf-8') as log:
        def emit(**row):
            log.write(json.dumps(row, ensure_ascii=True) + '\n')
        emit(kind='header', root=str(root), hashed=args.hash, at_ns=time.time_ns(), worktree=is_repo, inventory_only=True)
        def record(path, category, s=None, **extra):
            count[category] += 1
            size = s.st_size if s and stat.S_ISREG(s.st_mode) else None
            if size is not None:
                sizes[category] += size
            emit(kind='entry', path=path.relative_to(root).as_posix(), category=category, bytes=size,
                 mtime_ns=s.st_mtime_ns if s else None, sha256=extra.pop('sha256', None),
                 protected=is_repo or category != 'regular', worktree=is_repo, **extra)
        def visit(path):
            s = None
            try:
                s = path.lstat()
                if link(s) or s.st_dev != root_stat.st_dev or str(path) in mounts or os.path.ismount(path):
                    return record(path, 'link_or_mount', s)
                if path.name.lower() in VCS:
                    return record(path, 'vcs_metadata', s)
                if SENSITIVE.search(path.name):
                    return record(path, 'sensitive', s)
                if stat.S_ISDIR(s.st_mode):
                    if worktree(path):
                        return record(path, 'nested_worktree', s)
                    with os.scandir(path) as it:
                        for entry in it:
                            visit(Path(entry.path))
                    return
                if not stat.S_ISREG(s.st_mode) or s.st_nlink != 1:
                    return record(path, 'hardlink_or_special', s, links=s.st_nlink)
                rel = path.relative_to(root).as_posix()
                if DATABASE.search(path.name):
                    return record(path, 'live_database', s)
                category = 'volume_or_partial' if VOLUME.search(path.name) else 'runtime' if RUNTIME.search(rel) else 'regular'
                do_hash = args.hash == 'all' or (args.hash == 'small' and s.st_size <= 8 * 2**20)
                record(path, category, s, sha256=digest(path, s) if do_hash else None)
            except (OSError, RecursionError) as exc:
                record(path, 'error', s, error=str(exc))
        with os.scandir(root) as it:
            for entry in it:
                visit(Path(entry.path))
        emit(kind='summary', entries=dict(count), logical_bytes_by_category=dict(sizes), errors=count['error'],
             skipped_directories_not_sized=True, deletion_authorized_by_inventory=False, at_ns=time.time_ns())
    return 2 if count['error'] else 0

if __name__ == '__main__':
    raise SystemExit(main())
