"""Coordinate the three optimizer/model slots independently of long CPU rollouts."""
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import time


@contextmanager
def heavy(root):
    directory = Path(root) / "F" / "gpu-slots"
    directory.mkdir(parents=True, exist_ok=True)
    while True:
        handle = None
        capacity = directory / "capacity"
        limit = int(capacity.read_text()) if capacity.exists() else 3
        for index in range(limit):
            candidate = (directory / str(index)).open("a+")
            try:
                fcntl.flock(candidate, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                candidate.close()
                continue
            handle = candidate
            break
        if handle is not None:
            break
        time.sleep(.06)
    with handle:
        handle.seek(0)
        handle.truncate()
        handle.write(f"{os.getpid()} {os.environ.get('MM04_JOB_NAME','external')}\n")
        handle.flush()
        yield
