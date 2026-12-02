"""Share the optimization periods of native B learners independently of their resident worlds."""
from contextlib import contextmanager
import fcntl
import time
from scripts.multimodal.mm05_common import ROOT

@contextmanager
def native_low_update():
    folder=ROOT/"F/gpu-slots";folder.mkdir(parents=True,exist_ok=True)
    with (folder/"native-low-optimizer.lock").open("a") as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        try:yield
        finally:fcntl.flock(handle,fcntl.LOCK_UN)
