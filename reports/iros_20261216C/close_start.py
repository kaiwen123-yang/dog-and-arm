"""Supply the import performed by the previous soften.py __main__, preserving frozen dynamics."""
import math,fcntl
import random_close as rc
rc.st.math=math
with (rc.HERE/'closing.lock').open('a')as lock:
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    rc.main()
