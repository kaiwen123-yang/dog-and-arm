"""Persistent native OBS lane. The learner supplies only a high request in native units."""
from pathlib import Path
import sys
from scripts.multimodal.mm03_c_native import send,receive
from scripts.multimodal.mm05_native import read_snapshot,write_snapshot
from scripts.multimodal.obs_native import World
from scripts.multimodal.obs_budget import native_slot

def main(root):
    inp,out=sys.stdin.buffer,sys.stdout.buffer;sys.stdout=sys.stderr;world=None
    with native_slot(root):
        try:
            while True:
                msg=receive(inp)
                if msg is None:return
                op,*args=msg
                if op=="reset":
                    if world is not None:world.close()
                    job,snapshot,as_start=args;world=World(root,job)
                    ans=world.restore(read_snapshot(snapshot),as_start=as_start) if snapshot else world.observe()
                elif op=="step":ans=world.step(args[0],source="student")
                elif op=="snapshot":write_snapshot(args[0],world.snapshot());ans=True
                elif op=="finish":ans=world.finish(Path(args[0]),truncated=args[1]);world.close();world=None
                else:raise ValueError(op)
                send(out,ans)
        finally:
            if world is not None:world.close()
if __name__=="__main__":main(Path(sys.argv[1]))

