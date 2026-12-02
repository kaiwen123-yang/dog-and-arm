"""Isolate the Warp ABI from the native 3.3.0 runtime."""
import os
import subprocess
import sys
from scripts.multimodal.mm05_common import *
GPU=ROOT/"F/warp-env/bin/python"


def main(which):
    if which=="compare":
        subprocess.run(["bash",str(REPO/"scripts/multimodal/mm05_warp_setup.sh")],check=True)
        from scripts.multimodal.mm05_warp_pair import prepare
        prepare()
        env=os.environ.copy();env["WARP_CACHE_PATH"]=str(ROOT/"F/warp-cache")
        subprocess.run([str(GPU),"-u","-m",__spec__.name,"pair-worker"],env=env,check=True)
    elif which=="pair-worker":
        from scripts.multimodal.mm05_warp_pair import compare_gpu
        compare_gpu()
    elif which=="train":
        report=read(ROOT/"F/backend-comparison.json")
        if not report["supported"]:
            write(ROOT/"F/GPU-result.json",dict(status="NA",reason=report["reason"],PPO_updates=0,
                student_training_decisions=0,backend_pair_substeps=report["GPU_paid_substeps"],native_local_evaluation="NA"))
            write(ROOT/"F/GPU-train.json",dict(status="NA",reason=report["reason"]))
            return
        subprocess.run([str(GPU),"-u","-m","scripts.multimodal.mm05_gpu_low"],check=True)
        from scripts.multimodal.mm05_gpu_local import native_evaluation
        native_evaluation()


if __name__=="__main__":main(sys.argv[1])
