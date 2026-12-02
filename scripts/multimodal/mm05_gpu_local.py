"""Final, once-only native 40-case evaluation and trained GPU-low whole-door handoff."""
from scripts.multimodal.mm05_common import *
from scripts.multimodal.mm05_low import LowPool
from scripts.multimodal.mm05_policy import load_low,precision
from scripts.multimodal.mm04_b_gate import stats
from scripts.multimodal.mm05_handoff import fullcompare


def native_evaluation():
    import sys
    if sys.argv[-1]=="train":
        write(ROOT/"F/GPU-train.json",dict(status="settled",native_handoff="F-GPU-native"))
        return
    if (ROOT/"F/GPU-result.json").exists():return
    precision()
    files={s:ROOT/f"F/GPU/{s}/block2/full.pt" for s in SEEDS}
    scores={}
    pool=LowPool(3)
    try:
        for s,pt in files.items():
            m=load_low(pt,"cuda");base=pt.parent/"native-final"
            for i in range(0,40,3):
                jobs={k:dict(index=j,limit=1500,seed=s+j,split="dev") for k,j in enumerate(range(i,min(40,i+3))) if not (base/f"{j:02d}/result.json").exists()}
                for k,ar,r in pool.episodes(m,jobs,False):
                    path=base/f"{jobs[k]['index']:02d}";path.mkdir(parents=True,exist_ok=True)
                    np.savez_compressed(path/"transitions.npz",**{key:ar[key] for key in ("command","substeps","velocity") if key in ar})
                    write(path/"result.json",r)
            scores[str(s)]=stats(base)
    finally:pool.close()
    # The post-training native comparator A1 is unique and is never replaced inside D.

    fullcompare("GPU","L05-PPO-GPU",files,read(ROOT/"A/A0-initial-parent.json"),read(ROOT/"A/A1-main-low.json"),scores)
    write(ROOT/"F/GPU-result.json",dict(status="complete",native_evaluation=scores,whole_task="A/GPU-handoff.json",
        checkpoints={s:dict(path=str(p),sha256=digest(p)) for s,p in files.items()}))

if __name__=="__main__":native_evaluation()
