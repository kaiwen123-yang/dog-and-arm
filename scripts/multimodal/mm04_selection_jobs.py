"""Release registered D reviews at physical block boundaries."""
from scripts.multimodal.mm04_selection import directory, load, METHODS, SEEDS, seal_dependencies


def selection_jobs(root, make):
    for method in METHODS:
        if method=="M-RL-WM" and not (root/"E/admitted.json").exists():continue
        closed=directory(root,method)/"closed.json"
        for block in range(1,9):
            folder=directory(root,method,block)
            if block==1:
                active=SEEDS
            else:
                previous=directory(root,method,block-1)/"review.json"
                if not previous.exists():break
                active=load(previous)["next_seeds"]
                if not active:break
            base=["--method",method,"--block",block]
            actual=[root/f"D/main/{method}/seed{s}/block{block}/actual.json" for s in active]
            ends=[p.with_name("development.json") for p in actual]
            deps=actual+ends
            yield make(f"F-screen-{method}-{block}","mm04_selection",["screen",*base],folder/"screen.json",deps)
            if not (folder/"screen.json").exists():break
            screens=load(folder/"screen.json"); confirms=[]
            for seed in active:
                path=folder/f"confirm{seed}.json"; confirms.append(path)
                ask=screens[str(seed)]["request_reload"]
                yield make(f"F-confirm-{method}-{block}-{seed}","mm04_selection",["confirm",*base,"--seed",seed],
                    path,[folder/"screen.json"],int(ask),int(ask),confirmation_episodes=24 if ask else 0)
            if method=="M-RL-WM" and not (root/"E/closed-main-model.json").exists():
                confirms.append(root/f"E/relative/block{block}.json")
            yield make(f"F-review-{method}-{block}","mm04_selection",["review",*base],folder/"review.json",confirms)
            if not (folder/"review.json").exists():break
        if method=="M-RL-WM" and (root/"E/closed-main-model.json").exists() and not closed.exists():
            last=int(load(root/"E/closed-main-model.json")["block"])
            if last>=1:
                yield make("F-close-WM-pair","mm04_selection",["close-wm"],closed,
                    [directory(root,method,last)/"review.json"])
    _, dependencies=seal_dependencies(root)
    yield make("F-seal-main-matrix","mm04_selection",["seal"],root/"F/final-selection.json",dependencies)
