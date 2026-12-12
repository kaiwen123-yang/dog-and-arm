"""Frozen 2 x 2 training comparison. Same four train and same four development roots."""
PANELS = ("reference", "motion", "environment", "mixed")
TASKS = ("pull15", "pull25", "push15", "push25")


def parent_names(panel, split):
    assert panel in PANELS and split in ("train", "dev")
    if split == "dev":
        panel = "mixed"
    if panel == "motion":
        variants = ("nominal", "low_carry", "high_carry")
    else:
        assert panel in ("environment", "mixed")
        profiles = ("reference",) if panel == "environment" else ("reference", "low_carry", "high_carry")
        variants = [f"mix_{load}_{profile}" for load in ("low", "mid", "high") for profile in profiles]
    return [f"domain-{split}-{t}-00-{v}" for t in TASKS for v in variants]
