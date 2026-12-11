"""Validate receipt-level control provenance. Use an isolated recorder on D54."""
import math
import re


def check(value,message):
    if not value:
        raise ValueError(message)


def sha(value):
    return isinstance(value,str) and re.fullmatch("[0-9a-f]{64}",value) is not None


EVENTS="approach_base settle reach_handle grasp open hold release retreat_arm post_release_hold stow retreat_base final".split()
TASKS=("pull15","pull25","push15","push25")
BOUNDS={"settle_grasp":(2,4),"grasp_release":(4,7),"full":(0,12)}


def rollout(row, cohort, role):
    start,end=BOUNDS[cohort["window"]]
    check(row["role"]==role and row["policy"]==cohort["policies"][role], "wrong policy")
    for k in ("seed","split","scope","window","parent","judge","dataset","actuator","budget","architecture"):
        check(row[k]==cohort[k], "wrong "+k)
    check(row["task"] in TASKS and row["manifest"]==cohort["manifest"],"bad task or freeze")
    for k in ("trace","initial","parent_scene","instruction","audit"):
        check(sha(row[k]),"missing "+k)
    check(type(row["steps"]) is int and row["steps"]>0 and row["inherited"]==start,"wrong entry")
    check(type(row["entry_tick"]) is int and (row["entry_tick"]==0 if not start else row["entry_tick"]>0),"wrong entry tick")
    check(row["observations"]=={"P":"privileged_geometry","O":"estimated","O+":"estimated_body"}[cohort["scope"]],"wrong inputs")
    for k in ("teacher","reference","judge_input","future","reset","truncated","hardware","task_id_bypass"):
        check(row[k] is False, "disallowed input or intervention "+k)
    check(row["evaluated"] is True and row["owner_audited"] is True, "missing independent audit")
    events=row["new_events"]
    check(type(events) is list and events==EVENTS[start:start+len(events)] and len(events)<=end-start,"invalid events")
    passed=(events==EVENTS[start:end] and row["failure"] is None)
    check(row["passed"] is passed and row["full_from_start"] is (passed and start==0),"inconsistent result")
    check(passed or (isinstance(row["failure"],str) and row["failure"].strip()),"missing termination reason")
    check(type(row["force_failure"]) is bool and type(row["safety_failure"]) is bool and
          not (passed and (row["force_failure"] or row["safety_failure"])) and
          not (row["force_failure"] and not row["safety_failure"]), "failure classification")
    return passed


def transition(t):
    """Check the minimal same-tick numeric record. Raw arrays live in referenced shards."""
    check(type(t["done"]) is bool,"bad done flag")
    n=t["substeps"]
    check(type(n) is int and 1<=n<=10 and (n==10 or t["done"] is True),"bad native span")
    check(t["action_dim"] in (9,12,23),"action ABI")
    for k,size in (("commanded",t["action_dim"]),("post_clamp",t["action_dim"]),("low_level",23)):
        check(len(t[k])==size and all(map(math.isfinite,t[k])),k)
    check(len(t["net_force"])==n and all(map(math.isfinite,t["net_force"])),"missing force samples")
    check(len(t["arm_targets"])==n and all(len(q)==6 and all(map(math.isfinite,q)) for q in t["arm_targets"]),"missing substeps")
    check(t["image_tick"] is None or t["image_tick"]<=t["tick"],"future frame")
    check(len(t["owners"])==t["action_dim"] and all(t["owners"]),"ownership")
    check(all(sha(t[k]) for k in ("clocked_observation","instruction","state","next_state","controller","mask","raw_shard")),"identity")
    return max(t["net_force"])
