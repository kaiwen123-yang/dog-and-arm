"""Pause MM03 at a completed work block and resume only on an explicit request."""
import argparse
import fcntl
import hashlib
from pathlib import Path
import subprocess
import time

from scripts.multimodal.mm03_launch import DEFAULT, REPO, alive, enqueue, now, read, review_holds_unit, review_paused, write


def request_review(root, number):
    path = root / "B/review_pause.json"
    if number < 4 or number % 4:
        raise ValueError("Review at a registered four-round work-block boundary")
    with (root / "locks/review_pause.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        current = read(path)
        if current.get("state") in ("requested", "paused"):
            if current["after_round"] != number:
                raise ValueError(f"A review is already scheduled after round {current['after_round']}")
            return current
        if (root / "B/completion.json").exists() or (root / f"B/rounds/r{number:02d}/block.json").exists():
            raise ValueError("This work block has already finished")
        record = dict(schema="mm03-round-review-v1", state="requested",
                      after_round=number, requested_beijing=now(), reason="用户检查本轮成果，等待明确继续")
        write(path, record)
        return record


def pause_at_block(root, number):
    path = root / "B/review_pause.json"
    request = read(path)
    if request.get("state") != "requested" or request["after_round"] != number:
        return False
    with (root / "locks/review_pause.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        current = read(path)
        if current != request:
            return review_paused(root)
        block_path = root / f"B/rounds/r{number:02d}/block.json"
        decision = read(block_path)
        if decision.get("round") != number or not decision.get("matched"):
            raise ValueError("The work-block decision has not been committed")
        evidence = block_path.parent / "review_pause.json"
        record = read(evidence)
        if not record:
            record = dict(current, state="paused", paused_beijing=now(), block=str(block_path),
                          block_progress=decision["progress"], block_sha256=hashlib.sha256(block_path.read_bytes()).hexdigest())
            write(evidence,record)
        if (record.get("requested_beijing")!=current["requested_beijing"]
                or record.get("block_sha256")!=hashlib.sha256(block_path.read_bytes()).hexdigest()):
            raise ValueError("Existing review receipt belongs to another request or decision")
        write(path,record)
        print(now(), f"MM03 paused for review after round {number}", flush=True)
        return True


def restart_round(root):
    """Revisit the verified gate so the original continuation/terminal rule still decides."""
    record = read(root / "B/review_pause.json")
    if record.get("state") == "resumed":
        number = record["after_round"]
        checkpoint = root / f"B/rounds/r{number:02d}/block.json"
        if checkpoint.is_file() and hashlib.sha256(checkpoint.read_bytes()).hexdigest() == record.get("block_sha256"):
            return number
    return 1


def resume_review(root, number):
    path = root / "B/review_pause.json"
    with (root / "locks/review_pause.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        current = read(path)
        if current.get("after_round") != number or current.get("state") not in ("paused", "resumed"):
            raise ValueError("No matching completed review pause")
        if current["state"] == "paused":
            if read(root / "status/B.json").get("state") != "paused":
                raise ValueError("The training worker is still finishing its pause")
            if review_holds_unit(root,"inference"):
                while any(alive(read(root/"status"/(name+".json"))) for name in ("B","inference","supervisor")):
                    time.sleep(.3)
            write(path, dict(current, state="resumed", resumed_beijing=now()))
        if alive(read(root/"status/supervisor.json")) and not alive(read(root/"status/B.json")):
            enqueue(root,"B")
            if not alive(read(root/"status/inference.json")):
                enqueue(root,"inference")
    subprocess.run(["bash", str(REPO / "scripts/multimodal/mm03_session.sh"), str(root)], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("request", "resume"))
    parser.add_argument("--root", type=Path, default=DEFAULT)
    parser.add_argument("--round", type=int, required=True)
    args = parser.parse_args()
    if args.action == "request":
        print(request_review(args.root, args.round))
    else:
        resume_review(args.root, args.round)
