"""Two bounded in-memory transfers. A retry cannot stall every other shard."""
from ship_client import *
from concurrent.futures import ThreadPoolExecutor,as_completed
import threading,random
status_lock=threading.Lock()
def attempt(i):
    marker=wd/f"transfer-progress-{i:04}.json";buf=None
    attempt_count=0;meta=None
    def acquire():
        nonlocal buf
        if buf is None:buf=ssh("stream",i)
        return buf
    while not (wd/"HOLD").exists():
        try:
            if meta is None:
                meta=ssh("stage",i)
                log(f"ready {i} {meta['members']} {meta['bytes']}")
            receipt=ship(meta,acquire)
            buf=None
            save(wd/f"verified-{i:04}.json",receipt)
            final=ssh("apply",i,receipt)
            save(wd/f"applied-{i:04}.json",final)
            save(marker,dict(state="done",at=now(),index=i,retries=attempt_count))
            log(f"done {i} removed {final['removed']} logical bytes {final['logical_bytes_removed']}")
            return True
        except (OSError,subprocess.CalledProcessError,urllib.error.URLError,http.client.HTTPException) as e:
            attempt_count+=1
            code=getattr(e,"code",None);why=getattr(e,"reason",e)
            # Never log authentication headers, redirect URLs or server bodies.
            reason=type(e).__name__+" "+type(why).__name__+" "+str(getattr(why,"winerror",None))
            save(marker,dict(state="retry",at=now(),index=i,reason=reason,code=code,attempt=attempt_count))
            log(f"retry {i} attempt {attempt_count} http={code} cause={reason}")
            if code in (401,404) or attempt_count>=8:return False
            time.sleep(min(90,3*2**attempt_count)+random.random()*3)
    return False
def main():
    guard=(wd/"relay-d54.lock").open("a+b")
    while True:
        try:
            guard.seek(0);msvcrt.locking(guard.fileno(),msvcrt.LK_NBLCK,1);break
        except OSError:time.sleep(4)
    if (wd/"HOLD-all").exists() and (wd/"HOLD-all").read_text().startswith("Switch old serial worker"):
        (wd/"HOLD-all").unlink()
    while not (wd/"HOLD").exists():
        try:
            binding=api(f"{base}/releases/{rid}")
            assert binding["tag_name"]==tag and binding["html_url"]==public.replace("/download/","/tag/").rstrip("/")
            summary=ssh("status")
            completed=set(summary["completed_indices"])
            pending=[i for i in range(summary["total"]) if i not in completed]
            log(f"resume {len(completed)} complete, {len(pending)} pending")
            if not pending:return
            # Bound temporary server staging. Failed groups remain recoverable.
            with ThreadPoolExecutor(max_workers=2) as pool:
                tasks={pool.submit(attempt,i):i for i in pending[:16]}
                for f in as_completed(tasks):
                    try:
                        if not f.result():log("deferred "+str(tasks[f]))
                    except Exception as e:
                        save(wd/f"fault-{tasks[f]:04}.json",dict(at=now(),reason=type(e).__name__))
                        log("retained due to "+type(e).__name__+" "+str(tasks[f]))
            if len(pending)==1 and not (wd/f"applied-{pending[0]:04}.json").exists():time.sleep(120)
        except (OSError,subprocess.CalledProcessError,http.client.HTTPException) as e:
            log("transport check retry "+type(e).__name__);time.sleep(45)
if __name__=="__main__":main()
