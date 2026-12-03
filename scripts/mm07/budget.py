"""Transactional D54 reservations. Crashes keep a bounded, separately reported unknown charge."""
from contextlib import contextmanager
import json
import os
import sqlite3
from scripts.mm07.common import REG, ROOT, now

class Exhausted(Exception):pass

@contextmanager
def db():
    c=sqlite3.connect(ROOT/"ledger/run.sqlite",timeout=60,isolation_level=None)
    c.row_factory=sqlite3.Row
    try:
        c.execute("PRAGMA journal_mode=WAL")
        c.execute("PRAGMA synchronous=FULL")
        c.execute("BEGIN IMMEDIATE")
        yield c
        c.commit()
    except BaseException:
        c.rollback(); raise
    finally:c.close()

def init():
    with db() as c:
        c.execute("CREATE TABLE IF NOT EXISTS limits(role TEXT PRIMARY KEY, released INTEGER, ceiling INTEGER, kind TEXT)")
        c.execute("""CREATE TABLE IF NOT EXISTS attempts(id INTEGER PRIMARY KEY, job TEXT, role TEXT, teacher TEXT,
                  state TEXT, exact INTEGER DEFAULT 0, substeps INTEGER DEFAULT 0, reserved INTEGER DEFAULT 0,
                  unknown INTEGER DEFAULT 0, unknown_substeps INTEGER DEFAULT 0, retained INTEGER DEFAULT 0,
                  pid INTEGER, boot TEXT, at TEXT, note TEXT)""")
        c.execute("CREATE INDEX IF NOT EXISTS by_role ON attempts(role)")
        c.execute("CREATE TABLE IF NOT EXISTS releases(role TEXT, old INTEGER, new INTEGER, evidence TEXT, at TEXT)")
        for k,v in REG["physics_budgets"]["roles"].items():
            c.execute("INSERT OR IGNORE INTO limits VALUES(?,?,?,?)",(k,v["initial_decisions"],v["max_decisions"],"native"))
        v=REG["physics_budgets"]["separate_warp_gpu_calibration"]
        c.execute("INSERT OR IGNORE INTO limits VALUES(?,?,?,?)",("warp_gpu",v["initial_decisions"],v["max_decisions"],"warp"))
        for family,cap in [("oracle-"+f+"-"+str(s),524288) for f in "ABC" for s in REG["seeds"]]+[
            ("perception-"+x,262144) for x in ("E0","E1","E2","E3")]+[("probe",8192),("world_model",131072),("visual_updates_total",917504)]:
            c.execute("INSERT OR IGNORE INTO limits VALUES(?,?,?,?)",(family,cap,cap,"updates"))

def proc_start(pid):
    try:return open(f"/proc/{pid}/stat").read().rsplit(")",1)[1].split()[19]
    except (FileNotFoundError,IndexError,PermissionError):return ""

def sweep():
    with db() as c:
        for a in c.execute("SELECT * FROM attempts WHERE state='running'").fetchall():
            if proc_start(a["pid"])!=a["boot"]:
                kind=c.execute("SELECT kind FROM limits WHERE role=?",(a["role"],)).fetchone()[0]
                c.execute("""UPDATE attempts SET state='interrupted',unknown=unknown+reserved,
                         unknown_substeps=unknown_substeps+?,reserved=0,note='unclosed reserved window' WHERE id=?""",
                         (0 if kind=="updates" else 10*a["reserved"],a["id"]))

def begin(job,role,teacher=None):
    with db() as c:
        if teacher:
            caps=REG["teacher_attempt_caps"]
            n=c.execute("SELECT count(*) FROM attempts WHERE teacher=?",(teacher,)).fetchone()[0]
            total=c.execute("SELECT count(*) FROM attempts WHERE teacher IS NOT NULL").fetchone()[0]
            if n>=caps[teacher] or total>=caps["total_episode_attempts"]:raise Exhausted("teacher attempt ceiling")
        live=c.execute("SELECT id FROM attempts WHERE job=? AND state='running'",(job,)).fetchone()
        if live:raise RuntimeError(f"Duplicate live transaction {job}")
        pid=os.getpid()
        return c.execute("INSERT INTO attempts(job,role,teacher,state,pid,boot,at) VALUES(?,?,?,'running',?,?,?)",
                         (job,role,teacher,pid,proc_start(pid),now())).lastrowid

def reserve(i,n,done=0,steps=0):
    with db() as c:
        a=c.execute("SELECT * FROM attempts WHERE id=?",(i,)).fetchone()
        if a["state"]!="running" or done>a["reserved"] or steps>10*done:raise RuntimeError("Invalid charge")
        c.execute("UPDATE attempts SET exact=exact+?,substeps=substeps+?,reserved=0 WHERE id=?",(done,steps,i))
        role=a["role"];lim=c.execute("SELECT released,kind FROM limits WHERE role=?",(role,)).fetchone()
        used=c.execute("SELECT COALESCE(sum(exact+unknown+reserved),0) FROM attempts WHERE role=?",(role,)).fetchone()[0]
        room=lim["released"]-used
        # Each released physical decision reserves ten substeps globally. Summed role bounds imply the global bound.
        grant=min(n,max(0,room))
        c.execute("UPDATE attempts SET reserved=? WHERE id=?",(grant,i))
        return grant

def close(i,done,steps,state,note,retained=False,unknown=0):
    with db() as c:
        a=c.execute("SELECT * FROM attempts WHERE id=?",(i,)).fetchone()
        if a["state"]!="running" or done+unknown>a["reserved"] or steps>10*done:raise RuntimeError("Terminal debit exceeds reservation")
        phys=c.execute("SELECT kind FROM limits WHERE role=?",(a["role"],)).fetchone()[0]!="updates"
        c.execute("""UPDATE attempts SET exact=exact+?,substeps=substeps+?,unknown=unknown+?,unknown_substeps=?,
                  reserved=0,state=?,retained=?,note=? WHERE id=?""",
                  (done,steps,unknown,10*unknown if phys else 0,state,int(retained),note,i))

def release(role,amount,evidence):
    if not evidence.is_file():raise ValueError("Missing admission receipt")
    from scripts.mm07.common import read,digest
    proof=read(evidence)
    if proof.get("release_role")!=role or not proof.get("passed"):raise ValueError("Unqualified release")
    with db() as c:
        old,ceiling=c.execute("SELECT released,ceiling FROM limits WHERE role=?",(role,)).fetchone()
        new=min(amount,ceiling)
        if new>old:
            c.execute("UPDATE limits SET released=? WHERE role=?",(new,role))
            c.execute("INSERT INTO releases VALUES(?,?,?,?,?)",(role,old,new,str(evidence)+":"+digest(evidence),now()))

def report():
    with db() as c:
        rows=c.execute("""SELECT l.role,l.kind,l.released,l.ceiling,count(a.id) attempts,
            coalesce(sum(a.exact),0) exact,coalesce(sum(a.substeps),0) substeps,
            coalesce(sum(a.reserved),0) reserved,coalesce(sum(a.unknown),0) unknown_upper,
            coalesce(sum(a.unknown_substeps),0) unknown_substeps_upper,
            coalesce(sum(case when a.state in ('failed','interrupted','rejected') then a.exact else 0 end),0) failed_known
            FROM limits l LEFT JOIN attempts a ON a.role=l.role GROUP BY l.role""").fetchall()
        return dict(at=now(),roles={a["role"]:dict(a) for a in rows},
            global_released_native_substeps=sum(10*a["released"] for a in rows if a["kind"]=="native"),
            global_released_warp_calibration_substeps=sum(10*a["released"] for a in rows if a["kind"]=="warp"),
            teacher_attempts=dict(c.execute("SELECT teacher,count(*) FROM attempts WHERE teacher IS NOT NULL GROUP BY teacher").fetchall()))
