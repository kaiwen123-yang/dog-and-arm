"""MM09 local SQLite queue. Use one Ledger per process on a local filesystem.

Caller supplies immutable job specs, a worker identity (host boot ID, PID, birth
ticks), verified terminal evidence and remote readback bytes. No expiry, worker
launch, process liveness inference, dataset authorization or network access.
"""
from contextlib import contextmanager
from hashlib import sha256
import json
import re
import sqlite3
from uuid import uuid4


def _json(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":"))


def _check(ok, message):
    if not ok:
        raise ValueError(message)


class Ledger:
    def __init__(self, path, caps):
        _check(caps and all(isinstance(k, str) and k.strip() and type(v) is int and v >= 0
                            for k, v in caps.items()), "invalid caps")
        self.db = sqlite3.connect(path, isolation_level=None, timeout=30)
        try:
            self.db.executescript("""
                PRAGMA foreign_keys=ON;
                CREATE TABLE IF NOT EXISTS pools(
                    name TEXT PRIMARY KEY, cap INTEGER NOT NULL,
                    spent INTEGER DEFAULT 0, held INTEGER DEFAULT 0,
                    CHECK(spent>=0 AND held>=0 AND held<=cap-spent));
                CREATE TABLE IF NOT EXISTS jobs(
                    job TEXT PRIMARY KEY, pool TEXT REFERENCES pools(name),
                    reserve INTEGER, spec TEXT, max_tries INTEGER, state TEXT);
                CREATE TABLE IF NOT EXISTS attempts(
                    token TEXT PRIMARY KEY, job TEXT REFERENCES jobs(job),
                    num INTEGER, owner TEXT, paid INTEGER, UNIQUE(job,num));
                CREATE UNIQUE INDEX IF NOT EXISTS active_job ON attempts(job) WHERE paid IS NULL;
                CREATE TABLE IF NOT EXISTS receipts(
                    token TEXT PRIMARY KEY REFERENCES attempts(token), body BLOB NOT NULL,
                    digest TEXT NOT NULL, confirmed INTEGER DEFAULT 0);
            """)
            with self._write() as db:
                old = dict(db.execute("SELECT name,cap FROM pools"))
                if old:
                    _check(old == caps, "budget definition changed")
                else:
                    db.executemany("INSERT INTO pools(name,cap) VALUES(?,?)", caps.items())
        except BaseException:
            self.db.close()
            raise

    @contextmanager
    def _write(self):
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            yield self.db

    def close(self):
        self.db.close()

    def register(self, job, pool, reserve, spec, max_tries=1):
        """Same registration returns False. Reusing a key for different work fails."""
        _check(isinstance(job, str) and job.strip() and isinstance(pool, str)
               and type(reserve) is int and (reserve > 0 or (pool == "io" and reserve == 0))
               and type(max_tries) is int and max_tries > 0, "invalid job")
        fields = (pool, reserve, _json(spec), max_tries)
        with self._write() as db:
            old = db.execute("SELECT pool,reserve,spec,max_tries FROM jobs WHERE job=?", (job,)).fetchone()
            if old:
                _check(old == fields, "job key conflict")
                return False
            db.execute("INSERT INTO jobs VALUES(?,?,?,?,?,'ready')", (job, *fields))
            return True

    def claim(self, job, owner):
        """Take one ready job and hold its worst-case charge in one transaction."""
        _check(isinstance(owner, str) and owner.strip(), "missing worker identity")
        with self._write() as db:
            row = db.execute("SELECT pool,reserve FROM jobs WHERE job=? AND state='ready'",
                             (job,)).fetchone()
            if not row:
                return None
            pool, amount = row
            if not db.execute("""UPDATE pools SET held=held+?
                                 WHERE name=? AND cap-spent-held>=?""", (amount, pool, amount)).rowcount:
                raise ValueError("insufficient budget")
            token = uuid4().hex
            db.execute("UPDATE jobs SET state='active' WHERE job=?", (job,))
            db.execute("""INSERT INTO attempts(token,job,num,owner)
                          SELECT ?,?,count(*)+1,? FROM attempts WHERE job=?""", (token, job, owner, job))
            spec = json.loads(db.execute("SELECT spec FROM jobs WHERE job=?",(job,)).fetchone()[0])
            if spec.get("aux"):
                pool2, amount2 = spec["aux"]
                _check(amount2 > 0 and db.execute("UPDATE pools SET held=held+? WHERE name=? AND cap-spent-held>=?",
                       (amount2,pool2,amount2)).rowcount, "insufficient second budget")
                db.execute("INSERT INTO aux VALUES(?,?,?,NULL)",(token,pool2,amount2))
            return token

    def settle(self, token, paid, verdict, evidence_sha, secondary=0):
        """A verified retry charges this attempt, then allows a separately billed claim."""
        _check(type(paid) is int and paid >= 0 and verdict in ("done", "failed", "retry")
               and isinstance(evidence_sha, str) and re.fullmatch("[0-9a-f]{64}", evidence_sha),
               "invalid settlement or absent evidence")
        with self._write() as db:
            row = db.execute("""SELECT job,num,owner,paid,pool,reserve,max_tries,spec
                                FROM attempts JOIN jobs USING(job) WHERE token=?""", (token,)).fetchone()
            _check(row, "unknown attempt")
            job, num, owner, previous, pool, reserve, limit, spec = row
            _check(paid <= reserve, "charge exceeds reservation")
            state = ("ready" if num < limit else "failed") if verdict == "retry" else verdict
            body = _json(dict(token=token, job=job, attempt=num, owner=owner, pool=pool,
                              spec_sha=sha256(spec.encode()).hexdigest(), paid=paid, verdict=verdict,
                              evidence_sha=evidence_sha, next_state=state,secondary=secondary)).encode()
            digest = sha256(body).hexdigest()
            if previous is not None:
                _check(db.execute("SELECT digest FROM receipts WHERE token=?", (token,)).fetchone()
                       == (digest,), "inconsistent replay")
                return digest
            db.execute("UPDATE pools SET held=held-?,spent=spent+? WHERE name=?", (reserve, paid, pool))
            if json.loads(spec).get("aux"):
                pool2,amount2=db.execute("SELECT pool,held FROM aux WHERE token=?",(token,)).fetchone()
                _check(0 <= secondary <= amount2,"second pool exceeded")
                db.execute("UPDATE pools SET held=held-?,spent=spent+? WHERE name=?",(amount2,secondary,pool2))
                db.execute("UPDATE aux SET paid=? WHERE token=?",(secondary,token))
            db.execute("UPDATE attempts SET paid=? WHERE token=?", (paid, token))
            db.execute("UPDATE jobs SET state=? WHERE job=?", (state, job))
            # The immutable receipt is itself the publication outbox entry.
            db.execute("INSERT INTO receipts(token,body,digest) VALUES(?,?,?)", (token, body, digest))
            return digest

    def pending(self):
        return self.db.execute("SELECT token,digest,body FROM receipts WHERE confirmed=0 ORDER BY rowid").fetchall()

    def confirm(self, token, digest, readback):
        """Acknowledge only the named receipt and matching remote bytes, idempotently."""
        _check(sha256(readback).hexdigest() == digest, "remote content mismatch")
        with self._write() as db:
            _check(db.execute("UPDATE receipts SET confirmed=1 WHERE token=? AND digest=?",
                              (token, digest)).rowcount, "receipt identity mismatch")

    def active(self):
        return self.db.execute("SELECT job,token,owner FROM attempts WHERE paid IS NULL").fetchall()

    def ready(self):
        return self.db.execute("SELECT job,spec FROM jobs WHERE state='ready' ORDER BY rowid").fetchall()

    def balance(self, pool):
        """Return (cap, spent, held)."""
        return self.db.execute("SELECT cap,spent,held FROM pools WHERE name=?", (pool,)).fetchone()
