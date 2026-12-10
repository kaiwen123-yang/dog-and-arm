"""python -m unittest discover -s scripts/mm09 -p 'test_ledger.py' -v"""
from contextlib import closing
import multiprocessing as mp
import os
from pathlib import Path
import sqlite3
import tempfile
import unittest

from ledger import Ledger

CAPS = {"train": 10, "confirm": 15}
EVIDENCE = "c" * 64


def compete(path, barrier, output, job):
    with closing(Ledger(path, CAPS)) as q:
        barrier.wait()
        added = q.register(job, "train", 7, {"v": 1})
        try:
            token = q.claim(job, "test-pid-" + str(os.getpid()))
        except ValueError as exc:
            if str(exc) != "insufficient budget":
                raise
            token = None
        output.put((added, token))


class LedgerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "work.db"
        self.q = Ledger(self.path, CAPS)
        self.addCleanup(self.q.close)

    def race(self, jobs):
        ctx = mp.get_context("spawn")
        barrier, output = ctx.Barrier(len(jobs)), ctx.Queue()
        self.addCleanup(output.close)
        workers = [ctx.Process(target=compete, args=(self.path, barrier, output, job)) for job in jobs]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join()
            self.assertEqual(worker.exitcode, 0)
        return [output.get() for _ in workers]

    def test_one_claim_and_no_reclaim_after_worker_exit(self):
        rows = self.race(["A"] * 6)
        self.assertEqual(sum(added for added, _ in rows), 1)
        tokens = [t for _, t in rows if t]
        self.assertEqual(len(tokens), 1)
        self.q.close()
        with closing(Ledger(self.path, CAPS)) as q:
            self.assertEqual(q.active()[0][:2], ("A", tokens[0]))
            self.assertIsNone(q.claim("A", "other"))
            with self.assertRaises(ValueError):
                q.settle(tokens[0], 0, "retry", "")
            self.assertEqual(q.balance("train"), (10, 0, 7))
            self.assertFalse(q.pending())

    def test_pool_race(self):
        rows = self.race(list("ABCDEF"))
        self.assertEqual(sum(bool(t) for _, t in rows), 1)
        self.assertEqual(len(self.q.ready()), 5)
        self.assertEqual(self.q.balance("train"), (10, 0, 7))
        self.assertEqual(self.q.balance("confirm"), (15, 0, 0))

    def test_retry_replay_and_publish(self):
        q = self.q
        q.register("A", "train", 7, {"v": 1}, max_tries=2)
        first = q.claim("A", "w1")
        sha = q.settle(first, 3, "retry", EVIDENCE)
        second = q.claim("A", "w2")
        self.assertNotEqual(first, second)
        self.assertEqual(q.settle(first, 3, "retry", EVIDENCE), sha)
        self.assertEqual(q.balance("train"), (10, 3, 7))
        with self.assertRaises(ValueError):
            q.settle(first, 2, "retry", EVIDENCE)
        with self.assertRaises(ValueError):
            q.settle(second, 8, "done", EVIDENCE)
        q.settle(second, 5, "done", EVIDENCE)
        self.assertIsNone(q.claim("A", "w3"))
        self.assertEqual(q.balance("train"), (10, 8, 0))
        a, b = q.pending()
        with self.assertRaises(ValueError):
            q.confirm(first, b[1], b[2])
        with self.assertRaises(ValueError):
            q.confirm(first, sha, a[2] + b"x")
        self.assertEqual(q.pending(), [a, b])
        for _ in range(2):
            q.confirm(*a)
        q.close()
        with closing(Ledger(self.path, CAPS)) as reopened:
            self.assertEqual(reopened.pending(), [b])
            self.assertEqual(reopened.settle(first, 3, "retry", EVIDENCE), sha)
            self.assertEqual(reopened.pending(), [b])
            self.assertEqual(reopened.balance("train"), (10, 8, 0))

    def test_receipt_error_rolls_back_entire_settlement(self):
        q = self.q
        q.register("A", "train", 7, {})
        token = q.claim("A", "w")
        q.db.execute("""CREATE TRIGGER fault BEFORE INSERT ON receipts
                        BEGIN SELECT RAISE(ABORT, 'injected error'); END""")
        with self.assertRaises(sqlite3.IntegrityError):
            q.settle(token, 3, "done", EVIDENCE)
        self.assertEqual(q.active(), [("A", token, "w")])
        self.assertEqual(q.balance("train"), (10, 0, 7))
        self.assertFalse(q.pending())
        q.db.execute("DROP TRIGGER fault")
        q.settle(token, 3, "done", EVIDENCE)
        self.assertEqual(q.balance("train"), (10, 3, 0))

    def test_locked_definitions_and_retry_cap(self):
        q = self.q
        q.register("A", "train", 7, {})
        with self.assertRaises(ValueError):
            q.register("A", "train", 7, {"v": 2})
        with self.assertRaises(ValueError):
            Ledger(self.path, {"train": 100})
        token = q.claim("A", "w")
        q.settle(token, 0, "retry", EVIDENCE)
        self.assertIsNone(q.claim("A", "w"))
        self.assertFalse(q.ready())
        self.assertFalse(q.active())
        self.assertEqual(q.balance("train"), (10, 0, 0))
