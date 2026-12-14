"""Offline regression tests. Run with python -m unittest scripts.mm08.test_recover_release."""
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile
from scripts.mm08 import recover_release as rr


def digest(b):
    return hashlib.sha256(b).hexdigest()


class TestRestore(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root / "out.pt"
        self.sample = b"data"
        self.relative = "L3/E3/deploy-u0130048.pt"
        self.item = dict(path=self.relative, bytes=len(self.sample), sha256=digest(self.sample))
        self.group = dict(name="mm07-L3-test.zip", files=[self.item])
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as arc:
            arc.writestr(self.relative, self.sample)
            arc.writestr("manifest.json", json.dumps(self.group))
        self.raw = buf.getvalue()
        self.rec = dict(index=0, verified=True, name=self.group["name"], members=1, bytes=len(self.raw),
                        url=rr.BASE + self.group["name"], sha256=digest(self.raw),
                        group=digest(json.dumps(self.group, sort_keys=True, separators=(",", ":")).encode()))
        self.rec["github_digest"] = "sha256:" + self.rec["sha256"]

    def fetch(self, data=None, count=1):
        (self.root / "release-groups.json").write_text(json.dumps([self.group]))
        (self.root / "release-receipts.json").write_text(json.dumps({"receipts": [self.rec] * count}))
        with patch.object(rr.urllib.request, "urlopen", return_value=io.BytesIO(self.raw if data is None else data)):
            return rr.restore(self.root, self.relative, self.out)

    def test_github_digest(self):
        self.assertEqual(self.fetch(), self.item)
        self.assertEqual(self.out.read_bytes(), self.sample)

    def test_readback(self):
        self.rec["readback_sha256"] = self.rec["sha256"]
        del self.rec["github_digest"]
        self.assertEqual(self.fetch(), self.item)

    def test_conflicting_proofs(self):
        self.rec["readback_sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            self.fetch()

    def test_no_proof(self):
        self.rec.pop("github_digest")
        with self.assertRaises(ValueError):
            self.fetch()

    def test_wrong_member(self):
        self.item["sha256"] = "3" * 64
        self.rec["group"] = digest(json.dumps(self.group, sort_keys=True, separators=(",", ":")).encode())
        with self.assertRaises(ValueError):
            self.fetch()

    def test_damage(self):
        for raw in (self.raw[:-1], b"X" + self.raw[1:], self.raw + b"X"):
            with self.assertRaises(ValueError):
                self.fetch(raw)
            self.assertFalse(self.out.exists())

    def test_retry_and_join(self):
        def response(raw, spec):
            part = io.BytesIO(raw)
            part.status = 206
            part.headers = {"Content-Range": spec}
            return part
        parts = [response(b"12", "bytes 0-1/3"), TimeoutError(), response(b"3", "bytes 2-2/3")]
        with patch.object(rr.urllib.request, "urlopen", side_effect=parts) as call, patch.object(rr.time, "sleep"):
            self.assertEqual(rr.download(dict(self.rec, bytes=3), chunk_size=2), b"123")
            self.assertEqual([c.args[0].get_header("Range") for c in call.call_args_list],
                             ["bytes=0-1", "bytes=2-2", "bytes=2-2"])

    def test_wrong_range(self):
        part = io.BytesIO(b"12")
        part.status = 206
        part.headers = {"Content-Range": "bytes 1-2/3"}
        with patch.object(rr.urllib.request, "urlopen", return_value=part):
            with self.assertRaises(ValueError):
                rr.download(dict(self.rec, bytes=3), chunk_size=2)

    def test_duplicate(self):
        with self.assertRaises(ValueError):
            self.fetch(count=2)

    def test_wrong_host(self):
        self.rec["url"] = "https://example.org/x"
        with self.assertRaises(ValueError):
            self.fetch()

    def test_no_overwrite(self):
        self.out.write_bytes(b"keep")
        with self.assertRaises(FileExistsError):
            self.fetch()
        self.assertEqual(self.out.read_bytes(), b"keep")

    def test_unsafe_path(self):
        with self.assertRaises(ValueError):
            rr.restore(self.root, "../test", self.out)


if __name__ == "__main__":
    unittest.main()
