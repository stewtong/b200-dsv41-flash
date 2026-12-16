"""Exercise the separate ten-row export using synthetic events."""
from pathlib import Path
import copy
import sys
import tempfile
import unittest
from unittest.mock import patch

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root/"reproduce" if (root/"reproduce").is_dir()
                       else root/"benchmarks/single-stream-1214"))
import million1214 as m


class TestMillion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        p = Path(cls.tmp.name)
        cls.core, cls.raw, cls.out, cls.public = [p/k for k in ("core", "raw", "out", "public")]
        info = m.rec.fixture_info("unit", "A0", "full", 101)
        cls.meta, rows = m.rec.capture(cls.core, info, "fixture")
        assert len(rows) == 323
        m.rec.export(cls.core, cls.public)
        m.capture(cls.core, cls.raw, False)
        m.export(cls.core, cls.raw, cls.out)
        cls.sha = m.digest((cls.core/"manifest.json").read_bytes())
        cls.data = m.verify(cls.public, cls.out, cls.sha)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_protect_inputs(self):
        alias = self.core.parent / "alias"
        alias.symlink_to(self.core, target_is_directory=True)
        self.assertRaises(ValueError, m.capture, self.core, alias / "extra", False)
        self.assertRaises(ValueError, m.export, self.core, self.raw, self.raw / "out")
        self.assertRaises(ValueError, m.rec.export, self.core, self.core / "out")
        self.assertFalse((self.core / "extra").exists())
        self.assertFalse((self.raw / "out").exists())
        self.assertFalse((self.core / "out").exists())

    def test_roundtrip(self):
        self.assertEqual(len(self.data["rows"]), 10)
        self.assertRaises(ValueError, m.verify, self.public, self.out, "a"*64)
        self.assertRaises(ValueError, m.capture, self.core, self.raw, True)
        self.assertRaises(ValueError, m.package, dict(self.meta, arm="A1"), self.data)

    def test_unsafe_rows(self):
        for item in [dict(first_line_ok=False), dict(output=127), dict(input=1024032),
                     dict(cached=1), dict(private_field="x"), dict(last_ns=0), dict(repeat=9)]:
            data = copy.deepcopy(self.data)
            data["rows"][0].update(item)
            self.assertRaises(ValueError, m.package, self.meta, data)
        for rows in [self.data["rows"][:-1], self.data["rows"][::-1], self.data["rows"][:1]*10]:
            self.assertRaises(ValueError, m.package, self.meta, dict(self.data, rows=rows))

    def test_wrong_codes(self):
        t = m.schedule(111)[0]
        e = m.rec.simulate(t)
        e["events"][0][2] = "wrong"
        self.assertFalse(m.decode(t, e)["first_line_ok"])

    def test_transport(self):
        t = m.schedule(111)[0]
        def fake(path, body):
            if path == "/tokenize":
                if "messages" in body:
                    return [1001] + list(body["messages"][0]["content"].encode()) + [1002]
                return list(body["prompt"].encode())
            self.assertEqual(len(body["prompt"]), 1024000)
            self.assertEqual((body["prompt"][0], body["prompt"][-1]), (1001, 1002))
            self.assertTrue(body["ignore_eos"])
            self.assertEqual(body["max_tokens"], 128)
            self.assertEqual(body["seed"], t["seed"])
            return []
        with patch.object(m.rec, "post", fake):
            self.assertEqual(m.request(t, "model")["trial"], t["trial"])


if __name__ == "__main__":
    unittest.main()
