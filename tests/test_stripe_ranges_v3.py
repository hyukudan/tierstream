import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

TOOL = sys.argv.pop()
SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "stripe_ranges_v3.py"


class StripeTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.dirs = [self.root / str(i) for i in range(3)]
        self.dirs[0].mkdir()
        self.spec = ",".join(f"{d}:{w}" for d, w in zip(self.dirs, (3.5, 5.5, 7)))
        self.desc = self.root / "desc.json"
        sources, layers = [], []
        for i, size in enumerate((32768, 65536)):
            name = f"bank-{i}.bin"
            sources.append(dict(path=name))
            (self.dirs[0] / name).write_bytes(bytes(range(256)) * (size * (4 - i * 2) // 256))
            for j in range(2 - i):
                part = dict(source=i, offset=j * 2 * size, bytes=size, stride=size)
                layers.append(dict(kind="moe", index=len(layers), n_units=2, parts=[part]))
        self.desc.write_text(json.dumps(dict(schema="strix-stream/desc-v1", sources=sources, layers=layers)))

    def invoke(self, *args, valid=True):
        result = subprocess.run([sys.executable, SCRIPT, "--desc", self.desc, "--ts-stripe", TOOL,
                                 "--drives", self.spec, *args], capture_output=True, text=True)
        self.assertEqual(result.returncode == 0, valid, result.stderr)

    def chunks(self, i, bank):
        name = f"bank-{bank}.bin"
        subprocess.run([TOOL, "verify", self.dirs[i], self.dirs[0] / name, "--full"], check=True)
        data = json.loads((self.dirs[i] / (name + ".stripe.json")).read_text())
        self.assertEqual(data["schema"], "tierstream/stripe-v2")
        return {k for start, count, _ in data["runs"] for k in range(start, start + count)}

    def test_weights_and_guard(self):
        self.invoke("--guard-layers", "2", "--guard-exclude", "0,2")
        a, b = self.chunks(1, 0), self.chunks(2, 0)
        self.assertFalse(a & b)
        self.assertEqual((len(a), len(b)), (11, 14))
        self.assertEqual(self.chunks(1, 1), set(range(16)))
        self.assertFalse(self.chunks(2, 1))

    def test_schedule(self):
        self.invoke("--schedule", "2,1,2,0,1,2,1,0", "--guard-layers", "1", "--guard-exclude", "2")
        self.assertEqual(self.chunks(2, 0), {0, 2, 5, 8, 10, 13})

    def test_invalid(self):
        self.invoke("--guard-layers", "7", valid=False)
        self.invoke("--guard-exclude", "0,1,2", valid=False)
        self.invoke("--schedule", "3,3,3,3,3,3,3,3", valid=False)
        self.spec += ",extra:0"
        self.invoke(valid=False)


if __name__ == "__main__":
    unittest.main()
