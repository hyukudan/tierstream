"""Run with python -m unittest discover -s tests -p test_ds41_native.py."""
import tempfile
import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "recipes"))
import ds41_native as ds


class Native(unittest.TestCase):
    def test_numeric_order_and_ranges(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src, dst = root / "input", root / "packed"
            pair = [dict(offset=0, stride=2, bytes=2), dict(offset=768, stride=1, bytes=1)]
            src.write_bytes(b"".join(i.to_bytes(2, "little") for i in ds.ORDER)
                            + bytes(i % 251 for i in ds.ORDER))
            packed = ds.pack_layer(src, pair, dst, 0)
            self.assertEqual(dst.read_bytes(), b"".join(i.to_bytes(2, "little") + bytes([i % 251])
                                                        for i in range(384)))
            raw, aligned = ds.ranges(pair), ds.ranges(packed, True)
            self.assertEqual((len(raw), len(aligned)), (480, 240))
            for i, (off, length) in enumerate(aligned):
                self.assertEqual(dst.read_bytes()[off:off + length],
                                 b"".join(src.read_bytes()[a:a + n] for a, n in raw[2*i:2*i+2]))
            with self.assertRaises(FileExistsError):
                ds.pack_layer(src, pair, dst, 0)
            src.write_bytes(b"")
            with self.assertRaises(ValueError):
                ds.pack_layer(src, pair, root / "short", 0)
            with self.assertRaises(ValueError):
                ds.read_layer(src, 0)

    def test_tensor_contract(self):
        h = {}
        pos = 0
        for kind, dtype, width in [("scale", "F8_E8M0", 368640), ("weight", "I8", 5898240)]:
            for expert in sorted(range(384), key=str):
                for j, rows in enumerate([2304, 5120, 2304], 1):
                    key = f"layers.0.ffn.experts.{expert}.w{j}.{kind}"
                    h[key] = dict(dtype=dtype, shape=[rows, width // rows], data_offsets=[pos, pos + width])
                    pos += width
        pair = ds.parts(h, 123, pos + 123, 0)
        self.assertEqual([p["bytes"] for p in pair], [17694720, 1105920])
        with self.assertRaises(ValueError):
            ds.parts(h, 123, pos + 122, 0)
        h[key]["data_offsets"][0] -= 1
        with self.assertRaises(ValueError):
            ds.parts(h, 123, pos + 123, 0)
