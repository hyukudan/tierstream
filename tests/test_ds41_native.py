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

    def test_layouts(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "input"
            pair = [dict(offset=0, stride=48, bytes=48), dict(offset=384*48, stride=3, bytes=3)]
            def data(i, n):
                return bytes((i + j * 37) % 256 for j in range(n))
            src.write_bytes(b"".join(data(i, n) for n in (48, 3) for i in ds.ORDER))
            for layout, tag in [("planar", "e8m0"), ("b17", "b17")]:
                dst = root / layout
                part, = ds.pack_layer(src, pair, dst, 0, layout)
                self.assertEqual(part["format"], "x-ds41-mxfp4-" + tag)
                self.assertEqual(part["stride"], 51)
                packed = dst.read_bytes()
                for i in range(384):
                    weights, scales = data(i, 48), data(i, 3)
                    unit = packed[i*51:(i+1)*51]
                    if layout == "planar":
                        self.assertEqual(unit, weights + scales)
                    else:
                        for j in range(3):
                            block = unit[j*17:(j+1)*17]
                            self.assertEqual(block[0], scales[j])
                            codes = [x & 15 for x in block[1:]] + [x >> 4 for x in block[1:]]
                            self.assertEqual(codes, [v for x in weights[j*16:(j+1)*16] for v in (x & 15, x >> 4)])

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
        unit = ds.b17(*(bytes(p["bytes"]) for p in pair))
        self.assertEqual((len(unit), len(unit) % 4096), (18800640, 0))
        with self.assertRaises(ValueError):
            ds.parts(h, 123, pos + 122, 0)
        h[key]["data_offsets"][0] -= 1
        with self.assertRaises(ValueError):
            ds.parts(h, 123, pos + 123, 0)
