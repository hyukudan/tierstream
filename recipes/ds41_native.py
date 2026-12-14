"""Build a Tierstream descriptor for the native lexicographically ordered DS41 shards."""
import argparse
import json
import random
from pathlib import Path

ORDER = sorted(range(384), key=str)
ROUTER_TO_SLOT = {expert: i for i, expert in enumerate(ORDER)}


def parts(header, start, size, layer):
    result = []
    for kind, dtype, width, fmt in (("weight", "I8", 5898240, "MXFP4"),
                                     ("scale", "F8_E8M0", 368640, "x-e8m0")):
        base = None
        for i, expert in enumerate(ORDER):
            for j in range(3):
                key = f"layers.{layer}.ffn.experts.{expert}.w{j + 1}.{kind}"
                t = header[key]
                lo, hi = t["data_offsets"]
                if base is None:
                    base = lo
                rows = 5120 if j == 1 else 2304
                if (t["dtype"] != dtype or t["shape"] != [rows, width // rows]
                        or lo != base + (3 * i + j) * width or lo < 0
                        or hi != lo + width or start + hi > size):
                    raise ValueError(f"unexpected tensor layout at {key}")
        result.append(dict(name=kind, source=layer, format=fmt, offset=start + base,
                           stride=3 * width, bytes=3 * width))
    a, b = sorted(result, key=lambda x: x["offset"])
    if a["offset"] + 384 * a["stride"] > b["offset"]:
        raise ValueError("overlapping scales and weights")
    return result


def read_layer(path, layer):
    with path.open("rb") as f:
        n = int.from_bytes(f.read(8), "little")
        if not 0 < n <= 16 << 20:
            raise ValueError(f"invalid header length in {path}")
        header = json.loads(f.read(n))
    return parts(header, 8 + n, path.stat().st_size, layer)


def ranges(pair, packed=False):
    rng = random.Random(1214)
    return [[p["offset"] + (e if packed else ROUTER_TO_SLOT[e]) * p["stride"], p["bytes"]]
            for _ in range(40) for e in rng.sample(range(384), 6) for p in pair]


def pack_layer(path, pair, dest, layer):
    unit = sum(p["bytes"] for p in pair)
    with path.open("rb") as src, dest.open("xb+") as out:
        for i in range(384):
            for p in pair:
                src.seek(p["offset"] + ROUTER_TO_SLOT[i] * p["stride"])
                data = src.read(p["bytes"])
                if len(data) != p["bytes"]:
                    raise ValueError(f"short source read for expert {i}")
                out.write(data)
        out.seek(0)
        for slot, expert in enumerate(ORDER):
            out.seek(expert * unit)
            for p in pair:
                src.seek(p["offset"] + slot * p["stride"])
                data = src.read(p["bytes"])
                if len(data) != p["bytes"] or data != out.read(p["bytes"]):
                    raise ValueError(f"verification failed for expert {expert}")
    return [dict(name="expert", source=layer, format="x-ds41-mxfp4-e8m0",
                 offset=0, stride=unit, bytes=unit)]


def build(root, output, bench):
    # Check every header before writing any weights. Never overwrite an existing pack.
    inputs = []
    for layer in range(1 if bench else 40):
        path = root / f"model-{layer + 3:05d}-of-00048.safetensors"
        inputs.append((path, read_layer(path, layer)))
    output.mkdir()
    sources, layers = [], []
    for layer, (path, pair) in enumerate(inputs):
        dest = output / f"layer-{layer:02d}.bin"
        packed = pack_layer(path, pair, dest, layer)
        if bench:
            for name, spans in [("native", ranges(pair)), ("aligned", ranges(packed, True))]:
                (output / (name + ".json")).write_text(json.dumps(spans), encoding="utf-8")
            return
        sources.append(dict(path=dest.resolve().as_posix(), align=4096))
        layers.append(dict(index=layer, kind="moe", n_units=384, top_k=6, parts=packed))
    desc = dict(schema="strix-stream/desc-v1", engine="ds41", unit_align=256,
                sources=sources, layers=layers)
    (output / "desc.json").write_text(json.dumps(desc, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--bench", action="store_true", help="pack only layer zero and emit benchmark ranges")
    args = parser.parse_args()
    build(args.root, args.output, args.bench)
