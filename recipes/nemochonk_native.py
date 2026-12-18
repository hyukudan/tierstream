"""Pack NemoChonk routed MXFP4 experts in numeric router order (MTP last)."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path

if __package__:
    from .ds41_native import b17, unpack_b17
else:
    from ds41_native import b17, unpack_b17

MAIN_MOE_LAYERS = (5, 7, 9, 12, 14, 16, 19, 21, 23, 26, 28, 30, 33, 35, 37, 40,
                   42, 44, 47, 49, 51, 53, 56, 58, 60, 63, 65, 67, 70, 72, 74,
                   77, 79, 81, 84, 86)
BLOCKS = tuple(f"layers.{i}" for i in MAIN_MOE_LAYERS) + ("mtp_layers.0",)
N_EXPERTS, TOP_K = 512, 10
H_HIDDEN, L_LATENT = 7168, 1536
UNIT_BYTES = 2 * H_HIDDEN * L_LATENT * 17 // 32
FORMATS = {"planar": "x-nemochonk-mxfp4-e8m0", "b17": "x-nemochonk-mxfp4-b17"}


def open_shard(stack, path):
    f = stack.enter_context(path.open("rb"))
    size = path.stat().st_size
    n = int.from_bytes(f.read(8), "little")
    if not 0 < n <= min(size - 8, 100_000_000):
        raise ValueError(f"invalid header length in {path}")
    return f, json.loads(f.read(n)), 8 + n, size


def resolve(stack, root):
    root = root.resolve()
    index = root / "consolidated.safetensors.index.json"
    if not index.exists():
        index = root / "model.safetensors.index.json"
    mapping = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
    shards, spans, blocks = {}, {}, []
    paths = {}

    def tensor(key, dtype, shape, length):
        name = mapping[key]
        if name not in paths:
            paths[name] = (root / name).resolve()
            if not paths[name].is_relative_to(root):
                raise ValueError(f"invalid shard path for {key}")
        path = paths[name]
        if path not in shards:
            shards[path] = open_shard(stack, path)
            spans[path] = []
        f, header, base, size = shards[path]
        t = header[key]
        lo, hi = t["data_offsets"]
        # Converted checkpoints expose the packed bytes as U8.
        wire_shape = [shape[0], shape[1] // 2] if dtype == "I4" else shape
        valid = ((t["dtype"] == dtype and t["shape"] == shape) or
                 (t["dtype"] == "U8" and t["shape"] == wire_shape))
        if (not valid or
                type(lo) is not int or type(hi) is not int or
                lo < 0 or hi - lo != length or base + hi > size):
            raise ValueError(f"invalid tensor {key}")
        spans[path].append((lo, hi))
        return f, base + lo, length

    for prefix in BLOCKS:
        experts = []
        for i in range(N_EXPERTS):
            matrices = []
            for name, rows, cols in (("w1", H_HIDDEN, L_LATENT), ("w2", L_LATENT, H_HIDDEN)):
                key = f"{prefix}.experts.{i}.{name}.weight"
                matrices.append((tensor(key, "I4", [rows, cols], rows * cols // 2),
                                 tensor(key + "_scale", "F8_E8M0", [rows, cols // 32], rows * cols // 32)))
            experts.append(matrices)
        blocks.append(experts)
    for path, ranges in spans.items():
        ranges.sort()
        if any(a[1] > b[0] for a, b in zip(ranges, ranges[1:])):
            raise ValueError(f"overlapping tensors in {path}")
    return blocks


def read(span):
    f, offset, length = span
    f.seek(offset)
    data = f.read(length)
    if len(data) != length:
        raise ValueError(f"short read in {f.name} at {offset}")
    return data


def verify_block(path, experts, layout):
    with path.open("rb") as packed:
        for i, matrices in enumerate(experts):
            for payload, scales in matrices:
                raw = packed.read(payload[2] + scales[2])
                pair = unpack_b17(raw) if layout == "b17" else (raw[:payload[2]], raw[payload[2]:])
                if pair != (read(payload), read(scales)):
                    raise ValueError(f"verification failed for {path}, expert {i}")
        if packed.read(1):
            raise ValueError(f"trailing bytes in {path}")


def build(root, output, layout="planar", verify=False):
    fmt = FORMATS[layout]
    sources, layers = [], []
    with ExitStack() as stack:
        blocks = resolve(stack, root)
        output.mkdir()
        for slot, experts in enumerate(blocks):
            path = output / f"moe-{slot:02d}.bin"
            with path.open("xb") as packed:
                for matrices in experts:
                    for payload, scales in matrices:
                        codes, exponents = read(payload), read(scales)
                        packed.write(b17(codes, exponents) if layout == "b17" else codes + exponents)
            if verify:
                verify_block(path, experts, layout)
            sources.append(dict(path=path.resolve().as_posix(), align=4096))
            part = dict(name="expert", source=slot, format=fmt, offset=0, stride=UNIT_BYTES, bytes=UNIT_BYTES)
            layers.append(dict(index=slot, kind="moe", n_units=N_EXPERTS, top_k=TOP_K, parts=[part]))
    desc = dict(schema="strix-stream/desc-v1", engine="nemochonk", unit_align=256,
                sources=sources, layers=layers)
    (output / "desc.json").write_text(json.dumps(desc, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--layout", choices=FORMATS, default="planar")
    parser.add_argument("--verify", action="store_true", help="decode and compare every matrix against its source")
    build(**vars(parser.parse_args()))
