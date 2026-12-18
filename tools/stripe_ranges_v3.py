"""Materialize stripe-v2 replicas of packed MoE banks with ts-stripe."""
import argparse
from fractions import Fraction
import json
from pathlib import Path
import subprocess
import tempfile


def drives(spec):
    dirs, weights = [], []
    for item in spec.split(","):
        directory, weight = item.rsplit(":", 1)
        if len(directory) == 1 and directory.isalpha():
            directory += ":/"
        if not directory or Fraction(weight) <= 0:
            raise ValueError("expected directory:positive_weight")
        dirs.append(Path(directory).resolve())
        weights.append(Fraction(weight))
    if not 1 <= len(dirs) <= 8 or len(set(dirs)) != len(dirs):
        raise ValueError("expected 1..8 distinct locations including the primary")
    return dirs, weights


def credits(weights, excluded):
    active = [i for i in range(len(weights)) if i not in excluded]
    total = sum(weights[i] for i in active)
    credit = [0] * len(weights)
    while True:
        for i in active:
            credit[i] += weights[i]
        best = max(active, key=credit.__getitem__)
        credit[best] -= total
        yield best


def banks(desc, primary, guards):
    """Match descriptor layers to file-local expert intervals, including shared banks."""
    if desc["schema"] != "strix-stream/desc-v1":
        raise ValueError("unsupported descriptor")
    groups = {}
    layers = set()
    for layer in desc["layers"]:
        if layer.get("kind") != "moe":
            continue
        index = layer["index"]
        if index in layers or layer["n_units"] <= 0 or len(layer["parts"]) != 1:
            raise ValueError("expected unique MoE indices and packed single-part experts")
        layers.add(index)
        part = layer["parts"][0]
        source = part.get("source", 0)
        if not 0 <= source < len(desc["sources"]):
            raise ValueError("invalid source")
        width = part["bytes"]
        stride = part.get("stride", width)
        offset = part.get("offset", 0)
        if (stride != width or not 0 < width <= 2**31 or width % 4096 or
                width <= 7 * ((width + 32767) // 32768 * 4096) or offset < 0 or offset % width):
            raise ValueError("stripe-v2 requires whole sector-aligned experts with eight extents")
        groups.setdefault(source, []).append((offset, width, layer["n_units"], index))
    if not groups or guards - layers:
        raise ValueError("missing MoE layers or unknown guard layer")
    seen = set()
    for source, spans in sorted(groups.items()):
        path = Path(desc["sources"][source]["path"])
        path = path if path.is_absolute() else primary / path
        if path.name.casefold() in seen:
            raise ValueError("duplicate source basename")
        seen.add(path.name.casefold())
        cursor = 0
        for offset, width, count, _ in sorted(spans):
            if offset != cursor or width != spans[0][1]:
                raise ValueError("expected contiguous uniform experts per source")
            cursor += width * count
        if cursor != path.stat().st_size:
            raise ValueError(f"descriptor size mismatch for {path}")
        yield path, sorted(spans)


def generate(desc, dirs, weights, guards, excluded, schedule, tool):
    if any(i < 0 or i >= len(dirs) for i in excluded) or len(excluded) == len(dirs):
        raise ValueError("invalid guard exclusion")
    if schedule and (len(schedule) != 8 or any(i < 0 or i >= len(dirs) for i in schedule)):
        raise ValueError("schedule needs eight valid drive indices")
    normal = credits(weights, set())
    guard = credits(weights, excluded)
    sources = list(banks(desc, dirs[0], guards))
    with tempfile.TemporaryDirectory() as tmp:
        ranges = Path(tmp) / "ranges.json"
        for path, spans in sources:
            chunks = [[] for _ in dirs]
            for offset, width, count, index in spans:
                start = offset // width * 8
                for chunk in range(start, start + count * 8):
                    if index in guards:
                        drive = next(guard)
                    else:
                        drive = schedule[chunk % 8] if schedule else next(normal)
                    chunks[drive].append(chunk)
            for i, directory in enumerate(dirs[1:], 1):
                directory.mkdir(parents=True, exist_ok=True)
                ranges.write_text(json.dumps({
                    "schema": "tierstream/stripe-ranges-v3", "primary": path.name,
                    "size": path.stat().st_size, "expert_bytes": spans[0][1], "chunks": chunks[i],
                }), encoding="utf-8")
                subprocess.run([tool, "make", path, ranges, directory], check=True)


def indices(value):
    return [int(i) for i in value.split(",")] if value else []


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--desc", required=True, type=Path)
    parser.add_argument("--drives", required=True, help="primary:weight,secondary:weight,...")
    parser.add_argument("--guard-layers", type=indices, default=[])
    parser.add_argument("--guard-exclude", type=indices, help="zero-based indices, default slowest drive")
    parser.add_argument("--schedule", type=indices, default=[])
    parser.add_argument("--ts-stripe", default="ts-stripe")
    args = parser.parse_args()
    try:
        dirs, weights = drives(args.drives)
        excluded = args.guard_exclude
        if excluded is None:
            excluded = [weights.index(min(weights))] if len(dirs) > 1 else []
        generate(json.loads(args.desc.read_text(encoding="utf-8")), dirs, weights,
                 set(args.guard_layers), set(excluded), args.schedule, args.ts_stripe)
    except (ValueError, KeyError, OSError, subprocess.CalledProcessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
