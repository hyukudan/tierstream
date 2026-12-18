"""Synthetic indexed shards, with each expert split across both files."""
from contextlib import ExitStack
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "recipes"))
import nemochonk_native as nc


def test_production_shape():
    assert len(set(nc.BLOCKS)) == 37 and nc.BLOCKS[-1] == "mtp_layers.0"
    assert nc.N_EXPERTS == 512 and nc.TOP_K == 10
    assert nc.UNIT_BYTES == 11_698_176


@pytest.fixture(params=["logical", "packed"])
def shards(tmp_path, monkeypatch, request):
    monkeypatch.setattr(nc, "BLOCKS", ("layers.5", "mtp_layers.0"))
    monkeypatch.setattr(nc, "N_EXPERTS", 32)
    monkeypatch.setattr(nc, "H_HIDDEN", 512)
    monkeypatch.setattr(nc, "L_LATENT", 256)
    monkeypatch.setattr(nc, "UNIT_BYTES", 512 * 256 * 17 // 16)
    mapping, expected = {}, {}
    headers, data = [{}, {}], [bytearray(), bytearray()]
    for layer, prefix in enumerate(nc.BLOCKS):
        for expert in reversed(range(32)):
            raw = bytearray()
            for matrix, (rows, cols) in enumerate(((512, 256), (256, 512))):
                for scale in (0, 1):
                    shard = (expert + scale + matrix) % 2
                    key = f"{prefix}.experts.{expert}.w{matrix + 1}.weight"
                    if scale:
                        key += "_scale"
                    mapping[key] = f"{shard}.safetensors"
                    lo = len(data[shard])
                    length = rows * cols // (32 if scale else 2)
                    seed = layer * 128 + expert * 4 + matrix * 2 + scale
                    value = bytes((seed + j) % 256 for j in range(256)) * (length // 256)
                    raw.extend(value)
                    data[shard].extend(value)
                    headers[shard][key] = dict(dtype="F8_E8M0" if scale else "I4",
                                               shape=[rows, cols // 32 if scale else cols],
                                               data_offsets=[lo, lo + length])
                    if request.param == "packed":
                        headers[shard][key]["dtype"] = "U8"
                        if not scale:
                            headers[shard][key]["shape"][1] //= 2
            expected[layer, expert] = raw
    for i, header in enumerate(headers):
        encoded = json.dumps(header).encode()
        (tmp_path / f"{i}.safetensors").write_bytes(len(encoded).to_bytes(8, "little") + encoded + data[i])
    (tmp_path / "consolidated.safetensors.index.json").write_text(json.dumps(dict(weight_map=mapping)))
    return expected


@pytest.mark.parametrize("layout", ["planar", "b17"])
def test_multishard_roundtrip(tmp_path, shards, layout):
    out = tmp_path / "pack"
    nc.build(tmp_path, out, layout=layout, verify=True)
    desc = json.loads((out / "desc.json").read_text())
    assert len(desc["layers"]) == 2
    for i, layer in enumerate(desc["layers"]):
        part, = layer["parts"]
        assert part["source"] == i and part["format"] == nc.FORMATS[layout]
        assert part["bytes"] == part["stride"] == nc.UNIT_BYTES
        assert layer["top_k"] == 10 and layer["n_units"] == 32
        path = Path(desc["sources"][i]["path"])
        with path.open("rb") as f:
            for j in range(32):
                raw = f.read(nc.UNIT_BYTES)
                if layout == "b17":
                    half = len(raw) // 2
                    raw = b"".join(nc.unpack_b17(raw[:half]) + nc.unpack_b17(raw[half:]))
                assert raw == shards[i, j]
    with path.open("r+b") as f:
        f.write(b"\xff")
    with ExitStack() as stack, pytest.raises(ValueError, match="verification failed"):
        nc.verify_block(path, nc.resolve(stack, tmp_path)[1], layout)


def test_truncated_shard(tmp_path, shards):
    path = tmp_path / "1.safetensors"
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="invalid tensor"):
        nc.build(tmp_path, tmp_path / "pack")
    assert not (tmp_path / "pack").exists()
