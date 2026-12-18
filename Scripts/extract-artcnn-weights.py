#!/usr/bin/env python3
"""Extracts FP16 weights from Artoriuz/ArtCNN ONNX models (MIT License) into compact
binary blobs under Sources/AetherEngine/Resources/ArtCNN/.

    python3 -I Scripts/extract-artcnn-weights.py <dir-containing-ArtCNN_C4F*.onnx>

Binary format ("ACNN" v1, little-endian):
    [0..4)   ASCII "ACNN"
    [4..8)   uint32 version = 1
    [8..12)  uint32 filters (16 or 32)
    [12..16) uint32 layerCount = 7
    Followed by 7 layers (0..6):
      weights: [co, ci, 3, 3] IEEE-754 float16
      bias:    [co]           IEEE-754 float16
    Layer shapes: (1->F), (F->F) x5, (F->4).
"""
import os
import struct
import sys
import numpy as np

OUT_DIR = os.path.join(
    os.path.dirname(__file__), "..", "Sources", "AetherEngine", "Resources", "ArtCNN"
)

MODELS = [
    ("ArtCNN_C4F16.onnx", "ArtCNN_C4F16.bin", 16),
    ("ArtCNN_C4F16_DS.onnx", "ArtCNN_C4F16_DS.bin", 16),
    ("ArtCNN_C4F16_DN.onnx", "ArtCNN_C4F16_DN.bin", 16),
    ("ArtCNN_C4F32.onnx", "ArtCNN_C4F32.bin", 32),
    ("ArtCNN_C4F32_DS.onnx", "ArtCNN_C4F32_DS.bin", 32),
    ("ArtCNN_C4F32_DN.onnx", "ArtCNN_C4F32_DN.bin", 32),
]

LICENSE_TEXT = """MIT License

Copyright (c) 2024 Joao Chrisostomo, Kacper Michajłow (Artoriuz/ArtCNN)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""


def read_varint(buf, i):
    val, shift = 0, 0
    while True:
        b = buf[i]
        i += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, i
        shift += 7


def parse_msg(buf):
    i, n = 0, len(buf)
    fields = {}
    while i < n:
        tag, i = read_varint(buf, i)
        fnum, wtype = tag >> 3, tag & 7
        if wtype == 0:
            v, i = read_varint(buf, i)
        elif wtype == 1:
            v = buf[i : i + 8]
            i += 8
        elif wtype == 2:
            l, i = read_varint(buf, i)
            v = buf[i : i + l]
            i += l
        elif wtype == 5:
            v = buf[i : i + 4]
            i += 4
        else:
            raise ValueError(f"Unsupported protobuf wire type {wtype}")
        fields.setdefault(fnum, []).append(v)
    return fields


def parse_tensor(buf):
    f = parse_msg(buf)
    dims = []
    for d in f.get(1, []):
        if isinstance(d, int):
            dims.append(d)
        else:
            j = 0
            while j < len(d):
                v, j = read_varint(d, j)
                dims.append(v)
    dtype = f.get(2, [0])[0]
    name = f.get(8, [b""])[0].decode("utf-8")
    if 9 in f:
        raw = f[9][0]
        if dtype == 1:  # FLOAT32
            arr = np.frombuffer(raw, dtype="<f4").reshape(dims)
        elif dtype == 10:  # FLOAT16
            arr = np.frombuffer(raw, dtype="<f2").reshape(dims).astype("<f4")
        else:
            raise ValueError(f"Unsupported tensor dtype {dtype} for {name}")
    elif 4 in f:
        vals = b"".join(f[4])
        arr = np.frombuffer(vals, dtype="<f4").reshape(dims)
    else:
        raise ValueError(f"No data for tensor {name}")
    return name, arr


def extract_one(src_path, dst_path, filters):
    data = open(src_path, "rb").read()
    model = parse_msg(data)
    graph = parse_msg(model[7][0])
    inits = dict(parse_tensor(ib) for ib in graph.get(5, []))

    convs = []
    for nb in graph.get(1, []):
        nf = parse_msg(nb)
        op = nf.get(4, [b""])[0].decode("utf-8")
        if op == "Conv":
            ins = [x.decode("utf-8") for x in nf.get(1, [])]
            convs.append((inits[ins[1]], inits[ins[2]]))

    expected = [
        ((filters, 1, 3, 3), (filters,)),
        ((filters, filters, 3, 3), (filters,)),
        ((filters, filters, 3, 3), (filters,)),
        ((filters, filters, 3, 3), (filters,)),
        ((filters, filters, 3, 3), (filters,)),
        ((filters, filters, 3, 3), (filters,)),
        ((4, filters, 3, 3), (4,)),
    ]
    assert len(convs) == 7, f"Expected 7 Conv layers in {src_path}, got {len(convs)}"

    out = bytearray(struct.pack("<4sIII", b"ACNN", 1, filters, 7))
    for idx, ((w, b), (ew, eb)) in enumerate(zip(convs, expected)):
        assert w.shape == ew, f"Layer {idx} weight shape {w.shape} != {ew}"
        assert b.shape == eb, f"Layer {idx} bias shape {b.shape} != {eb}"
        w16 = w.astype("<f2")
        b16 = b.astype("<f2")
        assert np.all(np.isfinite(w16)) and np.all(np.isfinite(b16)), f"Non-finite FP16 in layer {idx}"
        out.extend(w16.tobytes())
        out.extend(b16.tobytes())

    open(dst_path, "wb").write(out)
    print(f"wrote {os.path.relpath(dst_path)} ({len(out):,} bytes)")


def main():
    if len(sys.argv) != 2:
        sys.exit(f"usage: {sys.argv[0]} <onnx-dir>")
    src_dir = sys.argv[1]
    os.makedirs(OUT_DIR, exist_ok=True)
    for onnx_name, bin_name, filters in MODELS:
        extract_one(os.path.join(src_dir, onnx_name), os.path.join(OUT_DIR, bin_name), filters)
    open(os.path.join(OUT_DIR, "LICENSE.txt"), "w").write(LICENSE_TEXT)
    print("wrote LICENSE.txt")


if __name__ == "__main__":
    main()
