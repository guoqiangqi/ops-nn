# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Deterministic public-contract cases; shapes are M,K,N, never tile sizes."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from golden import golden, pack_int4, to_nz, pack_quant_scale


def catalog():
    rows = []

    def add(name, m, k, n, g, **kw):
        rows.append(
            dict(
                name=name,
                m=m,
                k=k,
                n=n,
                group_size=g,
                transpose_x=False,
                transpose_weight=False,
                weight_format="ND",
                bx=[],
                bw=[],
                output="float16",
                offset=True,
                bias=True,
                fused_op_type="",
                **kw,
            )
        )

    # Eight combinations, tails, broadcast, noninteger offsets and quantized epilogue.
    for tx in (False, True):
        for tw in (False, True):
            for fmt in ("ND", "FRACTAL_NZ"):
                for out in ("float16", "int8"):
                    name = f"edge_tx{int(tx)}_tw{int(tw)}_{fmt}_{out}"
                    add(name, 3, 37, 19, 7)
                    rows[-1].update(
                        transpose_x=tx,
                        transpose_weight=tw,
                        weight_format=fmt,
                        output=out,
                        bx=[2, 1],
                        bw=[1, 3],
                        fused_op_type="relu",
                    )
    for g in (
        1,
        2,
        3,
        15,
        16,
        17,
        31,
        32,
        33,
        63,
        64,
        65,
        127,
        128,
        129,
        192,
        255,
        256,
    ):
        add(f"group_{g}", 1, 257, 33, g)
    for i, (m, k, n) in enumerate(
        ((35, 6528, 2048), (35, 2048, 384), (35, 13056, 2048), (35, 2048, 768))
    ):
        add(f"typical_{i}", m, k, n, 192)
    specs = (
        (2048, 128),
        (2048, 256),
        (2048, 512),
        (2048, 2048),
        (2048, 2560),
        (2048, 4096),
        (2560, 512),
        (2560, 1024),
        (2560, 2048),
        (2560, 4096),
        (2560, 4864),
        (2560, 9728),
        (4096, 1024),
        (4096, 2048),
        (4096, 2560),
        (4096, 4096),
        (4096, 12288),
        (4864, 2560),
        (9728, 2560),
        (12288, 4096),
    )
    for i, (k, n) in enumerate(specs):
        add(f"m1_{i}", 1, k, n, 128 if i % 2 else 384)
    add("minimal", 1, 2, 1, 1)
    rows[-1].update(offset=False, bias=False)
    add("max_m", 128, 129, 65, 128)
    add("unequal_batch_rank", 2, 65, 17, 19)
    rows[-1].update(bx=[2, 1, 3], bw=[3])
    add("quant_scalar_negative", 2, 37, 19, 7)
    rows[-1].update(
        output="int8", scalar_quant=True, quant_multiplier=4.0, quant_embedded_offset=-7
    )
    add("quant_scalar_ties_saturation", 1, 2, 8, 1)
    rows[-1].update(
        output="int8",
        scalar_quant=True,
        quant_multiplier=1.0,
        quant_embedded_offset=-1,
        quant_pattern=True,
        offset=False,
        bias=False,
    )
    add("nz_rank_ambiguous_16", 3, 16, 16, 8)
    rows[-1].update(weight_format="FRACTAL_NZ", bx=[], bw=[1, 1], dynamic_m_only=True)
    return rows


def generate(case, root, seed=20260923):
    # Per-case seed stays fixed when filtering or reordering the catalog.
    seed += int.from_bytes(hashlib.sha256(case["name"].encode()).digest()[:4], "little")
    rng = np.random.default_rng(seed)
    m, k, n, g = (case[x] for x in ("m", "k", "n", "group_size"))
    x = rng.uniform(-0.5, 0.5, tuple(case["bx"]) + (m, k)).astype(np.float16)
    w = rng.integers(-8, 8, tuple(case["bw"]) + (k, n), dtype=np.int8)
    p = (k + g - 1) // g
    s = rng.uniform(0.01, 0.1, (p, n)).astype(np.float32)
    o = rng.uniform(-1, 1, (p, n)).astype(np.float32) if case["offset"] else None
    if case.get("quant_pattern"):
        # Exact FP16 dot products become [...,-1.5,-.5,.5,1.5,...] after packed -1.
        # Ties round to even; endpoints independently check both saturation signs.
        x = np.array([[1.0, 0.0]], np.float16)
        w = np.zeros((k, n), np.int8)
        w[0] = 1
        s = np.ones((p, n), np.float32)
        s[0] = np.array([-200.0, -2.5, -0.5, 0.5, 1.5, 2.5, 127.5, 200.0], np.float32)
    if case["transpose_x"]:
        x = x.swapaxes(-1, -2).copy()
    if case["transpose_weight"]:
        w = w.swapaxes(-1, -2).copy()
        s = s.T.copy()
        if o is not None:
            o = o.T.copy()
    b = rng.uniform(-0.25, 0.25, (n,)).astype(np.float16) if case["bias"] else None
    qs = (
        pack_quant_scale(
            np.full(
                (1,) if case.get("scalar_quant") else (1, n),
                case.get("quant_multiplier", 2),
                np.float32,
            ),
            case.get("quant_embedded_offset", 1),
        )
        if case["output"] == "int8"
        else None
    )
    qo = None  # UINT64 quant_scale already encodes output offset
    y = golden(
        x,
        w,
        s,
        g,
        o,
        b,
        qs,
        qo,
        case["transpose_x"],
        case["transpose_weight"],
        case["fused_op_type"],
    )
    root = Path(root) / case["name"]
    root.mkdir(parents=True, exist_ok=True)
    physical = to_nz(w) if case["weight_format"] == "FRACTAL_NZ" else w
    values = dict(
        x=x,
        weight=pack_int4(physical),
        antiquant_scale=s,
        antiquant_offset=o,
        quant_scale=qs,
        quant_offset=qo,
        bias=b,
        y=y,
    )
    manifest = dict(
        case,
        inputs={},
        output_shape=list(y.shape),
        comparison=dict(rtol=0.001, atol=1e-8, max_bad_fraction=0.001),
        quantization="low32 & 0xffffe000; signed9 packed offset bits37:45; FP32 multiply/add; RINT+saturate",
    )
    for name, value in values.items():
        if value is None:
            manifest["inputs"][name] = None
            continue
        value = np.ascontiguousarray(value)
        path = root / (name + ".bin")
        value.tofile(path)
        manifest["inputs"][name] = dict(
            file=path.name,
            dtype=str(value.dtype),
            shape=list(value.shape),
            bytes=path.stat().st_size,
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        )
    manifest["inputs"]["weight"].update(
        dtype="int4",
        shape=list(w.shape),
        storage_shape=list(physical.shape),
        format=case["weight_format"],
    )
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--suite", choices=("smoke", "all", "performance"), default="smoke")
    ap.add_argument("--case", action="append")
    args = ap.parse_args()
    cases = catalog()
    if args.case:
        cases = [c for c in cases if c["name"] in args.case]
    elif args.suite == "smoke":
        cases = [c for c in cases if not c["name"].startswith(("typical_", "m1_"))]
    elif args.suite == "performance":
        cases = [c for c in cases if c["name"].startswith(("typical_", "m1_"))]
    if not cases:
        ap.error("no matching cases")
    for c in cases:
        generate(c, args.output)
        print(c["name"], flush=True)
