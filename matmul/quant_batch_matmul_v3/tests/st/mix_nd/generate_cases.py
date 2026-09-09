#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""Generate replayable, scope-constrained QBMM ND Mix TTK suites."""

import argparse
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import secrets

VERSION = 2
F8 = tuple(itertools.product(("float8_e4m3fn", "float8_e5m2"), repeat=2))
H8 = (("hifloat8", "hifloat8"),)
OUT_CODES = {"float16": 1, "bfloat16": 27, "float32": 0}
BATCHES = (
    ((), ()),
    ((1,), (1,)),
    ((3,), (3,)),
    ((1,), (3,)),
    ((3,), (1,)),
    ((2, 1), (1, 3)),
    ((2, 1, 3, 1), (1, 2, 1, 2)),
)
RULES = ("RG01", "RG02", "RG03", "RG04", "RG05", "RG06", "RG07")


def capabilities():
    for sid, mode, out, scales in (
        ("S01", "DEFAULT-C", "bfloat16", ("float32",)),
        ("S02", "DEFAULT-C", "bfloat16", ("bfloat16",)),
        ("S03", "DEFAULT-T", "bfloat16", ("float32", "bfloat16")),
        ("S04", "K-T", "float16", ("float32",)),
        ("S05", "K-C", "float16", ("float32",)),
        ("S06", "K-T", "bfloat16", ("float32", "bfloat16")),
        ("S07", "K-C", "bfloat16", ("float32", "bfloat16")),
    ):
        biases = ("float32", out) if sid == "S03" else (None, "int32", "float32", out)
        for scale, bias in itertools.product(scales, biases):
            yield dict(
                scene=sid,
                category="C2"
                if sid == "S03"
                else ("C1" if sid in ("S01", "S02") else "C4"),
                mode=mode,
                a="int8",
                b="int8",
                out=out,
                scale=scale,
                bias=bias,
            )
    for ids, pairs in (
        (("S12", "S13", "S14", "S15"), F8),
        (("S16", "S17", "S18", "S19"), H8),
    ):
        for sid, mode in zip(ids, ("K-T", "K-C", "T-C", "T-T")):
            for (a, b), out, bias in itertools.product(
                pairs, OUT_CODES, ("float32",) if mode == "T-T" else (None, "float32")
            ):
                yield dict(
                    scene=sid,
                    category="C4" if mode.startswith("K") else "C3",
                    mode=mode,
                    a=a,
                    b=b,
                    out=out,
                    scale="float32",
                    bias=bias,
                )


def dimensions(rng, rule):
    # Samples, not a persistent fixed shape pool. RG05 is only a route-search candidate.
    m, n, k = (rng.randint(2, 8) * 16 for _ in range(3))
    if rule == "RG01":
        m = rng.randint(1, 15)
    elif rule == "RG03":
        m += rng.choice((-1, 1, 3))
        n += rng.choice((-1, 1, 5))
    elif rule == "RG04":
        k += rng.choice((-1, 1, 7))
    elif rule == "RG05":
        # Keep fewer than four M blocks and enough N blocks to exceed core count.
        # Actual AL1 selection must still be verified from compiler artifacts.
        m = rng.randint(2, 8) * 32
        n = rng.randint(384, 512) * 32
        k = rng.randint(1, 4) * 32
    elif rule == "RG06":
        m = rng.randint(8, 16) * 32
        n = rng.randint(8, 16) * 32
        k = rng.randint(8, 24) * 32
    elif rule == "RG07":
        raise ValueError("RG07 requires actual tiling feedback; use --feedback")
    return m, n, k


def materialize(
    cap, seed, index, rule, batch, transpose, bias_layout="shared", shape=None
):
    case_seed = int.from_bytes(
        hashlib.sha256(f"{VERSION}:{seed}:{index}".encode()).digest()[:8], "big"
    )
    rng = random.Random(case_seed)
    m, n, k = shape or dimensions(rng, rule)
    if cap["a"] != "int8" and cap["mode"].startswith("K"):
        m = max(2, m)  # [1] is per-tensor for low-float inputs.
    if cap["mode"].endswith("C"):
        n = max(2, n)
    ba, bb = batch
    rank = max(len(ba), len(bb))
    bc = tuple(
        max(x, y)
        for x, y in zip((1,) * (rank - len(ba)) + ba, (1,) * (rank - len(bb)) + bb)
    )
    ta, tb = transpose
    s1 = (
        None
        if cap["mode"].startswith("DEFAULT")
        else ((m,) if cap["mode"].startswith("K") else (1,))
    )
    bias = (
        None
        if cap["bias"] is None
        else ((math.prod(bc), 1, n) if bias_layout == "batch" else (n,))
    )
    shapes = (
        ba + ((k, m) if ta else (m, k)),
        bb + ((n, k) if tb else (k, n)),
        (n,) if cap["mode"].endswith("C") else (1,),
        None,
        bias,
        s1,
    )
    output = bc + (m, n)
    cid = f"mixnd_{cap['scene']}_{case_seed:016x}_{index:05d}"
    return dict(
        cap,
        case_id=cid,
        seed=case_seed,
        rule=rule,
        batch_a=ba,
        batch_b=bb,
        transpose_a=ta,
        transpose_b=tb,
        bias_layout=bias_layout,
        mnk=(m, n, k),
        input_shapes=shapes,
        output_shape=output,
        expected_routes=["N0", "N1"] if math.prod(bc) == 1 else ["N2"],
        expected_api_level=2,
        expected_kernel_types=[2, 3] if math.prod(bc) == 1 else [2],
        data_pattern=("signed", "zero", "alternating", "nonuniform")[index % 4],
    )


def row(case, api):
    shapes = case["input_shapes"]
    output = case["output_shape"]
    dtypes = (
        case["a"],
        case["b"],
        case["scale"],
        "float32",
        case["bias"] or "int32",
        "float32",
    )
    attrs = {
        "transpose_x1": case["transpose_a"],
        "transpose_x2": case["transpose_b"],
        "dtype": OUT_CODES[case["out"]],
        "group_size": 0,
    }
    common = dict(
        testcase_name=case["case_id"],
        input_data_ranges=repr(
            ((-2, 2), (-2, 2), (0.125, 0.875), (-1, 1), (-2, 2), (0.125, 0.875))
        ),
        precision_tolerances=repr(((0.001, 0.001),)),
        absolute_precision="0.001",
    )
    if api == "kernel":
        common.update(
            op_name="quant_batch_matmul_v3",
            input_shapes=repr(shapes),
            input_ori_shapes=repr(shapes),
            output_shapes=repr((output,)),
            output_ori_shapes=repr((output,)),
            input_dtypes=repr(dtypes),
            output_dtypes=repr((case["out"],)),
            input_formats=repr(("ND",) * 6),
            input_ori_formats=repr(("ND",) * 6),
            output_formats=repr(("ND",)),
            output_ori_formats=repr(("ND",)),
            attributes=repr(attrs),
            is_enabled=1,
        )
    else:
        order = (0, 1, 2, 3, 5, 4)
        common.update(
            api_name="aclnnQuantMatmulV4",
            tensor_view_shapes=repr(tuple(shapes[i] for i in order) + (output,)),
            tensor_dtypes=repr(tuple(dtypes[i] for i in order) + (case["out"],)),
            tensor_formats=repr(("ND",) * 7),
            precision_tolerances=repr(((0.001, 0.001),) * 7),
            absolute_precision=repr((0.001,) * 7),
            attributes=repr(
                {"transposeX1": case["transpose_a"], "transposeX2": case["transpose_b"]}
            ),
            output_tensor_indexes="(6,)",
            output_inplace_indexes="",
            scalar_dtypes="",
            input_data_ranges=repr(
                (
                    (-2, 2),
                    (-2, 2),
                    (0.125, 0.875),
                    (-1, 1),
                    (0.125, 0.875),
                    (-2, 2),
                    (-1, 1),
                )
            ),
        )
    return common


def generate(destination, seed, feedback=None, network=None):
    caps = list(capabilities())
    cases = []

    def add(cap, rule, batch, transpose, **kwargs):
        cases.append(
            materialize(cap, seed, len(cases), rule, batch, transpose, **kwargs)
        )

    # Every legal dtype/scale/bias combination × all four matrix transposes.
    for cap in caps:
        for trans in itertools.product((False, True), repeat=2):
            add(cap, "RG02", BATCHES[0], trans)
    # Explicit scenario × batch/shape-rule supplement; no claim of full Cartesian product.
    for sid in sorted({c["scene"] for c in caps}):
        group = [c for c in caps if c["scene"] == sid]
        for bi, batch in enumerate(BATCHES):
            cap = group[bi % len(group)]
            add(
                cap,
                "RG03" if bi else "RG01",
                batch,
                (bool(bi % 2), bool((bi // 2) % 2)),
            )
        for ri, rule in enumerate(RULES[:6]):
            cap = group[ri % len(group)]
            add(cap, rule, BATCHES[0], (bool(ri % 2), bool((ri // 2) % 2)))
        cap = group[0]
        add(
            cap,
            "BOUNDARY",
            BATCHES[0],
            (True, True),
            shape=(
                2 if cap["a"] != "int8" and cap["mode"].startswith("K") else 1,
                2 if cap["mode"].endswith("C") else 1,
                random.Random(seed + len(cases)).randint(1, 63),
            ),
        )
        for bias_type in sorted({c["bias"] for c in group if c["bias"]}):
            cap = next(c for c in group if c["bias"] == bias_type)
            add(cap, "RG03", BATCHES[2], (True, True), bias_layout="batch")
    # At least 25 extra generalized instances per category, reproducible from master seed.
    rng = random.Random(seed)
    for cat in ("C1", "C2", "C3", "C4"):
        group = [c for c in caps if c["category"] == cat]
        for _ in range(25):
            add(
                rng.choice(group),
                rng.choice(RULES[:6]),
                rng.choice(BATCHES[:5]),
                rng.choice(tuple(itertools.product((False, True), repeat=2))),
            )
    for idx, sid in enumerate(("S04", "S01")):
        cap = next(c for c in caps if c["scene"] == sid and c["bias"] == "int32")
        case = materialize(
            cap,
            seed,
            900000 + idx,
            "REGRESSION",
            BATCHES[0],
            (False, False),
            shape=(1, rng.randint(2, 33), 2048),
        )
        case["data_pattern"] = "int32_cancellation"
        cases.append(case)
    if feedback:
        for parent in json.loads(Path(feedback).read_text(encoding="utf-8")):
            cap = next(
                c
                for c in caps
                if all(
                    c[k] == parent[k]
                    for k in ("scene", "a", "b", "out", "scale", "bias")
                )
            )
            for axis, tile in enumerate(
                (parent["base_m"], parent["base_n"], parent["base_k"])
            ):
                shape = list(parent["mnk"])
                shape[axis] = max(
                    1, int(tile) * rng.randint(1, 3) + rng.choice((-1, 1))
                )
                add(
                    cap,
                    "RG07",
                    (tuple(parent["batch_a"]), tuple(parent["batch_b"])),
                    (parent["transpose_a"], parent["transpose_b"]),
                    shape=shape,
                )
                cases[-1]["parent_case"] = parent["case_id"]
    if network:
        for item in json.loads(Path(network).read_text(encoding="utf-8")):
            if not item.get("provenance"):
                raise ValueError(
                    "Network signatures require model/provenance; synthetic shapes are not network evidence"
                )
            cap = next(
                c
                for c in caps
                if all(
                    c[k] == item[k] for k in ("scene", "a", "b", "out", "scale", "bias")
                )
            )
            add(
                cap,
                "NET01",
                (tuple(item["batch_a"]), tuple(item["batch_b"])),
                (item["transpose_a"], item["transpose_b"]),
                shape=item["mnk"],
            )
            cases[-1]["provenance"] = item["provenance"]
    destination.mkdir(parents=True, exist_ok=True)
    for api in ("kernel", "aclnn"):
        rows = [row(c, api) for c in cases]
        with (destination / f"ttk_{api}_mix_nd.csv").open(
            "w", newline="", encoding="utf-8"
        ) as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    manifest = dict(
        version=VERSION,
        master_seed=seed,
        cases=cases,
        pending=[
            "Actual N0/N1/N2 route evidence",
            "CANN/NPU numerical execution",
            "NET02 full model execution",
        ],
        feedback_supplied=bool(feedback),
        network_supplied=bool(network),
    )
    (destination / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--feedback", type=Path)
    parser.add_argument("--network", type=Path)
    args = parser.parse_args()
    result = generate(
        args.directory,
        args.seed if args.seed is not None else secrets.randbits(64),
        args.feedback,
        args.network,
    )
    print(
        f"Generated {len(result['cases'])} cases per API; seed={result['master_seed']}; execution pending"
    )
