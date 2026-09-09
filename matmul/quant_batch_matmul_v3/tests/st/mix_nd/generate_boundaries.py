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
"""Generate separate host-rejection and adjacent-Cube route cases."""

import argparse
import copy
import csv
import json
from pathlib import Path
from generate_cases import BATCHES, capabilities, materialize, row


def generate(destination, seed):
    caps = list(capabilities())
    negative = []
    neighbors = []
    base = next(c for c in caps if c["scene"] == "S05" and c["bias"] == "int32")

    def reject(label, change):
        case = materialize(
            base, seed, 800000 + len(negative), "NEGATIVE", BATCHES[0], (False, False)
        )
        change(case)
        case["rejection"] = label
        case["expected_routes"] = []
        case["expected_api_level"] = None
        case["expected_kernel_types"] = []
        case["expected_stage"] = "host_validation"
        negative.append(case)

    def shape_input(case, index, value):
        shapes = list(case["input_shapes"])
        shapes[index] = value
        case["input_shapes"] = tuple(shapes)

    def invalid_batch_bias(case, batch, middle):
        # Use a valid 3-D output so the intended bias dimension check is reached.
        for index in (0, 1):
            shape_input(case, index, (1,) + tuple(case["input_shapes"][index]))
        case["batch_a"] = case["batch_b"] = (1,)
        case["output_shape"] = (1,) + tuple(case["output_shape"])
        shape_input(case, 4, (batch, middle, case["mnk"][1]))

    reject(
        "A/B K mismatch", lambda c: shape_input(c, 1, (c["mnk"][2] + 1, c["mnk"][1]))
    )
    reject(
        "channel scale length mismatch", lambda c: shape_input(c, 2, (c["mnk"][1] + 1,))
    )
    reject(
        "INT8 token scale cannot be scalar when M>1", lambda c: shape_input(c, 5, (1,))
    )
    reject("bias N mismatch", lambda c: shape_input(c, 4, (c["mnk"][1] + 1,)))
    reject(
        "bias middle dimension must be one",
        lambda c: invalid_batch_bias(c, 1, 2),
    )
    reject(
        "bias batch must match output batch",
        lambda c: invalid_batch_bias(c, 2, 1),
    )
    reject(
        "offset unsupported for ordinary Mix output",
        lambda c: shape_input(c, 3, (c["mnk"][1],)),
    )
    reject("A/B dtype mismatch", lambda c: c.update(a="hifloat8", b="float8_e4m3fn"))
    reject(
        "low-float INT32 bias unsupported",
        lambda c: c.update(a="float8_e4m3fn", b="float8_e4m3fn"),
    )
    for sid in ("S03", "S15", "S19"):
        cap = next(c for c in caps if c["scene"] == sid)
        for ta, tb in ((False, False), (False, True), (True, False), (True, True)):
            for bias in (None, "int32") if sid == "S03" else (None,):
                adjacent = copy.deepcopy(cap)
                adjacent["bias"] = bias
                case = materialize(
                    adjacent,
                    seed,
                    700000 + len(neighbors),
                    "ADJACENT_CUBE",
                    BATCHES[0],
                    (ta, tb),
                )
                case["expected_routes"] = ["CUBE"]
                case["expected_api_level"] = None
                case["expected_kernel_types"] = []
                case["boundary"] = "X02" if sid == "S03" else "X03"
                neighbors.append(case)
    destination.mkdir(parents=True, exist_ok=True)
    for name, cases in (("negative", negative), ("adjacent_cube", neighbors)):
        rows = [row(c, "kernel") for c in cases]
        with (destination / f"ttk_kernel_mix_nd_{name}.csv").open(
            "w", newline="", encoding="utf-8"
        ) as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        (destination / f"{name}_manifest.json").write_text(
            json.dumps({"master_seed": seed, "cases": cases}, indent=2) + "\n",
            encoding="utf-8",
        )
    return negative, neighbors


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--seed", type=int, required=True)
    a = p.parse_args()
    negative, neighbors = generate(a.directory, a.seed)
    print(
        f"{len(negative)} host rejection cases; {len(neighbors)} adjacent Cube cases; all execution pending"
    )
