#!/usr/bin/env python3
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""Generate deterministic Kernel regressions with FP64 reference data outside the repo."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch


def generate(root):
    root.mkdir(parents=True, exist_ok=True)
    cases = []

    def add(name, x, axes=(-1,), suite="regression"):
        x = np.ascontiguousarray(x)
        t = torch.from_numpy(x)
        ref = (
            (t.double() - torch.mean(t.double(), dim=tuple(axes), keepdim=True))
            .to(t.dtype)
            .numpy()
        )
        np.save(root / (name + "_input.npy"), x)
        np.save(root / (name + "_golden.npy"), ref)
        cases.append(
            (
                suite,
                dict(
                    testcase_name=name,
                    op_name="centralization",
                    input_shapes=repr((x.shape,)),
                    input_dtypes=repr((str(x.dtype),)),
                    input_formats="('ND',)",
                    output_shapes=repr((x.shape,)),
                    output_dtypes=repr((str(x.dtype),)),
                    output_formats="('ND',)",
                    attributes=repr({"axes": list(axes)}),
                    precision_tolerances="((0.0001, 0.0001),)"
                    if x.dtype == np.float32
                    else "((0.001, 0.001),)",
                    absolute_precision="1e-5",
                    is_enabled=True,
                    manual_input_binaries=repr((str(root / (name + "_input.npy")),)),
                    manual_golden_binaries=repr((str(root / (name + "_golden.npy")),)),
                ),
            )
        )

    add("large_finite_overflow", np.full((1, 32768), 2e36, dtype=np.float32))
    add(
        "fast_finite_overflow", np.array([64 * [1e38] + 64 * [-1e38]], dtype=np.float32)
    )
    for n in (1, 3, 7, 63, 64, 65, 8192, 8193, 32768):
        for sign in (1, -1):
            add(
                f"max_{n}_{'pos' if sign == 1 else 'neg'}",
                np.full((1, n), sign * np.finfo(np.float32).max, dtype=np.float32),
            )
    for name, shape, axes in (
        ("contiguous", (2, 128, 4), (1,)),
        ("contiguous_large", (1, 16384, 2), (1,)),
        ("irregular_vector", (8, 2, 16, 4), (0, 2)),
        ("irregular_suffix", (8, 2, 16), (0, 2)),
        ("generic_large", (128, 2, 129), (0, 2)),
        ("large_row_parallel", (64, 8193), (-1,)),
    ):
        add(name + "_overflow", np.full(shape, 2e36, dtype=np.float32), axes)
    for n in (128, 32768):
        for tag, value in (("small", 1e-35), ("subnormal", 1e-40), ("zero", 0.0)):
            add(f"{tag}_{n}", np.full((1, n), value, dtype=np.float32))
        for tag, values in (
            ("posinf", [np.inf]),
            ("neginf", [-np.inf]),
            ("mixedinf", [np.inf, -np.inf]),
            ("nan", [np.nan]),
        ):
            x = np.ones((1, n), dtype=np.float32)
            x[0, : len(values)] = values
            add(f"{tag}_{n}", x)
        add(f"fp16_max_{n}", np.full((1, n), 65504, dtype=np.float16))
    rng = np.random.default_rng(20261016)
    for dtype in (np.float32, np.float16):
        for tag, shape, axes in (
            ("fast", (128, 1024), (-1,)),
            ("large", (4, 32768), (-1,)),
            ("generic", (32, 128, 8), (1,)),
            ("irregular", (16, 4, 32, 8), (0, 2)),
        ):
            add(
                f"perf_{tag}_{np.dtype(dtype).name}",
                rng.uniform(-2, 2, shape).astype(dtype),
                axes,
                "performance",
            )
    for suite in ("regression", "performance"):
        rows = [row for group, row in cases if group == suite]
        with (root / (suite + ".csv")).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(suite, len(rows), "cases")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "output", type=Path, help="Directory for CSV and binary test assets"
    )
    args = parser.parse_args()
    generate(args.output.resolve())
