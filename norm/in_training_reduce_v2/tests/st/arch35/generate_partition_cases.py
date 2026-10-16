#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Freeze partition-boundary inputs for live CPU/NPU/GPU cross_check.

No output or tolerance is generated. Full-AR inputs can also be replayed against
the preceding binary to verify that partitioning preserves each row's order.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from generate_ndhwc_cases import row


def input_values(n, channels, length, dtype, pattern):
    r = np.arange(length, dtype=np.int64)[None, :, None]
    c = np.arange(channels, dtype=np.int64)[None, None, :]
    batch = np.arange(n, dtype=np.int64)[:, None, None]
    # Exactly represented fractions distinguish adjacent rows and channels.
    values = (((r * 13 + c * 37 + batch * 19) % 257) - 128).astype(np.float32) / 256
    if pattern == "cancel":
        values = np.broadcast_to(
            np.where(r % 2 == 0, 1.0, -1.0), (n, length, channels)
        ).copy()
        values[:, -1, :] += np.arange(1, channels + 1) / 1024
    values = values.astype(dtype)
    if pattern in {"nan", "pos_inf", "mixed_inf", "overflow"}:
        special = {
            "nan": np.nan,
            "pos_inf": np.inf,
            "mixed_inf": np.inf,
            "overflow": np.finfo(np.dtype(dtype)).max,
        }[pattern]
        values[0, 0, 0] = special
        values[-1, -1, -1] = special
        if pattern == "mixed_inf":
            values[0, -1, 0] = -np.inf
    return values


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--group",
        choices=(
            "partition-full-ar",
            "partition-ara",
            "partition-special",
            "partition-split",
            "partition-split56",
        ),
    )
    args = parser.parse_args()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    inputs = out / "partition-inputs"
    inputs.mkdir(exist_ok=True)
    sets = {
        name: []
        for name in (
            "partition-full-ar",
            "partition-ara",
            "partition-special",
            "partition-split",
            "partition-split56",
        )
        if args.group is None or args.group == name
    }
    manifest = []

    def add(phase, fmt, dtype, n, channels, length, pattern="grid"):
        if phase not in sets:
            return
        name = f"partition_{fmt.lower()}_{dtype}_n{n}_c{channels}_r{length}_{pattern}"
        values = input_values(n, channels, length, dtype, pattern)
        if fmt == "NCHW":
            values = values.transpose(0, 2, 1).reshape(n, channels, 1, length)
        elif fmt == "NHWC":
            values = values.reshape(n, 1, length, channels)
        else:
            values = values.reshape(n, 1, 1, length, channels)
        path = inputs / (name + ".npy")
        assert not path.exists(), f"Refusing to overwrite frozen input: {path}"
        np.save(path, np.ascontiguousarray(values), allow_pickle=False)
        case = row(name, values.shape, dtype, fmt)
        case["manual_input_binaries"] = repr((str(path),))
        sets[phase].append(case)
        manifest.append(
            {
                "phase": phase,
                "case": name,
                "path": str(path),
                "pattern": pattern,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )

    full_ar = [
        (4, 256, 196),
        (3, 257, 65),
        (65, 3, 129),
        (1, 65, 1),
        (1, 65, 63),
        (1, 65, 64),
        (1, 65, 65),
        (2, 33, 127),
        (2, 33, 128),
        (2, 33, 129),
        (1, 3, 4095),
        (4, 17, 4097),
    ]
    ara = [
        (1, 2, 1024),
        (1, 3, 1025),
        (1, 7, 1023),
        (1, 7, 1024),
        (1, 7, 1025),
        (1, 8, 1024),
        (1, 9, 1025),
        (1, 15, 1024),
        (1, 16, 1024),
        (1, 17, 1025),
        (1, 127, 1024),
        (1, 128, 1025),
        (1, 129, 1024),
        (1, 257, 1025),
        (1, 16, 65537),
        (1, 7, 131073),
        (3, 65, 4095),
        (65, 7, 1024),
        (1, 16, 3925),
        (1, 16, 3926),
        (1, 16, 7850),
        (1, 16, 7851),
    ]
    # Short-R tails also change to Gather when currentC<=8, even without a
    # smaller Host tile. Explicitly include this independent dispatch boundary.
    ara += [(1, c, r) for c in (129, 136) for r in (64, 65, 1023)]
    for dtype in ("float16", "float32"):
        for n, c, r in full_ar:
            add("partition-full-ar", "NCHW", dtype, n, c, r)
        for fmt in ("NHWC", "NDHWC"):
            for n, c, r in ara:
                add("partition-ara", fmt, dtype, n, c, r)
            for n, c, r in ((32, 7, 1024), (32, 16, 1025), (16, 17, 1024)):
                add("partition-split", fmt, dtype, n, c, r)
            # Companion shapes for the measured 56-AIV platform; retain the
            # 64-core-derived shapes as separate regressions.
            for n, c, r in ((28, 7, 1024), (28, 16, 1025), (14, 17, 1024)):
                add("partition-split56", fmt, dtype, n, c, r)
            for pattern in ("cancel", "nan", "pos_inf", "mixed_inf", "overflow"):
                add("partition-special", fmt, dtype, 2, 17, 1025, pattern)
    for phase, cases in sets.items():
        with (out / (phase + ".csv")).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(cases[0]))
            writer.writeheader()
            writer.writerows(cases)
    manifest_name = (args.group or "partition") + "-input-manifest.json"
    (out / manifest_name).write_text(json.dumps(manifest, indent=2) + "\n")
    print({phase: len(cases) for phase, cases in sets.items()})


if __name__ == "__main__":
    main()
