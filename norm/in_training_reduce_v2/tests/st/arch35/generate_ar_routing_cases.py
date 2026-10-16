#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Freeze inputs around the full-AR/sub-R cost boundary; references stay live."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from generate_ndhwc_cases import row
from generate_partition_cases import input_values


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--random-only", action="store_true")
    args = parser.parse_args()
    out = args.output_dir.resolve()
    phase = "ar-routing-random" if args.random_only else "ar-routing"
    out.mkdir(parents=True, exist_ok=True)
    inputs = out / "ar-routing-inputs"
    inputs.mkdir(exist_ok=True)
    cases = []
    manifest = []

    def add(fmt, dtype, channels, length, pattern="grid"):
        name = f"ar_routing_{fmt.lower()}_{dtype}_n1_c{channels}_r{length}_{pattern}"
        if pattern in {"normal", "uniform"}:
            # Same N/R/C/dtype recipe across equivalent format views.
            seed = int.from_bytes(
                hashlib.sha256(
                    f"{dtype}/{channels}/{length}/{pattern}".encode()
                ).digest()[:8],
                "little",
            )
            rng = np.random.default_rng(seed)
            values = (
                rng.normal(size=(1, length, channels))
                if pattern == "normal"
                else rng.uniform(-1, 1, size=(1, length, channels))
            ).astype(dtype)
        else:
            values = input_values(1, channels, length, dtype, pattern)
        if fmt == "NCHW":
            values = values.transpose(0, 2, 1).reshape(1, channels, 1, length)
        elif fmt == "NHWC":
            values = values.reshape(1, 1, length, channels)
        else:
            values = values.reshape(1, 1, 1, length, channels)
        path = inputs / (name + ".npy")
        assert not path.exists(), f"Refusing to overwrite frozen input: {path}"
        np.save(path, np.ascontiguousarray(values), allow_pickle=False)
        case = row(name, values.shape, dtype, fmt)
        case["manual_input_binaries"] = repr((str(path),))
        cases.append(case)
        manifest.append(
            {
                "phase": phase,
                "case": name,
                "path": str(path),
                "pattern": pattern,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )

    for dtype in ("float16", "float32"):
        if args.random_only:
            for length in (16384, 16385, 32768, 32769):
                for pattern in ("normal", "uniform"):
                    for fmt in ("NCHW", "NHWC", "NDHWC"):
                        add(fmt, dtype, 1, length, pattern)
                    for channels in (7, 128):
                        add("NCHW", dtype, channels, length, pattern)
            continue
        for length in (16383, 16384, 16385, 32767, 32768, 32769):
            for fmt in ("NCHW", "NHWC", "NDHWC"):
                add(fmt, dtype, 1, length)
            for channels in (7, 128):
                add("NCHW", dtype, channels, length)
        for fmt in ("NCHW", "NHWC", "NDHWC"):
            for pattern in ("cancel", "nan", "pos_inf", "mixed_inf", "overflow"):
                add(fmt, dtype, 1, 16385, pattern)
    with (out / (phase + ".csv")).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(cases[0]))
        writer.writeheader()
        writer.writerows(cases)
    (out / (phase + "-input-manifest.json")).write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    print({phase: len(cases)})


if __name__ == "__main__":
    main()
