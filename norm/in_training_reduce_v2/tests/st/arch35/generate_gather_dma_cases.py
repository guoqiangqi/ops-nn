#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Freeze channel-isolation inputs for replicated contiguous Gather DMA."""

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
    parser.add_argument("--boundaries-only", action="store_true")
    args = parser.parse_args()
    out = args.output_dir.resolve()
    phase = "gather-dma-boundary" if args.boundaries_only else "gather-dma"
    inputs = out / "gather-dma-inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    cases = []
    manifest = []
    if args.boundaries_only:
        # Actual 56-AIV/253952B platform: FP32 full-row budget gives rFactor1961.
        for fmt in ("NHWC", "NDHWC"):
            for channels in (9, 16):
                for length in (1960, 1961, 1962, 3922, 3923, 3985, 3986, 3987):
                    name = f"gather_dma_boundary_{fmt.lower()}_float32_c{channels}_r{length}"
                    seed = channels * 10000 + length
                    values = (
                        np.random.default_rng(seed)
                        .normal(size=(1, length, channels))
                        .astype(np.float32)
                    )
                    shape = (
                        (1, 1, length, channels)
                        if fmt == "NHWC"
                        else (1, 1, 1, length, channels)
                    )
                    path = inputs / (name + ".npy")
                    assert not path.exists(), (
                        f"Refusing to overwrite frozen input: {path}"
                    )
                    np.save(path, values.reshape(shape), allow_pickle=False)
                    case = row(name, shape, "float32", fmt)
                    case["manual_input_binaries"] = repr((str(path),))
                    cases.append(case)
                    manifest.append(
                        {
                            "phase": phase,
                            "case": name,
                            "path": str(path),
                            "pattern": "normal",
                            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                        }
                    )
    for fmt in ("NHWC", "NDHWC"):
        if args.boundaries_only:
            break
        for dtype in ("float16", "float32"):
            for batches, channels in ((28, 7), (1, 9), (28, 16)):
                for pattern in ("nan", "mixed_inf", "cancel"):
                    name = f"gather_dma_{fmt.lower()}_{dtype}_n{batches}_c{channels}_{pattern}"
                    values = input_values(batches, channels, 4097, dtype, pattern)
                    shape = (
                        (batches, 1, 4097, channels)
                        if fmt == "NHWC"
                        else (batches, 1, 1, 4097, channels)
                    )
                    path = inputs / (name + ".npy")
                    assert not path.exists(), (
                        f"Refusing to overwrite frozen input: {path}"
                    )
                    np.save(
                        path,
                        np.ascontiguousarray(values.reshape(shape)),
                        allow_pickle=False,
                    )
                    case = row(name, shape, dtype, fmt)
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
