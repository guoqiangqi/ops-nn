#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Validate Unique's scratch reuse and fallback paths on the selected NPU OPP."""

import argparse
import json
from pathlib import Path

import torch
import torch_npu  # noqa: F401


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(20260912)
    cases = [
        ("empty", torch.empty(0)),
        ("scalar", torch.tensor(3.0)),
        ("single_core", torch.randint(-100, 101, (127,)).float()),
        ("multi_unaligned", torch.randint(-10000, 10001, (65539,)).float()),
        ("all_equal", torch.full((65536,), -3.5)),
        ("all_unique_reverse", torch.arange(65535, -1, -1, dtype=torch.float32)),
        ("noncontiguous", torch.randint(-1000, 1001, (257, 129)).float().t()),
        (
            "special",
            torch.tensor(
                [float("nan"), float("inf"), -float("inf"), 0.0, -0.0, 1.0] * 12000
            ),
        ),
    ]
    for dtype in (torch.float16, torch.bfloat16, torch.int32, torch.int64):
        cases.append((str(dtype), torch.randint(-100, 101, (65539,)).to(dtype)))
    records = []
    for name, host in cases:
        x = host.npu()
        for inverse, counts in (
            (False, False),
            (False, True),
            (True, False),
            (True, True),
        ):
            actual = torch.unique(
                x, sorted=True, return_inverse=inverse, return_counts=counts
            )
            expected = torch.unique(
                host, sorted=True, return_inverse=inverse, return_counts=counts
            )
            actual = actual if isinstance(actual, tuple) else (actual,)
            expected = expected if isinstance(expected, tuple) else (expected,)
            assert len(actual) == len(expected)
            for output_index, (value, golden) in enumerate(zip(actual, expected)):
                if name == "special" and inverse and output_index == 1:
                    # Distinct NaNs may occupy different valid positions in the sorted output.
                    indices = value.cpu()
                    values = actual[0].cpu()
                    assert indices.min() >= 0 and indices.max() < values.numel()
                    torch.testing.assert_close(
                        values[indices], host, rtol=0, atol=0, equal_nan=True
                    )
                    if counts:
                        torch.testing.assert_close(
                            torch.bincount(indices.flatten()), actual[2].cpu()
                        )
                else:
                    torch.testing.assert_close(
                        value.cpu(), golden, rtol=0, atol=0, equal_nan=True
                    )
            torch.testing.assert_close(x.cpu(), host, rtol=0, atol=0, equal_nan=True)
            records.append(
                dict(case=name, inverse=inverse, counts=counts, status="PASS")
            )
            print(records[-1], flush=True)
    Path(args.output).write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    main()
