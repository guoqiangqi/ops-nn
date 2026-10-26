#!/usr/bin/env python3
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Generate reproducible shape coverage; execute TTK with --pc=1 and binary mode."""

import argparse
import csv
import random
from pathlib import Path

DTYPES = [
    ("float16", "float16"),
    ("bfloat16", "bfloat16"),
    ("float32", "float32"),
    ("float16", "float32"),
    ("bfloat16", "float32"),
]
FIELDS = [
    "testcase_name",
    "op_name",
    "input_shapes",
    "input_dtypes",
    "input_formats",
    "output_shapes",
    "output_dtypes",
    "output_formats",
    "attributes",
    "input_data_ranges",
    "remark",
]


def generate(count):
    rng = random.Random(9234)
    rows = []
    for i in range(count):
        dx, dg = DTYPES[i % len(DTYPES)]
        group = (i // len(DTYPES)) % 4
        x_bytes = 4 if dx == "float32" else 2
        if group == 0:
            # Include the inherited 32B admission and the user's strict 128B boundary.
            r = rng.choice([1, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65])
            a = rng.choice([32768, 32769, 65537, 131073, 262145])
            scenario = "short_r"
        elif group == 1:
            a = rng.choice([1, 2, 3, 7, 8, 9, 16, 28, 31, 32, 33, 63, 64, 65])
            r = rng.choice(
                [
                    65535,
                    65536,
                    65537,
                    131071,
                    131072,
                    131073,
                    262143,
                    262144,
                    262147,
                    524287,
                    524288,
                    524291,
                    1048576,
                    1048579,
                    2097153,
                ]
            )
            a = min(a, max(1, 8 * 1024 * 1024 // r))
            scenario = "large_r"
        elif group == 2:
            a = rng.choice(
                [
                    0,
                    1,
                    2,
                    7,
                    8,
                    9,
                    31,
                    32,
                    33,
                    63,
                    64,
                    65,
                    8191,
                    8192,
                    8193,
                    65537,
                    1000001,
                ]
            )
            r = 0 if a else rng.choice([0, 1, 7, 16, 128, 8192])
            scenario = "empty"
        else:
            a = rng.choice([1, 3, 7, 31, 32, 33, 63, 64, 65, 511, 1024, 32768, 32769])
            r = rng.choice(
                [
                    1,
                    7,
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
                    255,
                    256,
                    257,
                    1023,
                    1024,
                    1025,
                    8191,
                    8192,
                    8193,
                    20000,
                ]
            )
            a = min(a, max(1, 4 * 1024 * 1024 // r))
            scenario = "fallback"
        epsilon = [0.0, 1e-6, 1e-5, 0.01][(i // 20) % 4]
        value_range = [
            ((-2, 2), (-2, 2)),
            ((0, 0), (-1, 1)),
            ((-10, 10), (1, 1)),
            ((0.01, 1), (-2, 2)),
            ((-100, 100), (0, 0)),
        ][(i // 80) % 5]
        # Vary leading rank and gamma rank while preserving the same flattened A/R.
        if i % 3 == 0:
            x_shape, g_shape, rstd_shape = (a, 1, r), (1, r), (a, 1, 1)
        elif i % 3 == 1:
            x_shape, g_shape, rstd_shape = (1, a, r), (r,), (1, a, 1)
        else:
            x_shape, g_shape, rstd_shape = (a, r), (r,), (a, 1)
        rows.append(
            {
                "testcase_name": f"rmst_gen_{i:04d}_{scenario}_{dx}_{dg}",
                "op_name": "rms_norm",
                "input_shapes": repr((x_shape, g_shape)),
                "input_dtypes": repr((dx, dg)),
                "input_formats": repr(("ND", "ND")),
                "output_shapes": repr((x_shape, rstd_shape)),
                "output_dtypes": repr((dx, "float32")),
                "output_formats": repr(("ND", "ND")),
                "attributes": repr({"epsilon": epsilon}),
                "input_data_ranges": repr(value_range),
                "remark": f"{scenario}; A={a}; R bytes={r * x_bytes}; gamma rank={len(g_shape)}",
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=4096)
    parser.add_argument("--output", type=Path, required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--numerical-boundaries",
        action="store_true",
        help="Generate a separate finite-value boundary suite, including FP32 square overflow probes.",
    )
    modes.add_argument(
        "--empty-multiloop",
        action="store_true",
        help="Generate 30 empty-reduction cases at platform-specific output-loop boundaries.",
    )
    parser.add_argument("--core-count", type=int, help="Available AIV core count.")
    parser.add_argument(
        "--ub-size-bytes",
        type=int,
        help="Raw UB capacity, before the host's 1024-byte reservation.",
    )
    parser.add_argument("--ub-block-size-bytes", type=int, default=32)
    args = parser.parse_args()
    if args.count <= 0:
        parser.error("--count must be positive")
    if args.empty_multiloop:
        try:
            rows = generate_empty_multiloop(
                args.core_count, args.ub_size_bytes, args.ub_block_size_bytes
            )
        except ValueError as error:
            parser.error(str(error))
    elif args.numerical_boundaries:
        rows = generate_numerical_boundaries()
    else:
        rows = generate(args.count)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def generate_empty_multiloop(core_count, ub_size_bytes, ub_block_size_bytes):
    """Cover one, two and three output rounds without changing the generic suite."""
    if (
        core_count is None
        or core_count < 2
        or ub_size_bytes is None
        or ub_size_bytes <= 1024
    ):
        raise ValueError(
            "--empty-multiloop requires --core-count >= 2 and --ub-size-bytes > 1024"
        )
    if ub_block_size_bytes <= 0 or ub_block_size_bytes % 4:
        raise ValueError("--ub-block-size-bytes must be a positive multiple of 4")
    alignment = ub_block_size_bytes // 4
    loop_rows = (ub_size_bytes - 1024) // ub_block_size_bytes * alignment
    if loop_rows <= 8192 or core_count * alignment >= loop_rows:
        raise ValueError(
            "Platform must allow full-core partitions at the selected loop boundaries"
        )
    scenarios = [
        ("single_below_limit", core_count * loop_rows - 1),
        ("single_at_limit", core_count * loop_rows),
        ("first_multiloop", core_count * loop_rows + 1),
        ("two_loops_partial_tail", core_count * (loop_rows + alignment) - 1),
        ("two_loops_exact", 2 * core_count * loop_rows),
        ("three_loops_partial_tail", core_count * (2 * loop_rows + alignment) - 1),
    ]
    if scenarios[-1][1] > 2**63 - 1:
        raise ValueError("Generated shape exceeds the int64 dimension limit")
    rows = []
    for scenario, a in scenarios:
        for dx, dg in DTYPES:
            rows.append(
                {
                    "testcase_name": f"rmst_empty_{scenario}_{dx}_{dg}",
                    "op_name": "rms_norm",
                    "input_shapes": repr(((a, 0), (0,))),
                    "input_dtypes": repr((dx, dg)),
                    "input_formats": repr(("ND", "ND")),
                    "output_shapes": repr(((a, 0), (a, 1))),
                    "output_dtypes": repr((dx, "float32")),
                    "output_formats": repr(("ND", "ND")),
                    "attributes": repr({"epsilon": 1e-6}),
                    "input_data_ranges": repr(((-1, 1), (-1, 1))),
                    "remark": (
                        f"REDUCE_EMPTY key=6000; {scenario}; A={a}; cores={core_count}; "
                        f"raw UB={ub_size_bytes}; UB block={ub_block_size_bytes}; rowsPerLoop={loop_rows}"
                    ),
                }
            )
    return rows


def generate_numerical_boundaries():
    """Diagnostic cases: compare against FP64 truth; do not assume device overflow is correct."""
    limits = {
        "float16": (65504.0, 2.0**-14),
        "bfloat16": (float.fromhex("0x1.fep127"), 2.0**-126),
        "float32": (float.fromhex("0x1.fffffep127"), 2.0**-126),
    }
    rows = []
    for dx, dg in DTYPES:
        maximum, tiny = limits[dx]
        values = [0.0, tiny, maximum, -maximum]
        if dx != "float16":
            values.extend([1e19, 2e19])
        for a, r, route in [
            (1, 1, "full"),
            (32769, 3, "transpose"),
            (1, 262496, "split_r"),
        ]:
            for index, value in enumerate(values):
                rows.append(
                    {
                        "testcase_name": f"rmst_numeric_{dx}_{dg}_{route}_{index}",
                        "op_name": "rms_norm",
                        "input_shapes": repr(((a, r), (r,))),
                        "input_dtypes": repr((dx, dg)),
                        "input_formats": repr(("ND", "ND")),
                        "output_shapes": repr(((a, r), (a, 1))),
                        "output_dtypes": repr((dx, "float32")),
                        "output_formats": repr(("ND", "ND")),
                        "attributes": repr({"epsilon": 1e-6}),
                        "input_data_ranges": repr(((value, value), (1.0, 1.0))),
                        "remark": f"finite numerical boundary; {route}; FP64 golden; overflow failures must be reported",
                    }
                )
    return rows


if __name__ == "__main__":
    main()
