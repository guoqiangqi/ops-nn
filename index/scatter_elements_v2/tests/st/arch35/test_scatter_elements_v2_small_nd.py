#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Public NPU scatter checks for small updates with independent multidimensional strides.

Run with ASCEND_CUSTOM_OPP_PATH selecting the package under test. Repeated
indices are checked against every permitted writer, not CPU last-writer order.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch_npu  # noqa: F401


def as_numpy(tensor):
    return (
        (tensor.float() if tensor.dtype == torch.bfloat16 else tensor)
        .numpy()
        .reshape(-1)
    )


def check_case(shape, axis, dtype, index_dtype, pattern, seed):
    rank = len(shape)
    dim = axis % rank
    data_shape = [size + 1 for size in shape]
    updates_shape = [size + 2 for size in shape]
    generator = torch.Generator().manual_seed(seed)
    if pattern == "unique":
        view_shape = [1] * rank
        view_shape[dim] = shape[dim]
        index = (
            torch.arange(shape[dim], dtype=index_dtype)
            .reshape(view_shape)
            .expand(shape)
            .contiguous()
        )
    elif pattern == "zero":
        index = torch.zeros(shape, dtype=index_dtype)
    else:
        index = torch.randint(
            0, data_shape[dim], shape, dtype=index_dtype, generator=generator
        )
    base_value = -(2**40) if dtype == torch.int64 else -7
    data = torch.full(data_shape, base_value, dtype=dtype)
    source = torch.arange(math.prod(updates_shape), dtype=torch.int64)
    source = (
        (source + 2**40 if dtype == torch.int64 else source % 127 - 63)
        .to(dtype)
        .reshape(updates_shape)
    )
    destination = index.numpy().reshape(-1).astype(np.int64) * math.prod(
        data_shape[dim + 1 :]
    )
    for d, coordinate in enumerate(np.unravel_index(np.arange(index.numel()), shape)):
        if d != dim:
            destination += coordinate * math.prod(data_shape[d + 1 :])
    used = as_numpy(source[tuple(slice(0, size) for size in shape)].contiguous())
    touched = np.zeros(data.numel(), dtype=np.bool_)
    touched[destination] = True
    x, idx, src = data.npu(), index.npu(), source.npu()
    for _ in range(2):
        output = x.scatter_(axis, idx, src).cpu()
        actual = as_numpy(output)
        allowed = np.zeros(data.numel(), dtype=np.bool_)
        allowed[destination[actual[destination] == used]] = True
        assert np.all(allowed[touched]), (
            shape,
            axis,
            dtype,
            index_dtype,
            pattern,
            "invalid writer",
        )
        assert np.all(actual[~touched] == base_value), (
            shape,
            axis,
            dtype,
            index_dtype,
            pattern,
            "untouched",
        )
        if pattern == "unique":
            expected = data.scatter(dim, index.to(torch.int64), source)
            assert torch.equal(output, expected), (
                shape,
                axis,
                dtype,
                index_dtype,
                "unique reference",
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(8)
    torch.npu.set_device(0)
    torch.use_deterministic_algorithms(False)
    count = 0
    dtypes = (
        torch.float32,
        torch.float16,
        torch.bfloat16,
        torch.int8,
        torch.int32,
        torch.int64,
    )
    for rank in range(1, 9):
        shape = [2] * rank
        shape[-1] = 4
        for axis in range(rank):
            for dtype in dtypes:
                for index_dtype in (torch.int32, torch.int64):
                    for pattern in ("unique", "random", "zero"):
                        signed_axis = axis - rank if pattern == "zero" else axis
                        check_case(
                            shape,
                            signed_axis,
                            dtype,
                            index_dtype,
                            pattern,
                            20261103 + count,
                        )
                        count += 1
    # Exercise both single-row rank-2 address specializations in the unified entry.
    for axis in (0, 1):
        for dtype in dtypes:
            for index_dtype in (torch.int32, torch.int64):
                for pattern in ("unique", "random", "zero"):
                    check_case(
                        [1, 9], axis, dtype, index_dtype, pattern, 20261103 + count
                    )
                    count += 1
    # Expanded admission limit, the first excluded size, empty indices, and
    # degenerate shapes all use the same independent output validation.
    for shape in ([4, 32, 64], [3, 1, 2731], [0, 3, 4], [1, 1, 403], [2, 1, 3, 1, 4]):
        for dtype in dtypes:
            for index_dtype in (torch.int32, torch.int64):
                check_case(shape, -1, dtype, index_dtype, "random", 20261103 + count)
                count += 1
    result = {
        "cases": count,
        "executions": count * 2,
        "exact": True,
        "rank_range": [1, 8],
    }
    if args.output:
        args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
