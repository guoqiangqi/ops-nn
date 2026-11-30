#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Generate reproducible ACLNN cases for SIMT view offsets and adjacent paths."""

import argparse
import csv
import math
import random
from pathlib import Path


DTYPE_BYTES = {
    "int8": 1,
    "uint8": 1,
    "bool": 1,
    "int16": 2,
    "float16": 2,
    "bfloat16": 2,
    "int32": 4,
    "float32": 4,
    "int64": 8,
    "float64": 8,
    "complex64": 8,
}


def contiguous_strides(shape):
    return tuple(math.prod(shape[i + 1 :]) for i in range(len(shape)))


def storage_size(shape, strides, offset):
    return offset + sum((dim - 1) * stride for dim, stride in zip(shape, strides)) + 1


def make_case(
    name,
    dtype,
    index_dtype,
    inner=8,
    indices_shape=(257,),
    offset=1,
    layout="contiguous",
    output_offset=0,
):
    weight_shape = (7, inner)
    output_shape = (*indices_shape, inner)
    weight_strides = (inner, 1)
    index_strides = contiguous_strides(indices_shape)
    output_strides = contiguous_strides(output_shape)
    if layout in ("strided_weight", "both_strided"):
        weight_strides = (inner + 3, 1)
    elif layout == "transposed_weight":
        weight_strides = (1, 7)
    if layout in ("strided_indices", "both_strided"):
        index_strides = (indices_shape[1] * 2 + 3, 2)
    if layout == "strided_output":
        output_strides = tuple(stride * 2 for stride in output_strides)
    offsets = (offset, 3, 5 if layout == "strided_output" else output_offset)
    shapes = (weight_shape, indices_shape, output_shape)
    strides = (weight_strides, index_strides, output_strides)
    # Flat backing stores also exercise view shape != storage shape.
    storage_shapes = tuple(
        (storage_size(s, t, o) + 17,) for s, t, o in zip(shapes, strides, offsets)
    )
    row_bytes = inner * DTYPE_BYTES[dtype]
    offset_bytes = offset * DTYPE_BYTES[dtype]
    width = next(
        w
        for w in (8, 4, 2, 1)
        if w >= DTYPE_BYTES[dtype] and row_bytes % w == offset_bytes % w == 0
    )
    return {
        "testcase_name": f"embedding_offset_{name}_{dtype}_{index_dtype}",
        "api_name": "aclnnEmbedding",
        "tensor_view_shapes": repr(shapes),
        "tensor_formats": repr(("ND",) * 3),
        "tensor_dtypes": repr((dtype, index_dtype, dtype)),
        "tensor_storage_shapes": repr(storage_shapes),
        "tensor_view_offsets": repr(offsets),
        "tensor_view_strides": repr(strides),
        "output_tensor_indexes": "(2,)",
        "attributes": "{}",
        "input_data_ranges": repr(
            (
                (0, 1)
                if dtype == "bool"
                else ((0, 127) if dtype == "uint8" else (-9, 9)),
                (0, 6, 0, 6),
            )
        ),
        "is_enabled": "True",
        "remark": f"{layout}; offset={offset}; output offset={offsets[2]}; aligned width={width} bytes",
    }


def generate_cases():
    cases = []
    for dtype in DTYPE_BYTES:
        for index_dtype in ("int32", "int64"):
            for offset in range(8):
                cases.append(
                    make_case(f"residue_{offset}", dtype, index_dtype, offset=offset)
                )
            for output_offset in range(1, 8):
                cases.append(
                    make_case(
                        f"output_offset_{output_offset}",
                        dtype,
                        index_dtype,
                        offset=8,
                        output_offset=output_offset,
                    )
                )
            for inner in (1, 3, 7, 31, 129):
                cases.append(
                    make_case(f"inner_{inner}", dtype, index_dtype, inner=inner)
                )
            for layout in (
                "strided_weight",
                "transposed_weight",
                "strided_indices",
                "both_strided",
                "strided_output",
            ):
                cases.append(
                    make_case(
                        layout, dtype, index_dtype, indices_shape=(3, 5), layout=layout
                    )
                )
            for indices_shape in ((), (3, 5), (2, 3, 5)):
                cases.append(
                    make_case(
                        f"rank_{len(indices_shape)}",
                        dtype,
                        index_dtype,
                        indices_shape=indices_shape,
                    )
                )
    for dtype in ("int8", "float16", "float32"):
        for index_dtype in ("int32", "int64"):
            for delta in (-1, 0, 1):
                for count in (31, 32):
                    inner = 2048 // DTYPE_BYTES[dtype] + delta
                    cases.append(
                        make_case(
                            f"threshold_{delta}_{count}",
                            dtype,
                            index_dtype,
                            inner=inner,
                            indices_shape=(count,),
                        )
                    )
    rng = random.Random(1651416204)
    for i in range(24):
        dtype = rng.choice(tuple(DTYPE_BYTES))
        cases.append(
            make_case(
                f"random_{i}",
                dtype,
                rng.choice(("int32", "int64")),
                inner=rng.randint(1, 257),
                indices_shape=(rng.randint(1, 513),),
                offset=rng.randint(8, 127),
            )
        )
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "st/arch35/ttk_aclnn_embedding_simt_offset.csv",
    )
    args = parser.parse_args()
    cases = generate_cases()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=cases[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(cases)
    print(f"Generated {len(cases)} cases: {args.output}")


if __name__ == "__main__":
    main()
