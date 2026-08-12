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
"""Convert grouped transposed-convolution filters from NCDHW to direct FZG (no pre-transpose).

The logical input is ``[N, C, D, H, W]`` where ``N`` contains all groups and
``C`` is the number of output channels per group.  The graph contract now
skips the in-group C/N transpose, so packing goes straight from NCDHW into
the diagonal group layout ``[Gopt, C1, D, H, W, N1, N0, C0]``.

For D=1 the hardware-facing output is ``[Gopt*C1*D*H*W, N1, N0, C0]``;
both views have identical bytes.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np


C0 = 16


def ceil_div(value, divisor):
    return (value + divisor - 1) // divisor


def lcm(lhs, rhs):
    return lhs * rhs // math.gcd(lhs, rhs)


def n0_for_dtype(dtype):
    """Return the Cube K0 used by the transposed N dimension."""
    dtype = np.dtype(dtype)
    if dtype == np.dtype(np.int8):
        return 32
    if dtype == np.dtype(np.float16):
        return 16
    raise ValueError(f"unsupported filter dtype {dtype}; expected float16/int8")


def _packing_meta(filter_gncdhw, dtype):
    groups, n_per_group, c_per_group, dim_d, dim_h, dim_w = filter_gncdhw.shape
    dim_n0 = n0_for_dtype(dtype)

    n_align_factor = lcm(n_per_group, dim_n0) // n_per_group
    c_align_factor = lcm(c_per_group, C0) // c_per_group
    enlarge = min(lcm(n_align_factor, c_align_factor), groups)

    n_opt = ceil_div(enlarge * n_per_group, dim_n0) * dim_n0
    c_opt = ceil_div(enlarge * c_per_group, C0) * C0
    group_opt = ceil_div(groups, enlarge)
    return {
        "groups": groups,
        "enlarge": enlarge,
        "group_opt": group_opt,
        "n_per_group": n_per_group,
        "c_per_group": c_per_group,
        "n_opt": n_opt,
        "c_opt": c_opt,
        "n0": dim_n0,
        "c0": C0,
        "d": dim_d,
        "h": dim_h,
        "w": dim_w,
    }


def cndhw_grouped_to_fzg(filter_gncdhw):
    """Pack ``[G,N,C,D,H,W]`` into hardware-facing 4-D FZG without pre-transpose."""
    if filter_gncdhw.ndim != 6:
        raise ValueError(f"grouped NCDHW filter must be 6-D, got shape {filter_gncdhw.shape}")

    meta = _packing_meta(filter_gncdhw, filter_gncdhw.dtype)
    dense_shape = (
        meta["group_opt"],
        meta["c_opt"],
        meta["d"],
        meta["h"],
        meta["w"],
        meta["n_opt"],
    )
    dense = np.zeros(dense_shape, dtype=filter_gncdhw.dtype)

    # Each enlarged physical group is block diagonal.  Cross-logical-group
    # entries and channel alignment padding remain zero.
    for group_idx in range(meta["groups"]):
        physical_group = group_idx // meta["enlarge"]
        inner_group = group_idx % meta["enlarge"]
        c_begin = inner_group * meta["c_per_group"]
        c_end = c_begin + meta["c_per_group"]
        n_begin = inner_group * meta["n_per_group"]
        n_end = n_begin + meta["n_per_group"]
        dense[physical_group, c_begin:c_end, :, :, :, n_begin:n_end] = filter_gncdhw[
            group_idx
        ].transpose(1, 2, 3, 4, 0)

    expanded_fzg = dense.reshape(
        meta["group_opt"],
        meta["c_opt"] // meta["c0"],
        meta["c0"],
        meta["d"],
        meta["h"],
        meta["w"],
        meta["n_opt"] // meta["n0"],
        meta["n0"],
    ).transpose(0, 1, 3, 4, 5, 6, 7, 2)

    meta["expanded_shape"] = list(expanded_fzg.shape)
    meta["hardware_shape"] = [
        meta["group_opt"]
        * (meta["c_opt"] // meta["c0"])
        * meta["d"]
        * meta["h"]
        * meta["w"],
        meta["n_opt"] // meta["n0"],
        meta["n0"],
        meta["c0"],
    ]
    meta["direct_kernel_supported"] = meta["d"] == 1
    fzg = np.ascontiguousarray(expanded_fzg).reshape(meta["hardware_shape"])
    return fzg, meta


def ncdhw_to_fzg(filter_ncdhw, groups):
    dim_n, dim_c, dim_d, dim_h, dim_w = filter_ncdhw.shape
    grouped = filter_ncdhw.reshape(groups, dim_n // groups, dim_c, dim_d, dim_h, dim_w)
    fzg, meta = cndhw_grouped_to_fzg(grouped)
    meta["input_shape"] = list(filter_ncdhw.shape)
    meta["grouped_gncdhw_shape"] = list(grouped.shape)
    return fzg, meta


def fzg_to_ncdhw(fzg, meta):
    """Decode the diagonal blocks; intended for exact layout self-checks."""
    expected_shape = tuple(meta["hardware_shape"])
    if tuple(fzg.shape) != expected_shape:
        raise ValueError(
            f"FZG shape {fzg.shape} does not match metadata {expected_shape}"
        )

    expanded_fzg = fzg.reshape(meta["expanded_shape"])
    dense = expanded_fzg.transpose(0, 1, 7, 2, 3, 4, 5, 6).reshape(
        meta["group_opt"], meta["c_opt"], meta["d"], meta["h"], meta["w"], meta["n_opt"]
    )
    decoded = np.empty(tuple(meta["input_shape"]), dtype=fzg.dtype)
    for group_idx in range(meta["groups"]):
        physical_group = group_idx // meta["enlarge"]
        inner_group = group_idx % meta["enlarge"]
        c_begin = inner_group * meta["c_per_group"]
        c_end = c_begin + meta["c_per_group"]
        n_begin = inner_group * meta["n_per_group"]
        n_end = n_begin + meta["n_per_group"]
        group_ncdhw = dense[
            physical_group, c_begin:c_end, :, :, :, n_begin:n_end
        ].transpose(4, 0, 1, 2, 3)
        out_begin = group_idx * meta["n_per_group"]
        decoded[out_begin : out_begin + meta["n_per_group"]] = group_ncdhw
    return decoded


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="input NCDHW filter .bin")
    parser.add_argument("--output", required=True, help="output direct-FZG .bin")
    parser.add_argument(
        "--shape", required=True, type=int, nargs=5, metavar=("N", "C", "D", "H", "W")
    )
    parser.add_argument("--groups", required=True, type=int)
    parser.add_argument("--dtype", required=True, choices=("float16", "int8"))
    parser.add_argument(
        "--skip-verify",
        action="store_true",
        help="skip exact FZG decode/round-trip verification",
    )
    return parser.parse_args()


def main():
    args = _parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)
    dtype = np.dtype(args.dtype)
    expected_elements = math.prod(args.shape)
    filter_ncdhw = np.fromfile(input_path, dtype=dtype)
    if filter_ncdhw.size != expected_elements:
        raise ValueError(
            f"{input_path} has {filter_ncdhw.size} {dtype} elements; "
            f"shape {tuple(args.shape)} needs {expected_elements}"
        )
    filter_ncdhw = filter_ncdhw.reshape(args.shape)

    fzg, meta = ncdhw_to_fzg(filter_ncdhw, args.groups)
    if not args.skip_verify:
        decoded = fzg_to_ncdhw(fzg, meta)
        if decoded.tobytes() != filter_ncdhw.tobytes():
            mismatch = np.flatnonzero(
                decoded.view(np.uint8).reshape(-1)
                != filter_ncdhw.view(np.uint8).reshape(-1)
            )
            raise AssertionError(
                f"FZG round-trip byte mismatch at byte offset {int(mismatch[0])}"
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fzg.tofile(output_path)
    print(json.dumps(meta, ensure_ascii=False, sort_keys=True))
    print(f"wrote {fzg.nbytes} bytes to {output_path}")


if __name__ == "__main__":
    main()
