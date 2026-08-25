#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""Generate kernel_cases.csv and aclnn_cases.csv for add_rms_norm_dynamic_mx_quant.

Full generalization covering ALL 10 tilingKey binary variants + boundary scenarios.

TilingKey matrix (10 variants):
  FULL_LOAD   × FP8 × x3=False/True   (2)
  FULL_LOAD   × FP4 × x3=False/True   (2)
  SPLIT_R     × FP8 × x3=False/True   (2)
  SPLIT_R     × FP4 × x3=False/True   (2)
  REDUCE_EMPTY× FP8 × x3=False/True   (2, covers FP4 too)

Shape generalization (R axis and non-R axis both span tiny→huge):
  R axis (last dim):
    - 32 (MX block minimum, 1 block)
    - 33 (non-aligned, 1 block + 1)
    - 64 (2 blocks, aligned)
    - 65 (non-aligned, 2 blocks + 1)
    - 1024 (32 blocks, aligned)
    - 1025 (non-aligned)
    - 8192 (256 blocks, UB step boundary)
    - 8193 (non-aligned UB step)
    - 16383 (just below FULL_LOAD threshold, non-aligned)
    - 16384 (FULL_LOAD/SPLIT_R boundary, aligned)
    - 16385 (just above threshold, non-aligned)
    - 32768 (2× threshold, aligned)
    - 32769 (non-aligned)
    - 65536 (large SPLIT_R, aligned)
    - 65537 (non-aligned)
    - 131072 (very large SPLIT_R)
    - 262144 (extreme SPLIT_R, 256K elements per row)
  Non-R axis (batch dims):
    - 1 (single row, boundary)
    - 2 (minimal multi-row)
    - 3 (non-power-of-2)
    - 4 (common small batch)
    - 7 (prime, non-aligned for multi-core)
    - 8 (power of 2)
    - 16 (multi-core boundary)
    - 17 (non-aligned multi-core)
    - 32 (medium batch)
    - 33 (non-aligned)
    - 64 (large batch)
    - 128 (very large batch)
    - 256 (extreme batch)
    - 1024 (huge batch, stress multi-core)
  Dimensions: 1D, 2D, 3D, 4D, 5D, 6D, 7D(max)

Other coverage:
  - Dtypes: fp16, bf16, fp32 gamma
  - beta: present/absent
  - output_rstd: true/false
  - scale_alg: OCP(0), cuBLAS(1) — FP8 only
  - round_mode: rint, round, floor
  - epsilon: 0, 1e-10, 1e-6, 1e-3, 1.0
  - Edge data: inf, max_fp16, min_fp16, zero-heavy, negative-heavy
"""

import csv
import os

OUTPUT_DIR = os.path.dirname(os.path.realpath(__file__))

MX_BLOCK_SIZE = 32
ALIGN_NUM = 2
# FULL_LOAD IsCapable (op_host/...tiling_r_full_load_arch35.cpp):
#   fullLoadRMax = DOUBLE_BUFFER * vecLengthFP32^2 * NUM_TWO = 2 * vl^2 * 2 = 4 * vl^2
#   if (numCol_ > fullLoadRMax) return false;  // strict greater-than
# GetVRegSize returns 256 bytes → vecLengthFP32 = 64 → fullLoadRMax = 16384
# SPLIT_R is the fallback for R > 16384 or when 1 row won't fit UB.
FULL_LOAD_R_MAX = 16384
# SPLIT_R has no hard R upper limit (bounded by GM memory only).
SPLIT_R_R_MAX = 262144

# R axis values: tiny → huge, aligned and non-aligned pairs
R_AXIS_VALUES = [
    32,
    33,  # 1 MX block (min), non-aligned
    64,
    65,  # 2 blocks, non-aligned
    128,
    129,  # 4 blocks, non-aligned
    256,
    257,  # 8 blocks, UB step boundary
    512,
    513,  # 16 blocks
    1024,
    1025,  # 32 blocks, non-aligned
    2048,
    2049,  # 64 blocks
    4096,
    4097,  # 128 blocks
    8192,
    8193,  # 256 blocks (MX_STEP_PROCESS_NUM), non-aligned
    16383,
    16384,
    16385,  # FULL_LOAD/SPLIT_R boundary ±1
    32768,
    32769,  # 2× threshold
    65536,
    65537,  # large SPLIT_R
    131072,  # very large SPLIT_R
    262144,  # extreme SPLIT_R (256K elements/row)
]

# Non-R axis (batch) values: tiny → huge, aligned and non-aligned
BATCH_AXIS_VALUES = [
    1,
    2,
    3,
    4,
    7,
    8,
    16,
    17,
    32,
    33,
    64,
    128,
    256,
    1024,
]

DST_TYPE_MAP = {
    40: ("float4_e2m1", 0.0009765625),
    41: ("float4_e1m2", 0.0078125),
    36: ("float8_e4m3fn", 0.125),
    35: ("float8_e5m2", 0.25),
}

FP8_DST_TYPES = [36, 35]
FP4_DST_TYPES = [40, 41]
ALL_DST_TYPES = [40, 41, 36, 35]


def ceil_div(a, b):
    return (a + b - 1) // b


def mxscale_shape(batch_dims, R):
    blocks = ceil_div(R, MX_BLOCK_SIZE)
    last = ceil_div(blocks, ALIGN_NUM)
    return tuple(list(batch_dims) + [last, 2])


def rstd_shape(batch_dims):
    return tuple(list(batch_dims) + [1])


def fmt_tuple(t):
    if t is None:
        return "None"
    items = []
    for item in t:
        if item is None:
            items.append("None")
        elif isinstance(item, tuple):
            items.append(fmt_tuple(item))
        elif isinstance(item, str):
            items.append(f"'{item}'")
        elif isinstance(item, bool):
            items.append(str(item))
        elif isinstance(item, float):
            if item == float("inf"):
                items.append("float('inf')")
            elif item == float("-inf"):
                items.append("float('-inf')")
            elif item == int(item) and abs(item) < 1e15:
                items.append(f"{item}")
            else:
                items.append(repr(item))
        else:
            items.append(str(item))
    if len(items) == 1:
        return "(" + items[0] + ",)"
    return "(" + ",".join(items) + ")"


def fmt_attrs_kernel(attrs):
    parts = []
    for k, v in attrs.items():
        if isinstance(v, str):
            parts.append(f"'{k}':'{v}'")
        elif isinstance(v, bool):
            parts.append(f"'{k}':{str(v)}")
        elif isinstance(v, float):
            parts.append(f"'{k}':{v}")
        else:
            parts.append(f"'{k}':{v}")
    return "{" + ",".join(parts) + "}"


def fmt_attrs_aclnn(attrs):
    camel = {
        "scale_alg": "scaleAlg",
        "round_mode": "roundMode",
        "dst_type": "dstType",
        "output_rstd": "outputRstd",
    }
    parts = []
    for k, v in attrs.items():
        ck = camel.get(k, k)
        if isinstance(v, str):
            parts.append(f"'{ck}':'{v}'")
        elif isinstance(v, bool):
            parts.append(f"'{ck}':{str(v)}")
        elif isinstance(v, float):
            parts.append(f"'{ck}':{v}")
        else:
            parts.append(f"'{ck}':{v}")
    return "{" + ",".join(parts) + "}"


def tol_for_y(dst_type):
    return DST_TYPE_MAP[dst_type][1]


class Case:
    def __init__(
        self,
        name,
        shape,
        x_dtype,
        gamma_dtype,
        has_x3,
        has_beta,
        output_rstd,
        dst_type,
        scale_alg=0,
        round_mode="rint",
        epsilon=1e-6,
        data_range=(-1.0, 1.0),
        priority=0,
    ):
        if dst_type in FP4_DST_TYPES and shape[-1] % 2 != 0:
            old_r = shape[-1]
            shape = tuple(list(shape[:-1]) + [old_r + 1])
            name = name.replace(f"r{old_r}", f"r{old_r + 1}")
        self.name = name
        self.shape = shape
        self.x_dtype = x_dtype
        self.gamma_dtype = gamma_dtype
        self.has_x3 = has_x3
        self.has_beta = has_beta
        self.output_rstd = output_rstd
        self.dst_type = dst_type
        self.scale_alg = scale_alg
        self.round_mode = round_mode
        self.epsilon = epsilon
        self.data_range = data_range
        self.priority = priority
        self.R = shape[-1]
        self.batch_dims = shape[:-1]
        self.gamma_dims = (self.R,)
        self.y_dtype_str = DST_TYPE_MAP[dst_type][0]
        self.y_tol = DST_TYPE_MAP[dst_type][1]
        self.compute_mode = self._compute_mode()

    def _compute_mode(self):
        if self.batch_dims and 0 in self.batch_dims:
            return "REDUCE_EMPTY"
        if self.R > FULL_LOAD_R_MAX:
            return "SPLIT_R"
        return "FULL_LOAD"

    def attrs(self):
        return {
            "epsilon": self.epsilon,
            "scale_alg": self.scale_alg,
            "round_mode": self.round_mode,
            "dst_type": self.dst_type,
            "output_rstd": self.output_rstd,
        }

    def kernel_input_shapes(self):
        x_s = self.shape
        g_s = self.gamma_dims
        beta_s = self.gamma_dims if self.has_beta else None
        x3_s = self.shape if self.has_x3 else None
        return (x_s, x_s, g_s, beta_s, x3_s)

    def kernel_input_dtypes(self):
        x_d = self.x_dtype
        g_d = self.gamma_dtype
        beta_d = self.gamma_dtype if self.has_beta else None
        x3_d = self.x_dtype if self.has_x3 else None
        return (x_d, x_d, g_d, beta_d, x3_d)

    def output_shapes(self):
        y_s = self.shape
        x_s = self.shape
        mx_s = mxscale_shape(self.batch_dims, self.R)
        rstd_s = rstd_shape(self.batch_dims)
        return (y_s, x_s, mx_s, rstd_s)

    def output_dtypes(self):
        return (self.y_dtype_str, self.x_dtype, "float8_e8m0", "float32")

    def aclnn_output_shapes(self):
        return (
            self.shape,
            self.shape,
            mxscale_shape(self.batch_dims, self.R),
            rstd_shape(self.batch_dims),
        )

    def aclnn_output_dtypes(self):
        return (self.y_dtype_str, self.x_dtype, "float8_e8m0", "float32")


def generate_tilingkey_matrix():
    """1 case per tilingKey variant, each with a distinct shape for broader coverage."""
    cases = []

    # FULL_LOAD: R <= 16384 (fullLoadRMax). Use different R and batch for each variant.
    fl_shapes = [
        (4, 64),  # small, 2D
        (8, 256),  # medium R, 2D
        (2, 4, 1024),  # 3D
        (4, 8, 512),  # 3D, larger batch
    ]
    fl_si = 0
    for has_x3 in [False, True]:
        for dst_type in ALL_DST_TYPES:
            scale_algs = [0, 1] if dst_type in FP8_DST_TYPES else [0]
            for sa in scale_algs:
                shape = fl_shapes[fl_si % len(fl_shapes)]
                fl_si += 1
                x3s = "x31" if has_x3 else "x30"
                cases.append(
                    Case(
                        f"tk_fl_{x3s}_dt{dst_type}_alg{sa}",
                        shape,
                        "float16",
                        "float16",
                        has_x3,
                        has_beta=True,
                        output_rstd=True,
                        dst_type=dst_type,
                        scale_alg=sa,
                        priority=1,
                    )
                )

    # SPLIT_R: R > 16384 (fullLoadRMax). Use different large R for each variant.
    sr_shapes = [
        (2, 16385),  # just above boundary, non-aligned, 2D
        (4, 32769),  # 2× threshold, non-aligned, 2D
        (2, 4, 65536),  # 3D, large R
        (8, 131072),  # extreme R, 2D
    ]
    sr_si = 0
    for has_x3 in [False, True]:
        for dst_type in ALL_DST_TYPES:
            shape = sr_shapes[sr_si % len(sr_shapes)]
            sr_si += 1
            x3s = "x31" if has_x3 else "x30"
            cases.append(
                Case(
                    f"tk_sr_{x3s}_dt{dst_type}",
                    shape,
                    "float16",
                    "float16",
                    has_x3,
                    has_beta=True,
                    output_rstd=True,
                    dst_type=dst_type,
                    priority=1,
                )
            )

    # REDUCE_EMPTY: numRow=0 or numCol=0. FP8/FP4 share same tilingKey (no quantization on empty).
    for has_x3 in [False, True]:
        for dst_type in [36, 40]:
            x3s = "x31" if has_x3 else "x30"
            cases.append(
                Case(
                    f"tk_re_{x3s}_dt{dst_type}",
                    (0, 64),
                    "float16",
                    "float16",
                    has_x3,
                    has_beta=True,
                    output_rstd=True,
                    dst_type=dst_type,
                    priority=1,
                )
            )

    return cases


def generate_boundary_cases():
    """Boundary scenarios: shape generalization (R and non-R axes), dtype, attr, edge data."""
    cases = []

    # === R axis generalization (2D, batch=4, dst_type=36) ===
    # Covers aligned/non-aligned pairs from 32 to 262144
    for R in R_AXIS_VALUES:
        for has_x3 in [False, True]:
            x3s = "x31" if has_x3 else "x30"
            mode = "sr" if R > FULL_LOAD_R_MAX else "fl"
            cases.append(
                Case(
                    f"bnd_{mode}_r{R}_{x3s}_dt36",
                    (4, R),
                    "float16",
                    "float16",
                    has_x3,
                    has_beta=True,
                    output_rstd=True,
                    dst_type=36,
                    priority=2,
                )
            )

    # === Non-R axis (batch) generalization (2D, R=1024, dst_type=36) ===
    # Covers batch from 1 to 1024
    for M in BATCH_AXIS_VALUES:
        for has_x3 in [False, True]:
            x3s = "x31" if has_x3 else "x30"
            cases.append(
                Case(
                    f"bnd_fl_m{M}_{x3s}_dt36",
                    (M, 1024),
                    "float16",
                    "float16",
                    has_x3,
                    has_beta=True,
                    output_rstd=True,
                    dst_type=36,
                    priority=2,
                )
            )

    # === Large batch × large R (stress SPLIT_R multi-core) ===
    for M, R in [(32, 65536), (64, 32768), (128, 16385)]:
        cases.append(
            Case(
                f"bnd_sr_m{M}_r{R}_dt36",
                (M, R),
                "float16",
                "float16",
                has_x3=True,
                has_beta=True,
                output_rstd=True,
                dst_type=36,
                priority=2,
            )
        )

    # === 1D shapes (R only, no batch dim) ===
    for R in [32, 33, 1024, 1025, 16384, 16385, 65536, 65537]:
        for has_x3 in [False, True]:
            x3s = "x31" if has_x3 else "x30"
            mode = "sr" if R > FULL_LOAD_R_MAX else "fl"
            cases.append(
                Case(
                    f"bnd_1d_{mode}_r{R}_{x3s}_dt36",
                    (R,),
                    "float16",
                    "float16",
                    has_x3,
                    has_beta=False,
                    output_rstd=False,
                    dst_type=36,
                    priority=2,
                )
            )

    # === Multi-dimensional (3D-7D) ===
    multi_dim_shapes = [
        (2, 4, 64),  # 3D small
        (2, 4, 1024),  # 3D medium
        (2, 4, 16384),  # 3D FULL_LOAD boundary
        (2, 4, 16385),  # 3D SPLIT_R just above boundary
        (2, 4, 65536),  # 3D large SPLIT_R
        (1, 2, 4, 1024),  # 4D
        (1, 2, 4, 16385),  # 4D SPLIT_R
        (2, 1, 4, 8, 256),  # 5D
        (1, 2, 1, 4, 2, 64),  # 6D
        (1, 1, 2, 1, 4, 2, 1024),  # 7D (max dim)
    ]
    for shape in multi_dim_shapes:
        for has_x3 in [False, True]:
            x3s = "x31" if has_x3 else "x30"
            R = shape[-1]
            mode = "sr" if R > FULL_LOAD_R_MAX else "fl"
            dim = f"{len(shape)}d"
            batch_str = "x".join(str(d) for d in shape[:-1])
            cases.append(
                Case(
                    f"bnd_{dim}_{mode}_{batch_str}_r{R}_{x3s}_dt36",
                    shape,
                    "float16",
                    "float16",
                    has_x3,
                    has_beta=True,
                    output_rstd=True,
                    dst_type=36,
                    priority=2,
                )
            )

    # === Single-row SPLIT_R (boundary: SPLIT_R with numRow=1) ===
    for R in [16385, 32768, 65536, 131072]:
        cases.append(
            Case(
                f"bnd_sr_1row_r{R}_dt36",
                (1, R),
                "float16",
                "float16",
                has_x3=True,
                has_beta=False,
                output_rstd=False,
                dst_type=36,
                priority=2,
            )
        )
        cases.append(
            Case(
                f"bnd_sr_1row_r{R}_dt40",
                (1, R),
                "float16",
                "float16",
                has_x3=True,
                has_beta=False,
                output_rstd=False,
                dst_type=40,
                priority=2,
            )
        )

    # === Dtype variants ===
    for x_dt, g_dt in [
        ("bfloat16", "bfloat16"),
        ("float16", "float32"),
        ("bfloat16", "float32"),
    ]:
        for has_x3 in [False, True]:
            x3s = "x31" if has_x3 else "x30"
            for dst_type in [36, 40]:
                cases.append(
                    Case(
                        f"bnd_fl_dtype_{x_dt}_{g_dt}_{x3s}_dt{dst_type}",
                        (4, 1024),
                        x_dt,
                        g_dt,
                        has_x3,
                        has_beta=True,
                        output_rstd=True,
                        dst_type=dst_type,
                        priority=2,
                    )
                )
    # bfloat16 with SPLIT_R
    for has_x3 in [False, True]:
        x3s = "x31" if has_x3 else "x30"
        cases.append(
            Case(
                f"bnd_sr_dtype_bf16_{x3s}_dt36",
                (4, 32768),
                "bfloat16",
                "bfloat16",
                has_x3,
                has_beta=True,
                output_rstd=True,
                dst_type=36,
                priority=2,
            )
        )

    # === Attribute combos (beta × output_rstd × round_mode) ===
    # Use R=1024 (FULL_LOAD) and R=16385 (SPLIT_R) for both modes
    for mode, R in [("fl", 1024), ("sr", 16385)]:
        for has_beta in [False, True]:
            for output_rstd in [False, True]:
                for rm in ["rint", "round", "floor"]:
                    for has_x3 in [False, True]:
                        x3s = "x31" if has_x3 else "x30"
                        dt = 36 if rm == "rint" else 40
                        cases.append(
                            Case(
                                f"bnd_{mode}_attr_beta{int(has_beta)}_rstd{int(output_rstd)}_{rm}_{x3s}_dt{dt}",
                                (4, R),
                                "float16",
                                "float16",
                                has_x3,
                                has_beta=has_beta,
                                output_rstd=output_rstd,
                                dst_type=dt,
                                round_mode=rm,
                                priority=2,
                            )
                        )

    # === Epsilon variations (FULL_LOAD and SPLIT_R) ===
    for mode, R in [("fl", 1024), ("sr", 16385)]:
        for eps in [0, 1e-10, 1e-3, 1.0]:
            cases.append(
                Case(
                    f"bnd_{mode}_eps{eps}_dt36",
                    (4, R),
                    "float16",
                    "float16",
                    has_x3=True,
                    has_beta=True,
                    output_rstd=True,
                    dst_type=36,
                    epsilon=eps,
                    priority=3,
                )
            )

    # === Edge data values ===
    edge_ranges = [
        ("inf", (-1.0, 1.0, 1e30)),
        ("maxfp16", (-1.0, 1.0, 65504.0)),
        ("minfp16", (-1.0, 1.0, 1e-7)),
        ("zerohvy", (0.0, 0.0)),
        ("neghvy", (-2.0, -0.5)),
    ]
    for mode, R in [("fl", 1024), ("sr", 16385)]:
        for edge_name, edge_range in edge_ranges:
            cases.append(
                Case(
                    f"bnd_{mode}_edge_{edge_name}_dt36",
                    (4, R),
                    "float16",
                    "float16",
                    has_x3=True,
                    has_beta=True,
                    output_rstd=True,
                    dst_type=36,
                    data_range=edge_range,
                    priority=3,
                )
            )

    # === FP4 non-aligned R boundary (R must be even for FP4 packing) ===
    # Odd R values are auto-rounded up to even by Case.__init__ for FP4 dst_types.
    for R in [
        33,
        65,
        129,
        257,
        513,
        1025,
        2049,
        4097,
        8193,
        16383,
        16385,
        32769,
        65537,
    ]:
        for dst_type in [40, 41]:
            mode = "sr" if R > FULL_LOAD_R_MAX else "fl"
            cases.append(
                Case(
                    f"bnd_{mode}_fp4_r{R}_dt{dst_type}",
                    (4, R),
                    "float16",
                    "float16",
                    has_x3=True,
                    has_beta=True,
                    output_rstd=True,
                    dst_type=dst_type,
                    priority=3,
                )
            )

    # === REDUCE_EMPTY variants (numRow=0 with different R) ===
    for R in [32, 33, 1024, 1025, 16384, 16385, 65536]:
        for has_x3 in [False, True]:
            x3s = "x31" if has_x3 else "x30"
            for dst_type in [36, 40]:
                cases.append(
                    Case(
                        f"bnd_re_{x3s}_r{R}_dt{dst_type}",
                        (0, R),
                        "float16",
                        "float16",
                        has_x3,
                        has_beta=False,
                        output_rstd=False,
                        dst_type=dst_type,
                        priority=3,
                    )
                )

    # === REDUCE_EMPTY: numCol=0 (R=0 edge) ===
    for has_x3 in [False, True]:
        x3s = "x31" if has_x3 else "x30"
        cases.append(
            Case(
                f"bnd_re_r0_{x3s}_dt36",
                (4, 0),
                "float16",
                "float16",
                has_x3,
                has_beta=False,
                output_rstd=False,
                dst_type=36,
                priority=3,
            )
        )

    return cases


def generate_cases():
    return generate_tilingkey_matrix() + generate_boundary_cases()


def write_kernel_csv(cases, path):
    headers = [
        "testcase_name",
        "op_name",
        "input_shapes",
        "input_dtypes",
        "output_shapes",
        "output_dtypes",
        "attributes",
        "input_data_ranges",
        "precision_tolerances",
        "absolute_precision",
        "priority",
    ]

    rows = []
    for c in cases:
        in_shapes = c.kernel_input_shapes()
        in_dtypes = c.kernel_input_dtypes()
        out_shapes = c.output_shapes()
        out_dtypes = c.output_dtypes()
        attrs = c.attrs()

        in_ranges = []
        for i in range(5):
            if i == 3 and not c.has_beta:
                in_ranges.append(None)
            elif i == 4 and not c.has_x3:
                in_ranges.append(None)
            else:
                in_ranges.append(c.data_range)
        in_ranges = tuple(in_ranges)

        y_tol = c.y_tol
        x_tol = 0.001
        mx_tol = 0.25
        rstd_tol = 0.001 if c.compute_mode == "SPLIT_R" else 0.0001
        tols = (y_tol, x_tol, mx_tol, rstd_tol)

        row = {
            "testcase_name": c.name,
            "op_name": "add_rms_norm_dynamic_mx_quant",
            "input_shapes": fmt_tuple(in_shapes),
            "input_dtypes": fmt_tuple(in_dtypes),
            "output_shapes": fmt_tuple(out_shapes),
            "output_dtypes": fmt_tuple(out_dtypes),
            "attributes": fmt_attrs_kernel(attrs),
            "input_data_ranges": fmt_tuple(in_ranges),
            "precision_tolerances": fmt_tuple(tols),
            "absolute_precision": y_tol,
            "priority": c.priority,
        }
        rows.append(row)

    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    print(f"  kernel_cases.csv: {len(rows)} cases -> {path}")


def write_aclnn_csv(cases, path):
    headers = [
        "testcase_name",
        "api_name",
        "tensor_view_shapes",
        "tensor_dtypes",
        "attributes",
        "output_tensor_indexes",
        "input_data_ranges",
        "precision_tolerances",
        "absolute_precision",
        "priority",
    ]

    rows = []
    for c in cases:
        is_v2 = c.has_x3
        api_name = (
            "aclnnAddRmsNormDynamicMxQuantV2"
            if is_v2
            else "aclnnAddRmsNormDynamicMxQuant"
        )

        in_shapes = list(c.kernel_input_shapes())
        in_dtypes = list(c.kernel_input_dtypes())

        if not is_v2:
            in_shapes = in_shapes[:4]
            in_dtypes = in_dtypes[:4]
        else:
            in_shapes = in_shapes[:5]
            in_dtypes = in_dtypes[:5]

        out_shapes = list(c.aclnn_output_shapes())
        out_dtypes = list(c.aclnn_output_dtypes())

        all_shapes = in_shapes + out_shapes
        all_dtypes = in_dtypes + out_dtypes

        n_inputs = len(in_shapes)
        output_indexes = tuple(range(n_inputs, n_inputs + 4))

        in_ranges = []
        for i in range(n_inputs):
            if i == 3 and not c.has_beta:
                in_ranges.append(None)
            elif i == 4 and not c.has_x3:
                in_ranges.append(None)
            else:
                in_ranges.append(c.data_range)
        out_ranges = [None] * 4
        all_ranges = in_ranges + out_ranges

        y_tol = c.y_tol
        x_tol = 0.001
        mx_tol = 0.25
        rstd_tol = 0.001 if c.compute_mode == "SPLIT_R" else 0.0001
        tols = (y_tol, x_tol, mx_tol, rstd_tol)

        row = {
            "testcase_name": c.name,
            "api_name": api_name,
            "tensor_view_shapes": fmt_tuple(tuple(all_shapes)),
            "tensor_dtypes": fmt_tuple(tuple(all_dtypes)),
            "attributes": fmt_attrs_aclnn(c.attrs()),
            "output_tensor_indexes": fmt_tuple(output_indexes),
            "input_data_ranges": fmt_tuple(tuple(all_ranges)),
            "precision_tolerances": fmt_tuple(tols),
            "absolute_precision": y_tol,
            "priority": c.priority,
        }
        rows.append(row)

    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    print(f"  aclnn_cases.csv: {len(rows)} cases -> {path}")


def print_coverage(cases):
    print(f"\n=== Coverage Report ({len(cases)} cases) ===")

    tiling_keys = set()
    for c in cases:
        ytype = "FP4" if c.dst_type in FP4_DST_TYPES else "FP8"
        has_x3 = "TRUE" if c.has_x3 else "FALSE"
        tiling_keys.add((c.compute_mode, ytype, has_x3))
    print(f"Tiling keys covered: {len(tiling_keys)} / 10")
    for tk in sorted(tiling_keys):
        print(f"  {tk}")

    modes = {}
    for c in cases:
        modes.setdefault(c.compute_mode, 0)
        modes[c.compute_mode] += 1
    print("\nBy compute mode:")
    for m, cnt in sorted(modes.items()):
        print(f"  {m}: {cnt} cases")

    print(
        f"\nx3: present={sum(1 for c in cases if c.has_x3)}, absent={sum(1 for c in cases if not c.has_x3)}"
    )
    print(
        f"beta: present={sum(1 for c in cases if c.has_beta)}, absent={sum(1 for c in cases if not c.has_beta)}"
    )
    print(
        f"output_rstd: true={sum(1 for c in cases if c.output_rstd)}, false={sum(1 for c in cases if not c.output_rstd)}"
    )
    for dt in ALL_DST_TYPES:
        print(f"  dst_type={dt}: {sum(1 for c in cases if c.dst_type == dt)} cases")
    print(
        f"  scale_alg=0: {sum(1 for c in cases if c.scale_alg == 0)}, scale_alg=1: {sum(1 for c in cases if c.scale_alg == 1)}"
    )
    for rm in ["rint", "round", "floor"]:
        print(f"  round_mode={rm}: {sum(1 for c in cases if c.round_mode == rm)}")

    dtypes = set()
    for c in cases:
        dtypes.add((c.x_dtype, c.gamma_dtype))
    print(f"\nDtype combos: {len(dtypes)}")
    for d in sorted(dtypes):
        print(f"  x={d[0]}, gamma={d[1]}")

    shapes = set()
    for c in cases:
        shapes.add(c.shape)
    print(f"\nUnique shapes: {len(shapes)}")
    for s in sorted(shapes, key=lambda x: (len(x), x)):
        print(f"  {s}")


if __name__ == "__main__":
    cases = generate_cases()
    print_coverage(cases)
    print("\n=== Writing CSVs ===")
    write_kernel_csv(cases, os.path.join(OUTPUT_DIR, "kernel_cases.csv"))
    write_aclnn_csv(cases, os.path.join(OUTPUT_DIR, "aclnn_cases.csv"))
    print("\nDone!")
