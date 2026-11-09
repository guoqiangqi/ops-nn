#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""X2-3 fp16 bit-level pass1 extreme-value corpus (golden-semantics bitwise).

Part A (strict): finite extremes only (±0 / denormals / max-finite / normals)
— amax exact, y bitwise vs torch RNE saturating cast, y_scale exact.
Part B (consistency): NaN in group0 / +Inf in last group — fp16 must match
the bf16 path's behavior on the same build (the bit-level machinery is
shared), y codes must be 0 in the degenerate groups.
"""

import torch
import torch_npu  # noqa: F401 - registers the NPU backend

try:
    from cann_ops_nn_custom.ops.quant.quant_max_v2 import quant_max
except RuntimeError:
    from cann_ops_nn.ops.quant.quant_max_v2 import quant_max

torch.manual_seed(0)
dev = "npu:0"
DST_MAX = {35: 57344.0, 36: 448.0}
TORCH_F8 = {35: torch.float8_e5m2, 36: torch.float8_e4m3fn}
failures = []

FINITE_LANES = [
    0.0,
    -0.0,
    5.960464477539063e-08,
    -5.960464477539063e-08,  # denormal min
    6.097555e-05,  # denormal
    65504.0,
    -65504.0,  # max finite
    0.5,
    -0.5,
    128.0,
    -3.75,
    1e-3,
    -2048.0,
    3.2e-2,
    -777.0,
]


def build_x(dtype, with_nonfinite):
    n = 384 * 256
    lanes = torch.tensor(FINITE_LANES, dtype=dtype)
    base = lanes[torch.arange(n) % len(FINITE_LANES)]
    rand = torch.randn(n).to(dtype).mul(4.0)
    x = torch.where(torch.rand(n) < 0.35, base, rand)
    if with_nonfinite:
        x[0] = float("nan")
        x[-1] = float("inf")
    return x.reshape(384, 256).to(dev)


def golden(x_cpu, groups, dst_type):
    dmax = DST_MAX[dst_type]
    xf = x_cpu.float().reshape(-1)
    amax = torch.empty(len(groups), dtype=torch.float32)
    y = torch.empty(xf.numel(), dtype=torch.uint8)
    for g, end in enumerate(groups):
        s = 0 if g == 0 else groups[g - 1]
        seg = xf[s * 256 : end * 256]
        a = seg.abs().amax() if seg.numel() else torch.tensor(0.0)
        amax[g] = a
        q = (dmax / a) if (a > 0) else torch.tensor(0.0)  # NaN>0 is False -> q=0
        prod = seg * q
        f8 = prod.to(TORCH_F8[dst_type]).view(torch.uint8)
        y[s * 256 : end * 256] = torch.where(
            torch.isfinite(prod), f8, torch.zeros_like(f8)
        )
    ys = torch.where(amax > 0, amax / dmax, torch.zeros_like(amax))  # max(amax,0)/dmax
    return amax, y, ys


def run(x, groups, dst_type):
    gl = torch.tensor(groups, dtype=torch.int64, device=dev)
    y, yscale, amax = quant_max(x, group_list=gl, round_mode="rint", dst_type=dst_type)
    return (
        y.view(torch.uint8).reshape(-1).cpu(),
        yscale.float().cpu(),
        amax.float().cpu(),
    )


GROUPS_SETS = ([96, 192, 288, 384], [1, 2, 2, 384])

# ---- Part A: strict finite extremes ----
for dst_type in (35, 36):
    x = build_x(torch.float16, with_nonfinite=False)
    xc = x.cpu()
    for groups in GROUPS_SETS:
        y_npu, ys_npu, amax_npu = run(x, groups, dst_type)
        g_amax, g_y, g_ys = golden(xc, groups, dst_type)
        amax_ok = torch.equal(amax_npu, g_amax)
        y_ok = torch.equal(y_npu, g_y)
        ys_ok = torch.allclose(ys_npu, g_ys, rtol=1e-6, atol=0.0)
        tag = f"A dst={dst_type} groups={groups}"
        if amax_ok and y_ok and ys_ok:
            print(f"PASS {tag}")
        else:
            failures.append(tag)
            print(
                f"FAIL {tag}: amax={bool(amax_ok)} y={bool(y_ok)} yscale={bool(ys_ok)}"
            )
            if not amax_ok:
                print("  amax npu =", amax_npu.tolist(), " gold =", g_amax.tolist())
            if not y_ok:
                d = (y_npu != g_y).nonzero().flatten()
                print(
                    f"  y diff {d.numel()} lanes, first: npu={y_npu[d[:5]].tolist()} gold={g_y[d[:5]].tolist()}"
                )

# ---- Part B: non-finite semantics = the established bf16 behavior ----
# NaN loses at the fp32 maxNum merge (amax = max over finite lanes); +Inf
# saturates to the amax dtype's max finite value on the final cast. Lanes are
# exactly representable in BOTH fp16 and bf16 so cross-dtype comparisons are
# exact; NaN sits in group0, +Inf in the last group.
B_LANES = [
    0.0,
    -0.0,
    0.5,
    -0.5,
    1.0,
    -2.0,
    128.0,
    -1024.0,
    4096.0,
    -4096.0,
    256.0,
    -8.0,
]
BF16_MAX_FINITE = 3.3895313892515355e38
FP16_MAX_FINITE = 65504.0
for dst_type in (35, 36):
    for groups in GROUPS_SETS:
        last = len(groups) - 1
        amax_ref = {}
        ys_ref = {}
        y_ref = {}
        for dtype, name, inf_amax in (
            (torch.float16, "fp16", FP16_MAX_FINITE),
            (torch.bfloat16, "bf16", BF16_MAX_FINITE),
        ):
            n = 384 * 256
            lanes = torch.tensor(B_LANES, dtype=dtype)
            x = lanes[torch.arange(n) % len(B_LANES)].reshape(384, 256).to(dev)
            x[0, 0] = float("nan")  # group 0
            x[-1, -1] = float("inf")  # last group
            y, yscale, amax = run(x, groups, dst_type)
            amax_ref[name] = amax
            ys_ref[name] = yscale
            y_ref[name] = y
        finite_max = 4096.0
        checks = {
            # NaN handling matches the established bf16 semantics bit-for-bit
            # (single-core NaN winner casts to 0 in the [1,2,2,384] corner —
            # both dtypes identical; multi-core groups drop NaN at the merge).
            "NaN semantics fp16==bf16 (g0)": bool(
                amax_ref["fp16"][0] == amax_ref["bf16"][0]
            ),
            "Inf saturates (last, fp16)": bool(
                amax_ref["fp16"][last] == FP16_MAX_FINITE
            ),
            "Inf saturates (last, bf16)": bool(
                amax_ref["bf16"][last] == BF16_MAX_FINITE
            ),
            "g0 y codes fp16==bf16": bool(
                torch.equal(
                    y_ref["fp16"][: groups[0] * 256], y_ref["bf16"][: groups[0] * 256]
                )
            ),
            "g0 y_scale fp16==bf16": bool(
                torch.equal(ys_ref["fp16"][0], ys_ref["bf16"][0])
            ),
            "Inf lane y fp16==bf16": bool(y_ref["fp16"][-1] == y_ref["bf16"][-1]),
        }
        tag = f"B dst={dst_type} groups={groups}"
        if all(checks.values()):
            print(f"PASS {tag}")
        else:
            failures.append(tag)
            print(f"FAIL {tag}: " + ", ".join(k for k, v in checks.items() if not v))
            print(
                "  fp16 amax =",
                amax_ref["fp16"].tolist(),
                " bf16 amax =",
                amax_ref["bf16"].tolist(),
            )

print("RESULT:", "ALL_PASS" if not failures else f"FAILED {failures}")
