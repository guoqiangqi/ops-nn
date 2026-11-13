# -----------------------------------------------------------------------------------------------------------
# coding=utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

#!/usr/bin/env python3
"""Onboard eager verification for torch.ops.<pkg>.situ_glu_group_quant (standalone port).

Prerequisites (see docs/port_situ_glu_group_quant.md):
    pip install <torch_extension whl>          # cann_ops_nn[_custom]
    source <CANN>/set_env.sh                    # local CANN
    source <custom_opp>/bin/set_env.bash       # installed custom opp package

Covers: functional numeric comparison against a recipes-semantics CPU reference
(bit-exact within 1 fp8 ulp), validRows clamp, zero-token experts, high_precision
toggle, EPR=3072 boundary, and negative cases. Note: padding-row bytes come from
at::empty (fp8/e8m0 cannot be zero-filled on NPU) and are allocator residue; the
padding-untouched contract is verified by the C++ aclnn example via a 0xA5 sentinel.
"""

import sys

import torch
import torch_npu  # noqa: F401

# Support both the base wheel (cann_ops_nn) and the vendor wheel (cann_ops_nn_custom)
try:
    from cann_ops_nn.ops.quant.situ_glu_group_quant import situ_glu_group_quant
except ImportError:
    from cann_ops_nn_custom.ops.quant.situ_glu_group_quant import situ_glu_group_quant

torch.manual_seed(42)
torch.npu.set_device(0)

MX_BLOCK = 32
SCALE_ALIGN = 2


def bf16_roundtrip(t: torch.Tensor) -> torch.Tensor:
    return t.to(torch.bfloat16).to(torch.float32)


def cpu_reference(x_bf16: torch.Tensor, group_index, beta, linear_beta, high_precision):
    """recipes SituGluGroupQuant semantics on CPU (mirrors the C++ example reference)."""
    total_rows, col_num = x_bf16.shape
    epr = col_num // 2
    group_count = (epr + MX_BLOCK - 1) // MX_BLOCK
    scale_col_num = (group_count + 1) // 2 * 2
    emax = 8

    valid_rows = min(int(sum(group_index)), total_rows)

    x = x_bf16.to(torch.float32)
    # activate_left=False (op default): gate = SECOND half, up = FIRST half.
    gate = x[:, epr:]
    up = x[:, :epr]
    # exp-composed chains mirror the kernel instruction sequence; torch.tanh /
    # torch.sigmoid builtins differ numerically and flip bf16 round boundaries.
    gate_branch = (
        beta
        * (2.0 / (1.0 + torch.exp(-2.0 * gate / beta)) - 1.0)
        * (1.0 / (1.0 + torch.exp(-gate)))
    )
    up_branch = linear_beta * (2.0 / (1.0 + torch.exp(-2.0 * up / linear_beta)) - 1.0)
    if not high_precision:
        gate_branch = bf16_roundtrip(gate_branch)
        up_branch = bf16_roundtrip(up_branch)
    act = (gate_branch * up_branch).to(torch.bfloat16)  # act buffer is bf16 on device

    y = torch.full((total_rows, epr), 0xA5, dtype=torch.uint8)
    scale = torch.full((total_rows, scale_col_num), 0xA5, dtype=torch.uint8)

    act_rows = act[:valid_rows].to(torch.float32)
    for r in range(valid_rows):
        for g in range(group_count):
            seg = act_rows[r, g * MX_BLOCK : (g + 1) * MX_BLOCK]
            max_val = seg.abs().max().item()
            if max_val <= 0.0 or max_val != max_val or max_val == float("inf"):
                e8m0 = 0 if max_val <= 0.0 else 0xFF
                recip = 0.0
            else:
                shared_exp = (
                    int(torch.floor(torch.log2(torch.tensor(max_val))).item()) - emax
                )
                if shared_exp + 127 <= 0:
                    e8m0 = 0
                    recip = 0.0
                elif shared_exp == 0:
                    e8m0 = shared_exp + 127
                    recip = 0.0
                else:
                    e8m0 = shared_exp + 127
                    recip = float(2.0 ** (-shared_exp))
            scale[r, g] = e8m0
            # kernel multiplies in the bf16 domain: act(bf16) * recip(bf16) -> bf16
            prod = (seg * recip).to(torch.bfloat16).to(torch.float32)
            q = prod.to(torch.float8_e4m3fn).view(torch.uint8)
            y[r, g * MX_BLOCK : (g + 1) * MX_BLOCK] = q
    return y, scale


def fp8_close(a: int, b: int) -> bool:
    if a == b:
        return True
    # +0/-0 are numerically equal
    fa = torch.tensor([a], dtype=torch.uint8).view(torch.float8_e4m3fn).item()
    fb = torch.tensor([b], dtype=torch.uint8).view(torch.float8_e4m3fn).item()
    if fa == fb:
        return True
    # 1 ulp within the same sign half
    if (a >> 7) == (b >> 7):
        return abs((a & 0x7F) - (b & 0x7F)) <= 1
    return False


def run_case(name, total_rows, epr, group_index, beta, linear_beta, high_precision):
    print(f"\n--- {name} ---")
    col_num = epr * 2
    x = (
        ((torch.rand(total_rows, col_num, dtype=torch.float32) * 4) - 2)
        .to(torch.bfloat16)
        .npu()
    )
    tokens = torch.tensor(group_index, dtype=torch.int64).npu()

    y, y_scale = situ_glu_group_quant(
        x,
        group_index=tokens,
        beta=beta,
        linear_beta=linear_beta,
        high_precision=high_precision,
        activate_left=False,
        group_list_type=1,
    )
    torch.npu.synchronize()

    assert y.dtype == torch.float8_e4m3fn and y_scale.dtype == torch.float8_e8m0fnu, (
        "output dtype mismatch"
    )

    y_ref, scale_ref = cpu_reference(
        x.cpu(), group_index, beta, linear_beta, high_precision
    )
    y_got = y.cpu().view(torch.uint8)
    scale_got = y_scale.cpu().view(torch.uint8).reshape(total_rows, -1)

    valid_rows = min(int(sum(group_index)), total_rows)
    group_count = (epr + 31) // 32
    scale_col_num = (group_count + 1) // 2 * 2

    y_bad = 0
    scale_bad = 0
    # NOTE: outputs come from at::empty (fp8/e8m0 cannot be zero-filled on NPU), so
    # padding-row bytes are allocator residue, not operator writes. The
    # padding-untouched contract is verified by the C++ aclnn example via a
    # 0xA5 sentinel; here we only check the numeric correctness of valid rows.
    padding_touched = 0
    for r in range(valid_rows):
        row_got = y_got[r].tolist()
        row_ref = y_ref[r].tolist()
        for c in range(epr):
            if not fp8_close(row_got[c], row_ref[c]):
                y_bad += 1
        sg = scale_got[r].tolist()
        sr = scale_ref[r].tolist()
        for c in range(scale_col_num):
            if sg[c] != sr[c]:
                scale_bad += 1

    print(
        f"  validRows={valid_rows}/{total_rows} | y mismatch={y_bad} | scale mismatch={scale_bad}"
        f" | padding touched={padding_touched}"
    )
    ok = y_bad == 0 and scale_bad == 0 and padding_touched == 0
    print(f"  -> {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def run_negative():
    print("\n--- negative cases ---")
    failed = 0
    x = torch.randn(4, 256, dtype=torch.float16).npu()
    tokens = torch.tensor([2, 2], dtype=torch.int64).npu()
    cases = [
        (
            "group_list_type=0 (cumsum reserved)",
            lambda: situ_glu_group_quant(x, group_index=tokens, group_list_type=0),
        ),
        (
            "group_list_type=2 (invalid)",
            lambda: situ_glu_group_quant(x, group_index=tokens, group_list_type=2),
        ),
        (
            "beta=0",
            lambda: situ_glu_group_quant(
                x, group_index=tokens, group_list_type=1, beta=0.0, linear_beta=2.0
            ),
        ),
        (
            "linear_beta=0",
            lambda: situ_glu_group_quant(
                x, group_index=tokens, group_list_type=1, beta=1.0, linear_beta=0.0
            ),
        ),
        (
            "odd last dim",
            lambda: situ_glu_group_quant(
                torch.randn(4, 127, dtype=torch.float16).npu(), tokens
            ),
        ),
        (
            "x dtype float32",
            lambda: situ_glu_group_quant(
                torch.randn(4, 256, dtype=torch.float32).npu(), tokens
            ),
        ),
        (
            "axis=0",
            lambda: situ_glu_group_quant(
                x, group_index=tokens, group_list_type=1, axis=0
            ),
        ),
        (
            "quant_mode=1",
            lambda: situ_glu_group_quant(
                x, group_index=tokens, group_list_type=1, quant_mode=1
            ),
        ),
        (
            "dst_type=40",
            lambda: situ_glu_group_quant(
                x, group_index=tokens, group_list_type=1, dst_type=40
            ),
        ),
        (
            "dst_type_max=-1",
            lambda: situ_glu_group_quant(
                x, group_index=tokens, group_list_type=1, dst_type_max=-1.0
            ),
        ),
        (
            "round_mode=floor",
            lambda: situ_glu_group_quant(
                x, group_index=tokens, group_list_type=1, round_mode="floor"
            ),
        ),
    ]
    for name, fn in cases:
        try:
            fn()
            print(f"  {name}: FAIL (no error raised)")
            failed += 1
        except (RuntimeError, ValueError) as e:
            msg = str(e).splitlines()[0][:90]
            print(f"  {name}: PASS ({msg})")
    return failed


if __name__ == "__main__":
    rc = 0
    rc += run_case(
        "T1: 2 experts x4 rows, EPR=128, hp=False", 8, 128, [4, 4], 1.0, 2.0, False
    )
    rc += run_case("T2: same as T1, hp=True", 8, 128, [4, 4], 1.0, 2.0, True)
    rc += run_case(
        "T3: zero-token expert + padding rows (5/8 valid)",
        8,
        128,
        [2, 0, 3],
        0.5,
        1.5,
        False,
    )
    rc += run_case(
        "T4: validRows clamp (sum=20 > totalRows=8)", 8, 128, [20], 1.0, 2.0, False
    )
    rc += run_case(
        "T5: 3 experts uneven, EPR=128, hp=True", 16, 128, [3, 5, 8], 1.0, 0.8, True
    )
    rc += run_case(
        "T6: EPR=3072 (recipes chunk boundary)", 4, 3072, [4], 1.0, 2.0, False
    )
    rc += run_negative()
    print(
        f"\n=== Summary: {6 - rc if rc <= 6 else 0}/6 functional cases passed, "
        f"{max(0, rc - 6)} negative failure(s) ==="
    )
    sys.exit(0 if rc == 0 else 1)
