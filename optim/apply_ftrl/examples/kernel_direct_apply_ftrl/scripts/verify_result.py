# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

# ============================================================================
# ApplyFtrl 调用示例 — 结果校验 + 打印（NPU 输出 vs CPU golden）
# ----------------------------------------------------------------------------
#   用法:  python3 verify_result.py <fp32|fp16|bf16>
#
#   打印三路原地回写结果（var_out/accum_out/linear_out）并与 CPU golden 按 per-dtype
#   max_relative 容差（spec numerical_tolerance）比对：bf16 7.8e-3 / fp16 9.8e-4 / fp32 1.3e-4。
#   三路全部达标才 PASS。
# ============================================================================

import sys
import numpy as np

try:
    import ml_dtypes
except ImportError:
    ml_dtypes = None

DT_MAP = {
    "fp32": np.float32,
    "fp16": np.float16,
    "bf16": ml_dtypes.bfloat16 if ml_dtypes else None,
}
TOL = {"fp32": 1.3e-4, "fp16": 9.8e-4, "bf16": 7.8e-3}
TENSORS = ["var_out", "accum_out", "linear_out"]


def check_one(name, out_path, gold_path, np_dtype, tol):
    output = np.fromfile(out_path, dtype=np_dtype).astype(np.float64)
    golden = np.fromfile(gold_path, dtype=np_dtype).astype(np.float64)
    if output.shape != golden.shape:
        print(
            f"[FAIL] {name}: shape mismatch output {output.shape} vs golden {golden.shape}"
        )
        return False
    if output.size == 0:
        print(f"[PASS] {name}: empty tensor (0 elements)")
        return True

    print(f"  {name:<11} NPU    = {output.tolist()}")
    print(f"  {name:<11} golden = {golden.tolist()}")

    g_nan, o_nan = np.isnan(golden), np.isnan(output)
    g_pinf, o_pinf = np.isposinf(golden), np.isposinf(output)
    g_ninf, o_ninf = np.isneginf(golden), np.isneginf(output)
    special_mismatch = int(
        np.sum(g_nan != o_nan) + np.sum(g_pinf != o_pinf) + np.sum(g_ninf != o_ninf)
    )

    finite = np.isfinite(golden) & np.isfinite(output)
    if int(np.sum(finite)) > 0:
        o, g = output[finite], golden[finite]
        abs_err = np.abs(o - g)
        max_rel = float((abs_err / np.maximum(np.abs(g), 1.0)).max())
        n_fail = int(np.sum(abs_err > (tol + tol * np.abs(g))))
    else:
        max_rel, n_fail = 0.0, 0

    ok = (n_fail == 0) and (special_mismatch == 0)
    print(
        f"  [{'PASS' if ok else 'FAIL'}] {name}: max_rel={max_rel:.3e} tol={tol:.1e} "
        f"num_fail={n_fail} special_mismatch={special_mismatch}"
    )
    return ok


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in DT_MAP or DT_MAP[sys.argv[1]] is None:
        print("Usage: python3 verify_result.py <fp32|fp16|bf16>")
        sys.exit(2)
    dt_name = sys.argv[1]
    np_dtype, tol = DT_MAP[dt_name], TOL[dt_name]

    print(f"=== example verify: dtype={dt_name} tol={tol:.1e} ===")
    all_ok = True
    for t in TENSORS:
        all_ok = (
            check_one(t, f"output/{t}.bin", f"output/golden_{t}.bin", np_dtype, tol)
            and all_ok
        )

    if all_ok:
        print(
            f"[PASS] {dt_name}: 三路原地回写（var/accum/linear）全部在容差 {tol:.1e} 内"
        )
        sys.exit(0)
    else:
        print(f"[FAIL] {dt_name}: 存在超容差回写")
        sys.exit(1)


if __name__ == "__main__":
    main()
