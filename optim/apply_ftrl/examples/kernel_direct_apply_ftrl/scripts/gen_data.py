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
# ApplyFtrl 调用示例 — 输入数据 + CPU golden 生成（自包含，单个代表性输入集）
# ----------------------------------------------------------------------------
#   用法:  python3 gen_data.py <fp32|fp16|bf16>
#
#   写入 ./input/ :  input_var/accum/linear/grad.bin（8 元素 [8] 同形张量）+
#                    input_lr/l1/l2/lr_power.bin（size-1 标量）+ meta.txt（n, dsize, ubFormer）
#   写入 ./output/:  golden_var_out/accum_out/linear_out.bin（三路原地回写 golden）
#
#   golden 由 DTYPE-ROUNDED 输入（从盘回读）在 fp32 中计算，与 kernel 见到的输入一致。
#   CPU golden 与生产 RegBase kernel 计算链严格对齐（含 Power 的 Exp/Ln 分解��
#   |linear|>l1 分支、sign(0)=0），使退化输入的 Inf/NaN 传播逐点一致。
# ============================================================================

import sys
import os
import numpy as np

try:
    import ml_dtypes
except ImportError:
    print("ERROR: 需要 ml_dtypes（pip install ml_dtypes）来支持 bf16")
    ml_dtypes = None

DT_MAP = {
    "fp32": (np.float32, 4),
    "fp16": (np.float16, 2),
    "bf16": (ml_dtypes.bfloat16 if ml_dtypes else None, 2),
}

# 代表性输入集（8 元素）：覆盖 |linear|>l1 的 TRUE 与 FALSE 两条分支、正负值、sign 语义。
UB_FORMER = 512


def build_inputs():
    var = np.array([0.5, -0.3, 1.2, -2.0, 0.0, 3.5, -1.1, 0.8], dtype=np.float32)
    accum = np.array([1.0, 2.0, 0.5, 1.5, 3.0, 1.0, 2.5, 0.7], dtype=np.float32)
    linear = np.array([2.0, -1.5, 0.9, -3.0, 0.2, 1.8, -0.6, 2.2], dtype=np.float32)
    grad = np.array([0.1, 0.2, -0.3, 0.4, -0.5, 0.6, -0.7, 0.8], dtype=np.float32)
    lr, l1, l2, lr_power = 0.5, 0.1, 0.01, 0.5
    return var, accum, linear, grad, lr, l1, l2, lr_power


def compute_golden(var, accum, linear, grad, lr, l1, l2, lr_power):
    """Return (var_out, accum_out, linear_out) as float32, computed in fp32.

    与生产 RegBase kernel 计算链对齐（apply_ftrl_regbase.h）：
      accum_new = accum + grad*grad
      accum_new_pow = Exp((-lr_power)*Ln(accum_new)) ；accum_pow = Exp((-lr_power)*Ln(accum))
      linear_new = linear + grad - (accum_new_pow - accum_pow)/lr * var
      quadratic  = accum_new_pow/lr + 2*l2
      sign       = (linear_new>0) - (linear_new<0)  [sign(0)=0]
      var_new    = |linear_new|>l1 ? (sign*l1 - linear_new)/quadratic : 0
    """
    var = var.astype(np.float32)
    accum = accum.astype(np.float32)
    linear = linear.astype(np.float32)
    grad = grad.astype(np.float32)
    lr = np.float32(lr)
    l1 = np.float32(l1)
    l2 = np.float32(l2)
    lr_power = np.float32(lr_power)
    neg_lr_power = -lr_power
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        accum_new = accum + grad * grad
        accum_new_pow = np.exp(neg_lr_power * np.log(accum_new))
        accum_pow = np.exp(neg_lr_power * np.log(accum))
        dpow = accum_new_pow - accum_pow
        linear_new = linear + grad - (dpow / lr) * var
        quadratic = accum_new_pow / lr + np.float32(2.0) * l2
        sign = (linear_new > 0).astype(np.float32) - (linear_new < 0).astype(np.float32)
        var_true = (sign * l1 - linear_new) / quadratic
        var_new = np.where(np.abs(linear_new) > l1, var_true, np.float32(0.0)).astype(
            np.float32
        )
    return (
        var_new.astype(np.float32),
        accum_new.astype(np.float32),
        linear_new.astype(np.float32),
    )


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in DT_MAP:
        print("Usage: python3 gen_data.py <fp32|fp16|bf16>")
        sys.exit(2)
    dt_name = sys.argv[1]
    np_dtype, dsize = DT_MAP[dt_name]
    if np_dtype is None:
        print("ERROR: bf16 需要 ml_dtypes")
        sys.exit(2)

    os.makedirs("input", exist_ok=True)
    os.makedirs("output", exist_ok=True)

    var, accum, linear, grad, lr, l1, l2, lr_power = build_inputs()
    n = var.size

    var.astype(np_dtype).tofile("input/input_var.bin")
    accum.astype(np_dtype).tofile("input/input_accum.bin")
    linear.astype(np_dtype).tofile("input/input_linear.bin")
    grad.astype(np_dtype).tofile("input/input_grad.bin")
    np.array([lr], dtype=np_dtype).tofile("input/input_lr.bin")
    np.array([l1], dtype=np_dtype).tofile("input/input_l1.bin")
    np.array([l2], dtype=np_dtype).tofile("input/input_l2.bin")
    np.array([lr_power], dtype=np_dtype).tofile("input/input_lr_power.bin")

    with open("input/meta.txt", "w") as f:
        f.write(f"{n}\n{dsize}\n{UB_FORMER}\n")

    # golden 从 DTYPE-ROUNDED 输入回读计算。
    var_r = np.fromfile("input/input_var.bin", dtype=np_dtype).astype(np.float32)
    accum_r = np.fromfile("input/input_accum.bin", dtype=np_dtype).astype(np.float32)
    linear_r = np.fromfile("input/input_linear.bin", dtype=np_dtype).astype(np.float32)
    grad_r = np.fromfile("input/input_grad.bin", dtype=np_dtype).astype(np.float32)
    lr_r = float(np.array([lr], dtype=np_dtype).astype(np.float32)[0])
    l1_r = float(np.array([l1], dtype=np_dtype).astype(np.float32)[0])
    l2_r = float(np.array([l2], dtype=np_dtype).astype(np.float32)[0])
    lrp_r = float(np.array([lr_power], dtype=np_dtype).astype(np.float32)[0])

    var_out, accum_out, linear_out = compute_golden(
        var_r, accum_r, linear_r, grad_r, lr_r, l1_r, l2_r, lrp_r
    )
    var_out.astype(np_dtype).tofile("output/golden_var_out.bin")
    accum_out.astype(np_dtype).tofile("output/golden_accum_out.bin")
    linear_out.astype(np_dtype).tofile("output/golden_linear_out.bin")

    print(
        f"Generated example data: dtype={dt_name} n={n} dsize={dsize} ubFormer={UB_FORMER} "
        f"scalars(lr={lr},l1={l1},l2={l2},lr_power={lr_power})"
    )
    print(f"  var    = {var.tolist()}")
    print(f"  golden var_out    = {var_out.tolist()}")
    print(f"  golden accum_out  = {accum_out.tolist()}")
    print(f"  golden linear_out = {linear_out.tolist()}")


if __name__ == "__main__":
    main()
