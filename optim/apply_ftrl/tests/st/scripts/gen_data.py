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
# Test data generation — ApplyFtrl kernel-direct ST harness (per-case × per-dtype).
# ----------------------------------------------------------------------------
#   Usage:  python3 gen_data.py <case_id> <fp32|fp16|bf16>
#
#   Writes into ./input/ :  input_var/accum/linear/grad.bin (dtype-sized) +
#                           input_lr/l1/l2/lr_power.bin (size-1 scalars) +
#                           meta.txt (n, dtype-size-bytes, ubFormer).
#   Writes into ./output/:  golden_var_out/accum_out/linear_out.bin (dtype-sized).
#
#   Golden is computed from the DTYPE-ROUNDED inputs (read back from disk) so the
#   CPU golden sees exactly the values the kernel sees on device. Case registry
#   and golden live in scripts/{cases.py, golden.py}.
# ============================================================================

import sys
import os
import numpy as np
import ml_dtypes

from golden import compute_golden
from cases import build_inputs, CHECK_EMPTY

DT_MAP = {
    "fp32": (np.float32, 4),
    "fp16": (np.float16, 2),
    "bf16": (ml_dtypes.bfloat16, 2),
}


def main():
    if len(sys.argv) < 3 or sys.argv[2] not in DT_MAP:
        print("Usage: python3 gen_data.py <case_id> <fp32|fp16|bf16>")
        sys.exit(2)
    case_id = sys.argv[1]
    dt_name = sys.argv[2]
    np_dtype, dsize = DT_MAP[dt_name]

    os.makedirs("input", exist_ok=True)
    os.makedirs("output", exist_ok=True)

    var, accum, linear, grad, lr, l1, l2, lr_power, n, ub_former, check = build_inputs(
        case_id
    )

    def save(name, arr):
        arr.astype(np_dtype).tofile(f"input/{name}.bin")

    save("input_var", var)
    save("input_accum", accum)
    save("input_linear", linear)
    save("input_grad", grad)

    np.array([lr], dtype=np_dtype).tofile("input/input_lr.bin")
    np.array([l1], dtype=np_dtype).tofile("input/input_l1.bin")
    np.array([l2], dtype=np_dtype).tofile("input/input_l2.bin")
    np.array([lr_power], dtype=np_dtype).tofile("input/input_lr_power.bin")

    with open("input/meta.txt", "w") as f:
        f.write(f"{n}\n{dsize}\n{ub_former}\n")

    # Empty tensor: no elements -> golden is empty too; harness skips writeback compare.
    if check == CHECK_EMPTY or n == 0:
        for name in ("var_out", "accum_out", "linear_out"):
            np.zeros((0,), dtype=np_dtype).tofile(f"output/golden_{name}.bin")
        print(
            f"Generated ST data: case={case_id} dtype={dt_name} n={n} (empty) ubFormer={ub_former}"
        )
        return

    # Golden from the DTYPE-ROUNDED inputs (read them back).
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

    nan_ct = int(np.sum(~np.isfinite(var_out)) + np.sum(~np.isfinite(linear_out)))
    print(
        f"Generated ST data: case={case_id} dtype={dt_name} n={n} dsize={dsize} "
        f"ubFormer={ub_former} scalars(lr={lr},l1={l1},l2={l2},lr_power={lr_power}) "
        f"nonfinite_golden={nan_ct}"
    )


if __name__ == "__main__":
    main()
