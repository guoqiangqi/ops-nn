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
# CSV-driven ST data generation — writes input/output bins + meta.txt for ONE
# materialised design-CSV row, then computes the CPU golden (scripts/golden.py)
# from the dtype-rounded inputs. Consumed by run_all_cases.py which then launches
# the PRODUCTION RegBase kernel (pta/op_host/apply_ftrl_launch.asc) on real NPU.
#
# The prebuilt `case` dict (from csv_case.build_row_case) is passed in-process, so
# there is no re-parse drift between generation and verification.
# ============================================================================

import os
import numpy as np
import ml_dtypes

from golden import compute_golden

DT_MAP = {
    "fp32": (np.float32, 4),
    "fp16": (np.float16, 2),
    "bf16": (ml_dtypes.bfloat16, 2),
}


def gen_for_case(case, out_dir="."):
    """Write input/*.bin + output/golden_*.bin + input/meta.txt for `case`.

    Returns dict with n, dtype_short, nonfinite_golden count. EMPTY writes 0-elem
    golden outputs. NEGATIVE cases must NOT reach here (host validation rejects).
    """
    dt_name = case["dtype_short"]
    np_dtype, dsize = DT_MAP[dt_name]
    n = case["exec_numel"]
    ub_former = case["ub_former"]

    idir = os.path.join(out_dir, "input")
    odir = os.path.join(out_dir, "output")
    os.makedirs(idir, exist_ok=True)
    os.makedirs(odir, exist_ok=True)

    def save(name, arr):
        arr.astype(np_dtype).tofile(os.path.join(idir, f"{name}.bin"))

    save("input_var", case["var"])
    save("input_accum", case["accum"])
    save("input_linear", case["linear"])
    save("input_grad", case["grad"])
    np.array([case["lr"]], dtype=np_dtype).tofile(os.path.join(idir, "input_lr.bin"))
    np.array([case["l1"]], dtype=np_dtype).tofile(os.path.join(idir, "input_l1.bin"))
    np.array([case["l2"]], dtype=np_dtype).tofile(os.path.join(idir, "input_l2.bin"))
    np.array([case["lr_power"]], dtype=np_dtype).tofile(
        os.path.join(idir, "input_lr_power.bin")
    )

    with open(os.path.join(idir, "meta.txt"), "w") as f:
        f.write(f"{n}\n{dsize}\n{ub_former}\n")

    if case["check"] == "returns_empty" or n == 0:
        for name in ("var_out", "accum_out", "linear_out"):
            np.zeros((0,), dtype=np_dtype).tofile(
                os.path.join(odir, f"golden_{name}.bin")
            )
        return {"n": 0, "dtype": dt_name, "nonfinite_golden": 0}

    # Golden from the DTYPE-ROUNDED inputs (read them back) — device sees these too.
    var_r = np.fromfile(os.path.join(idir, "input_var.bin"), dtype=np_dtype).astype(
        np.float32
    )
    accum_r = np.fromfile(os.path.join(idir, "input_accum.bin"), dtype=np_dtype).astype(
        np.float32
    )
    linear_r = np.fromfile(
        os.path.join(idir, "input_linear.bin"), dtype=np_dtype
    ).astype(np.float32)
    grad_r = np.fromfile(os.path.join(idir, "input_grad.bin"), dtype=np_dtype).astype(
        np.float32
    )
    lr_r = float(np.array([case["lr"]], dtype=np_dtype).astype(np.float32)[0])
    l1_r = float(np.array([case["l1"]], dtype=np_dtype).astype(np.float32)[0])
    l2_r = float(np.array([case["l2"]], dtype=np_dtype).astype(np.float32)[0])
    lrp_r = float(np.array([case["lr_power"]], dtype=np_dtype).astype(np.float32)[0])

    var_out, accum_out, linear_out = compute_golden(
        var_r, accum_r, linear_r, grad_r, lr_r, l1_r, l2_r, lrp_r
    )

    var_out.astype(np_dtype).tofile(os.path.join(odir, "golden_var_out.bin"))
    accum_out.astype(np_dtype).tofile(os.path.join(odir, "golden_accum_out.bin"))
    linear_out.astype(np_dtype).tofile(os.path.join(odir, "golden_linear_out.bin"))

    nan_ct = int(np.sum(~np.isfinite(var_out)) + np.sum(~np.isfinite(linear_out)))
    return {"n": n, "dtype": dt_name, "nonfinite_golden": nan_ct}
