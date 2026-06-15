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
# ApplyFtrl 白盒 NPU 直调执行库（IMPLEMENTATION_UNDER_TEST = 主线 op_kernel/apply_ftrl.h）
#
# 本算子无 aclnn / 无 torch_npu 等价，NPU 上板经 kernel 直调（tests/st/npu_kernel_direct/
# 的 apply_ftrl_st 二进制，<<<>>> 直接运行主线 op_kernel/apply_ftrl.h 的
# NsApplyFtrl::ApplyFtrl<T,PAD_TAIL,HAS_L1>，与正式构建同一份 kernel 计算源码）。
#
# 每个白盒用例：按 _data_range 生成 8 输入 .bin -> 运行 NPU kernel（route=st_real）->
# 回读三输出 -> 与 numpy fp64 golden（spec.yaml math_semantics.formula）做 IEEE 感知
# + spec 容差比对（近零绝对容差；NaN/Inf 逐元素位置与符号一致；溢出按输出 dtype 量化判定）。
#
# 纯执行库：只生成数据、运行 op_kernel、回读、比对，返回结果 dict；不写任何结果 JSON。
# ============================================================================

import os
import subprocess

import numpy as np
import ml_dtypes

# IMPLEMENTATION_UNDER_TEST: tests/st/npu_kernel_direct runs op_host tiling + op_kernel apply_ftrl.h
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_OP_ROOT = os.path.abspath(os.path.join(_THIS_DIR, "..", ".."))
NPU_DIRECT_DIR = os.path.join(_OP_ROOT, "tests", "st", "npu_kernel_direct")
BUILD_DIR = os.path.join(NPU_DIRECT_DIR, "build")
OP_BIN = "apply_ftrl_st"  # direct-launch driver over op_kernel/apply_ftrl.h
SET_ENV = os.environ.get("ASCEND_SET_ENV", "/usr/local/Ascend/cann-9.0.0/set_env.sh")

NP_DTYPE = {
    "float16": np.float16, "fp16": np.float16,
    "float32": np.float32, "fp32": np.float32,
    "bfloat16": ml_dtypes.bfloat16, "bf16": ml_dtypes.bfloat16,
}
HARNESS_DT = {"float16": "fp16", "fp16": "fp16",
              "float32": "fp32", "fp32": "fp32",
              "bfloat16": "bf16", "bf16": "bf16"}

# dtype -> (read_np_dtype, THRESHOLD, NEAR_ZERO, ATOL) — spec.yaml numerical_tolerance.per_dtype
SPEC_TOL = {
    "fp16": (np.float16, 2.0 ** -10, 2.0e-3, 2.0e-3),
    "bf16": (ml_dtypes.bfloat16, 2.0 ** -7, 2.0e-2, 2.0e-2),
    "fp32": (np.float32, 2.0 ** -13, 1.0e-3, 2.0 ** -13),
}

# tiling key numbering (param_def): key = dtype_idx + padTail*3 + hasL1*6
_DT_IDX = {"fp16": 0, "bf16": 1, "fp32": 2}


def tiling_key(harness_dt, pad_tail, has_l1):
    return _DT_IDX[harness_dt] + int(pad_tail) * 3 + int(has_l1) * 6


def ub_block_size(harness_dt):
    return 8 if harness_dt == "fp32" else 16


def derive_pad_tail(harness_dt, n):
    if n == 0:
        return 0
    return 1 if (n % ub_block_size(harness_dt)) != 0 else 0


def _gen_tensor(role, data_range, n, npdt, rng):
    """Generate one element tensor (var/accum/linear/grad) for a data_range, quantized to npdt."""
    finfo = np.finfo(np.float16 if npdt in (np.float16, ml_dtypes.bfloat16) else np.float32)
    if data_range == "normal":
        if role == "accum":
            base = rng.uniform(0.5, 2.0, n)        # accum > 0 -> Ln well defined
        elif role == "grad":
            base = rng.uniform(-0.5, 0.5, n)
        else:
            base = rng.uniform(-1.0, 1.0, n)
    elif data_range == "zero":
        base = np.zeros(n)
    elif data_range == "all_ones":
        base = np.ones(n)
    elif data_range == "negative":
        base = -np.abs(rng.uniform(0.3, 1.5, n))   # accum<0 -> Ln NaN (singularity test)
    elif data_range == "tiny_pos":
        base = rng.uniform(1e-7, 1e-5, n)
    elif data_range == "near_zero":
        base = rng.uniform(-2e-3, 2e-3, n)
    elif data_range == "extreme":
        m = float(finfo.max) * 0.5
        base = rng.uniform(-m, m, n)
        if role == "accum":
            base = np.abs(base)
    elif data_range == "with_inf":
        base = rng.uniform(-1.0, 1.0, n) if role != "accum" else rng.uniform(0.5, 2.0, n)
        if n > 0:
            k = max(1, n // 16)
            idx = rng.choice(n, size=min(k, n), replace=False)
            signs = rng.choice([np.inf, -np.inf], size=len(idx))
            base[idx] = signs
    elif data_range == "with_nan":
        base = rng.uniform(-1.0, 1.0, n) if role != "accum" else rng.uniform(0.5, 2.0, n)
        if n > 0:
            k = max(1, n // 16)
            idx = rng.choice(n, size=min(k, n), replace=False)
            base[idx] = np.nan
    else:
        raise ValueError(f"unknown data_range {data_range!r}")
    return base.astype(npdt)


def compute_golden(var, accum, linear, grad, lr, l1, l2, lr_power):
    """fp64 reference per spec.yaml math_semantics.formula. Returns (var,accum,linear) fp64."""
    var = var.astype(np.float64); accum = accum.astype(np.float64)
    linear = linear.astype(np.float64); grad = grad.astype(np.float64)
    lr = np.float64(lr); l1 = np.float64(l1); l2 = np.float64(l2); lr_power = np.float64(lr_power)
    with np.errstate(all="ignore"):
        accum_new = accum + grad * grad
        pow_new = accum_new ** (-lr_power)
        pow_old = accum ** (-lr_power)
        linear_t = linear + grad - ((pow_new - pow_old) / lr) * var
        quadratic = pow_new / lr + 2.0 * l2
        x_res = np.sign(linear_t) * l1 - linear_t
        var_new = np.where(np.abs(linear_t) > l1, x_res / quadratic, np.zeros_like(linear_t))
    return var_new, accum_new, linear_t


def _verify_one(actual, golden, out_np_dtype, thr, near_zero, atol):
    """IEEE-aware + spec-tolerance comparison of one output tensor. Returns (ok, info)."""
    a = actual.astype(np.float64)
    g = golden.astype(np.float64)
    if a.size == 0:
        return True, {"empty": True}
    # golden quantized to output dtype captures legitimate overflow-to-inf.
    gq = g.astype(out_np_dtype).astype(np.float64)
    nan_g = np.isnan(g)
    inf_g = np.isinf(gq) | np.isinf(g)
    finite = ~nan_g & ~inf_g

    # NaN positions must match.
    nan_mismatch = int(np.sum(nan_g != np.isnan(a)))
    # Inf positions + sign must match (expected sign from gq where finite-overflow else g).
    exp_inf_sign = np.where(np.isinf(g), np.sign(g), np.sign(gq))
    inf_ok = (np.isinf(a) & (np.sign(a) == exp_inf_sign))
    inf_mismatch = int(np.sum(inf_g & ~inf_ok))

    # finite tolerance with near-zero absolute fallback.
    abs_err = np.abs(a - g)
    rel = np.zeros_like(abs_err)
    far = finite & (np.abs(g) >= near_zero)
    near = finite & (np.abs(g) < near_zero)
    rel[far] = abs_err[far] / (np.abs(g[far]) + 1e-7)
    nz_fail = int(np.sum(near & (abs_err > atol)))
    mere = float(np.mean(rel[finite])) if np.any(finite) else 0.0
    mare = float(np.max(rel[finite])) if np.any(finite) else 0.0

    ok = (nan_mismatch == 0 and inf_mismatch == 0 and nz_fail == 0
          and mere < thr and mare < 10.0 * thr)
    return ok, {
        "empty": False, "n": int(a.size), "mere": mere, "mare": mare,
        "nan_mismatch": nan_mismatch, "inf_mismatch": inf_mismatch,
        "near_zero": int(np.sum(near)), "nz_fail": nz_fail,
        "max_abs": float(np.max(abs_err)) if a.size else 0.0,
    }


def run_case(case, *, seed=2026):
    """Execute one whitebox case on real NPU via op_kernel direct launch. Returns result dict."""
    cid = case.get("case_id") or case.get("id")
    params = case["params"]
    harness_dt = HARNESS_DT[params["dtype"]]
    npdt = NP_DTYPE[params["dtype"]]
    n = int(params["var_totalElements"])
    l1_val = float(params["l1_value"])
    has_l1 = 1  # reachable paths force HAS_L1=1 (host); kernel runtime fast-path when l1==0
    pad_tail = derive_pad_tail(harness_dt, n)
    tk = tiling_key(harness_dt, pad_tail, has_l1)

    ins = case["tensors"]["inputs"]
    ranges = {r: (ins.get(r, {}) or {}).get("_data_range", "normal")
              for r in ("var", "accum", "linear", "grad")}

    inp = os.path.join(BUILD_DIR, "input")
    out = os.path.join(BUILD_DIR, "output")
    os.makedirs(inp, exist_ok=True)
    os.makedirs(out, exist_ok=True)

    rng = np.random.default_rng(seed)
    if n == 0:
        tensors = {r: np.array([], dtype=npdt) for r in ("var", "accum", "linear", "grad")}
    else:
        tensors = {r: _gen_tensor(r, ranges[r], n, npdt, rng)
                   for r in ("var", "accum", "linear", "grad")}
    lr = np.array([0.1], dtype=npdt)
    l1 = np.array([l1_val], dtype=npdt)
    l2 = np.array([0.01], dtype=npdt)
    lr_power = np.array([0.5], dtype=npdt)

    for name, arr in (("var", tensors["var"]), ("accum", tensors["accum"]),
                      ("linear", tensors["linear"]), ("grad", tensors["grad"]),
                      ("lr", lr), ("l1", l1), ("l2", l2), ("lr_power", lr_power)):
        arr.tofile(os.path.join(inp, f"{name}.bin"))

    for f in ("var_out.bin", "accum_out.bin", "linear_out.bin"):
        p = os.path.join(out, f)
        if os.path.exists(p):
            os.remove(p)

    cmd = (f"source {SET_ENV} >/dev/null 2>&1; "
           f"./{OP_BIN} {harness_dt} {n} {pad_tail} {has_l1}")
    proc = subprocess.run(["bash", "-lc", cmd], cwd=BUILD_DIR,
                          capture_output=True, text=True, timeout=600)
    run_ok = proc.returncode == 0

    # Record the tiling key of the kernel template instance actually launched on NPU
    # (op_kernel apply_ftrl<T,PAD_TAIL,HAS_L1>), for Step 6c tiling-key coverage.
    log_path = os.environ.get("WB_TILINGKEY_LOG")
    if log_path and run_ok:
        with open(log_path, "a") as lf:
            lf.write(f"[apply_ftrl][{cid}] op_kernel apply_ftrl Tiling Key: {tk}\n")

    result = {"case_id": cid, "route": "st_real", "tiling_key": tk,
              "harness": {"dtype": harness_dt, "N": n, "padTail": pad_tail, "hasL1": has_l1},
              "data_range": ranges, "outputs": {}}
    if not run_ok:
        result["status"] = "failed"
        result["error"] = (proc.stderr or proc.stdout)[-500:]
        return result

    if n == 0:
        # empty tensor: kernel short-circuits; outputs are 0-byte files -> pass.
        for o in ("var_out.bin", "accum_out.bin", "linear_out.bin"):
            p = os.path.join(out, o)
            if not os.path.exists(p):
                result["status"] = "failed"
                result["error"] = f"missing output {o}"
                return result
        result["status"] = "passed"
        result["outputs"] = {"var": {"empty": True}, "accum": {"empty": True},
                             "linear": {"empty": True}}
        return result

    g_var, g_accum, g_linear = compute_golden(
        tensors["var"], tensors["accum"], tensors["linear"], tensors["grad"],
        lr[0], l1[0], l2[0], lr_power[0])
    read_dt, thr, near_zero, atol = SPEC_TOL[harness_dt]

    items = [("var", "var_out.bin", g_var), ("accum", "accum_out.bin", g_accum),
             ("linear", "linear_out.bin", g_linear)]
    all_ok = True
    for name, fn, gold in items:
        actual = np.fromfile(os.path.join(out, fn), dtype=read_dt)
        if actual.size != gold.size:
            all_ok = False
            result["outputs"][name] = {"error": f"size {actual.size} vs {gold.size}"}
            continue
        ok, info = _verify_one(actual, gold, read_dt, thr, near_zero, atol)
        all_ok &= ok
        info["ok"] = ok
        result["outputs"][name] = info

    result["status"] = "passed" if all_ok else "failed"
    return result
