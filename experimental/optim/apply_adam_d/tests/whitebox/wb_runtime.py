#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
"""ApplyAdamD 白盒用例运行时（数据生成 + CPU golden + NPU 比对 + tilingkey 派生）。

白盒执行复用已验证的 kernel 直调真机路径（tests/st/real 的 op_kernel/apply_adam_d.h 内核类
NsApplyAdamD::ApplyAdamD<T,NES>，经 st_real_runner.asc 的 RunCase<T,NES><<<>>> 在真实 NPU 执行）。

数据流（与 tests/st/real/st_real_driver.py 一致，逐步镜像 op_kernel/apply_adam_d.h 的 FP32 内部计算）：
  gen    : 读 S5_mapped_cases_{low,high}.json → 逐 case 生成 dtype 量化输入 + CPU(numpy) FP32-internal golden，
           按 tensors.inputs[*]._data_range 注入数据形态；写 real/data/<id>/{*.bin,golden_*.bin} + real/cases_func.txt。
  verify : 读 real/out/<id>/{var,m,v}.bin（NPU 真机输出）与 golden 比对（spec.yaml 阈值），返回逐 case 结果。

真值源：experimental/optim/apply_adam_d/docs/spec.yaml
  numerical_tolerance.per_dtype（max_relative）: fp32=1.22e-4 / fp16=9.77e-4 / bf16=7.81e-3
  math_semantics.formula（nesterov 分母用更新后 v_new）
"""
import json
import os

import numpy as np
import ml_dtypes

HERE = os.path.dirname(os.path.abspath(__file__))
REAL = os.path.join(HERE, "real")
DATA = os.path.join(REAL, "data")
OUT = os.path.join(REAL, "out")
CASES_FUNC = os.path.join(REAL, "cases_func.txt")

NP_DT = {"float16": np.float16, "bfloat16": ml_dtypes.bfloat16, "float32": np.float32}
DT_CODE = {"float16": 0, "bfloat16": 1, "float32": 2}  # st_real_runner.asc dispatch code

# spec.yaml numerical_tolerance.per_dtype（max_relative）
RTOL = {"float32": 1.220703125e-04, "float16": 9.765625e-04, "bfloat16": 7.8125e-03}
ATOL = {"float32": 1.220703125e-04, "float16": 9.765625e-04, "bfloat16": 7.8125e-03}

# TilingKey = C_DT(D_T) + (USE_NESTEROV << 8) ；C_DT: FLOAT=0, FLOAT16=1, BF16=27（见 INTEGRATION_REPORT §2）
C_DT = {"float32": 0, "float16": 1, "bfloat16": 27}


def tiling_key(dtype, use_nesterov):
    return C_DT[dtype] + (256 if use_nesterov else 0)


# 4 个主张量的 normal 取值域（role 相关；v 为二阶矩 variance，恒 >= 0）
NORMAL_RANGE = {"var": (-1.0, 1.0), "m": (-0.1, 0.1), "v": (0.0, 0.1), "grad": (-0.1, 0.1)}
# extreme 量级按 dtype 取有限大值（fp16 控制在不触发 cast 溢出歧义的范围内）
EXTREME_MAG = {"float16": 1.0e2, "bfloat16": 1.0e3, "float32": 1.0e4}
NEAR_ZERO = 9.765625e-04  # 2^-10，fp16/bf16/fp32 均为正常数（避开 fp16 次正规风险）
TINY_POS = 1.0e-3
SUPPORTED_DR = {"normal", "zero", "all_ones", "tiny_pos", "near_zero", "extreme",
                "negative", "with_inf", "with_nan"}


def case_seed(case_id):
    h = 1469598103934665603
    for c in case_id.encode():
        h ^= c
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h & 0x7FFFFFFF


def shape_size(shape):
    n = 1
    for d in shape:
        n *= int(d)
    return n


def gen_tensor(role, n, dr, dtype, rs):
    """按 role + data_range 生成 n 元素张量（fp64 中间），最后量化到 dtype。v 角色恒 >=0。"""
    np_dt = NP_DT[dtype]
    if n == 0:
        return np.zeros(0, dtype=np_dt)
    lo, hi = NORMAL_RANGE[role]
    base = rs.uniform(lo, hi, size=n)
    if dr == "normal":
        arr = base
    elif dr == "zero":
        arr = np.zeros(n)
    elif dr == "all_ones":
        arr = np.ones(n)
    elif dr == "tiny_pos":
        arr = np.full(n, TINY_POS)
    elif dr == "near_zero":
        arr = np.full(n, NEAR_ZERO)
        if role != "v":
            sign = np.where(rs.uniform(size=n) < 0.5, -1.0, 1.0)
            arr = arr * sign
    elif dr == "extreme":
        mag = EXTREME_MAG[dtype]
        arr = rs.uniform(-mag, mag, size=n)
    elif dr == "negative":
        arr = -np.abs(base) - 0.01
    elif dr == "with_inf":
        arr = base.copy()
        arr[0] = np.inf
    elif dr == "with_nan":
        arr = base.copy()
        arr[0] = np.nan
    else:
        raise ValueError("unsupported data_range: %s" % dr)
    # v 角色（二阶矩 variance）语义恒 >= 0：仅对可能产生负值的形态取绝对值，
    # 保持 NaN/Inf 注入语义（NaN/Inf 不是负数，无需处理）。
    if role == "v" and dr in ("normal", "extreme", "negative", "near_zero"):
        arr = np.abs(arr)
    return arr.astype(np_dt)


def gen_scalar(value, dtype):
    return np.array([value], dtype=NP_DT[dtype])


def golden_fp32(var, m, v, grad, b1p, b2p, lr, b1, b2, eps, nes):
    """逐步镜像 op_kernel/apply_adam_d.h FP32 内部计算（两分支分母均用更新后 v_new）。
    所有量已为 dtype 量化后升 fp32（与 kernel Cast-up 一致）。"""
    one = np.float32(1.0)
    lr_t = np.float32(lr * np.sqrt(one - b2p) / (one - b1p))
    m_new = np.float32(b1) * m + (one - np.float32(b1)) * grad
    v_new = np.float32(b2) * v + (one - np.float32(b2)) * (grad * grad)
    if nes:
        num = m_new * np.float32(b1) + (one - np.float32(b1)) * grad
    else:
        num = m_new
    var_new = var - lr_t * num / (np.float32(eps) + np.sqrt(v_new))
    return var_new, m_new, v_new


def _case_inputs(case):
    """从 case 解析 (dtype, nes, shape, n, 4 张量 data_range, 6 标量值)。"""
    p = case["params"]
    dtype = p["dtype"]
    nes = 1 if p["use_nesterov"] else 0
    shape = list(p["shape"])
    n = shape_size(shape) if shape else 0
    dr = {name: case["tensors"]["inputs"][name]["_data_range"] for name in ("var", "m", "v", "grad")}
    scalars = {k: float(p[k]) for k in ("beta1_power", "beta2_power", "lr", "beta1", "beta2", "epsilon")}
    return dtype, nes, shape, n, dr, scalars


def gen_case(case):
    """生成单 case 的 dtype 量化输入 + golden，写 real/data/<id>/。返回 (cid, dt_code, nes, n)。"""
    cid = case["id"]
    dtype, nes, shape, n, dr, sc = _case_inputs(case)
    np_dt = NP_DT[dtype]
    rs = np.random.RandomState(case_seed(cid))

    var = gen_tensor("var", n, dr["var"], dtype, rs)
    m = gen_tensor("m", n, dr["m"], dtype, rs)
    v = gen_tensor("v", n, dr["v"], dtype, rs)
    grad = gen_tensor("grad", n, dr["grad"], dtype, rs)
    b1p = gen_scalar(sc["beta1_power"], dtype)
    b2p = gen_scalar(sc["beta2_power"], dtype)
    lr = gen_scalar(sc["lr"], dtype)
    b1 = gen_scalar(sc["beta1"], dtype)
    b2 = gen_scalar(sc["beta2"], dtype)
    eps = gen_scalar(sc["epsilon"], dtype)

    d = os.path.join(DATA, cid)
    os.makedirs(d, exist_ok=True)
    var.tofile(os.path.join(d, "var.bin"))
    m.tofile(os.path.join(d, "m.bin"))
    v.tofile(os.path.join(d, "v.bin"))
    grad.tofile(os.path.join(d, "grad.bin"))
    b1p.tofile(os.path.join(d, "beta1_power.bin"))
    b2p.tofile(os.path.join(d, "beta2_power.bin"))
    lr.tofile(os.path.join(d, "lr.bin"))
    b1.tofile(os.path.join(d, "beta1.bin"))
    b2.tofile(os.path.join(d, "beta2.bin"))
    eps.tofile(os.path.join(d, "epsilon.bin"))

    if n == 0:
        gv = gm = gvv = np.zeros(0, dtype=np_dt)
    else:
        gv32, gm32, gvv32 = golden_fp32(
            var.astype(np.float32), m.astype(np.float32), v.astype(np.float32),
            grad.astype(np.float32),
            float(b1p.astype(np.float32)[0]), float(b2p.astype(np.float32)[0]),
            float(lr.astype(np.float32)[0]), float(b1.astype(np.float32)[0]),
            float(b2.astype(np.float32)[0]), float(eps.astype(np.float32)[0]), nes)
        gv = gv32.astype(np_dt)
        gm = gm32.astype(np_dt)
        gvv = gvv32.astype(np_dt)
    gv.tofile(os.path.join(d, "golden_var.bin"))
    gm.tofile(os.path.join(d, "golden_m.bin"))
    gvv.tofile(os.path.join(d, "golden_v.bin"))
    return cid, DT_CODE[dtype], nes, n


def gen_all(cases):
    os.makedirs(DATA, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    lines = []
    for case in cases:
        cid, code, nes, n = gen_case(case)
        lines.append(f"{cid} {code} {nes} {n}")
    with open(CASES_FUNC, "w") as f:
        f.write("\n".join(lines) + "\n")
    return len(lines)


def compare(golden, actual, rtol, atol):
    """spec.yaml 精度判据（float_compute_community；MERE/MARE + 组合容差 + NaN/Inf 结构一致）。"""
    if golden.shape != actual.shape:
        return False, float("inf"), float("inf"), float("inf")
    if golden.size == 0:
        return True, 0.0, 0.0, 0.0
    g = golden.astype(np.float64)
    a = actual.astype(np.float64)
    gn, an = np.isnan(g), np.isnan(a)
    gi, ai = np.isinf(g), np.isinf(a)
    if not np.array_equal(gn, an):
        return False, float("inf"), float("inf"), float("inf")
    if not (np.array_equal(gi, ai) and np.array_equal(np.signbit(g) & gi, np.signbit(a) & ai)):
        return False, float("inf"), float("inf"), float("inf")
    mask = ~(gn | gi)
    if not np.any(mask):
        return True, 0.0, 0.0, 0.0
    gm, am = g[mask], a[mask]
    absd = np.abs(am - gm)
    rel = absd / (np.abs(gm) + 1e-7)
    mere = float(np.mean(rel))
    mare = float(np.max(rel))
    max_abs = float(np.max(absd))
    within = bool(np.all(absd <= atol + rtol * np.abs(gm)))
    return (mere < rtol and within), mere, mare, max_abs


def verify_case(case):
    """比对单 case 的 NPU 输出 vs golden。返回 dict(case_id,status,route,mere,mare,key,note)。"""
    cid = case["id"]
    dtype, nes, shape, n, dr, sc = _case_inputs(case)
    np_dt = NP_DT[dtype]
    rtol, atol = RTOL[dtype], ATOL[dtype]
    key = tiling_key(dtype, nes)
    d = os.path.join(DATA, cid)
    o = os.path.join(OUT, cid)
    if n <= 0:
        return dict(case_id=cid, status="passed", route="st_real", mere=0.0, mare=0.0,
                    key=key, dtype=dtype, use_nesterov=bool(nes),
                    note="empty_tensor(returns_empty) on NPU")
    ok_all = True
    meres, mares, notes = [], [], []
    for name in ("var", "m", "v"):
        gpath = os.path.join(d, f"golden_{name}.bin")
        opath = os.path.join(o, f"{name}.bin")
        if not os.path.exists(opath):
            ok_all = False
            meres.append(float("inf"))
            mares.append(float("inf"))
            notes.append(f"{name}:NPU_OUT_MISSING")
            continue
        gold = np.fromfile(gpath, dtype=np_dt)
        act = np.fromfile(opath, dtype=np_dt)
        ok, mere, mare, mabs = compare(gold, act, rtol, atol)
        ok_all = ok_all and ok
        meres.append(mere)
        mares.append(mare)
        notes.append(f"{name}:max_rel={mare:.2e} max_abs={mabs:.2e}{'' if ok else ' FAIL'}")
    return dict(case_id=cid, status="passed" if ok_all else "failed", route="st_real",
                mere=max(meres), mare=max(mares), key=key, dtype=dtype, use_nesterov=bool(nes),
                note=f"dtype={dtype} dr={dr} nes={nes} rtol={rtol:.2e} | " + " ".join(notes))


def load_cases(cases_file):
    with open(cases_file) as f:
        return json.load(f)["cases"]


# 复用 tests/st/real 已编译的 kernel 直调真机 runner（NsApplyAdamD::ApplyAdamD<T,NES> 经 RunCase<<<>>>）
DEFAULT_BINARY = os.path.normpath(os.path.join(HERE, "..", "st", "real", "build", "aad_st_real"))


def run_npu(binary=DEFAULT_BINARY):
    """逐 case 在真实 NPU 上 kernel 直调执行（读 real/cases_func.txt + real/data，写 real/out）。"""
    import subprocess
    if not os.path.exists(binary):
        raise FileNotFoundError(
            "kernel 直调 runner 未找到: %s（先在 tests/st/real 执行 run_real.sh 编译）" % binary)
    os.makedirs(OUT, exist_ok=True)
    proc = subprocess.run([binary, REAL], capture_output=True, text=True)
    return proc.returncode, proc.stdout + proc.stderr
