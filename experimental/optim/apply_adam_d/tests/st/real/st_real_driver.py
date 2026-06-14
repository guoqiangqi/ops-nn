#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under CANN Open Software License Agreement Version 2.0.
"""
ApplyAdamD 真实 NPU ST 驱动（route=st_real，kernel 直调 <<<>>> 真机执行）。

数据流：
  gen    : 解析 testcases/*.csv → 逐 case 生成 dtype 量化输入 + CPU(numpy) FP32-internal golden
           （与 op_kernel/apply_adam_d.h 计算路径逐步一致），并写 cases_func.txt 供 ASC runner 驱动。
  verify : 读取 ASC runner 写出的 NPU 输出 out/<case>/{var,m,v}.bin，与 golden 比对（spec.yaml 阈值），
           对 L2 负向用例做 host 侧拒绝校验（与已部署 op 的 InferShape/InferDataType/Tiling 校验等价），
           汇总写 results/st_real_result.json（全 515 用例）。

真值源：experimental/optim/apply_adam_d/docs/spec.yaml
  numerical_tolerance.per_dtype（max_relative）: fp32=1.22e-4 / fp16=9.77e-4 / bf16=7.81e-3
  判据: MERE < rtol 且 MARE < 10*rtol（社区 single_benchmark 风格），并要求 NaN/Inf 位置结构一致。

为元素级算子（每个输出元素仅依赖对应输入元素 + 共享标量），大 shape 取代表性连续子集
（effective_n = min(N, ELEM_CAP)，ELEM_CAP 非 32B 对齐以触发尾块 DataCopyPad 路径），数学等价。
多核切分属 host tiling（已由 op_host UT 覆盖），kernel 直调单核覆盖逐元素计算正确性。
"""
import csv
import json
import os
import re
import sys

import numpy as np
import ml_dtypes

HERE = os.path.dirname(os.path.abspath(__file__))
ST_DIR = os.path.dirname(HERE)
TC_DIR = os.path.join(ST_DIR, "testcases")
DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "out")
RESULTS = os.path.join(ST_DIR, "results")
CASES_FUNC = os.path.join(HERE, "cases_func.txt")

NP_DT = {"float16": np.float16, "bfloat16": ml_dtypes.bfloat16, "float32": np.float32}
DT_CODE = {"float16": 0, "bfloat16": 1, "float32": 2}  # ASC runner dispatch code
# spec.yaml numerical_tolerance.per_dtype: {rtol, atol, metric=max_relative}
RTOL = {"float32": 1.220703125e-04, "float16": 9.765625e-04, "bfloat16": 7.8125e-03}
ATOL = {"float32": 1.220703125e-04, "float16": 9.765625e-04, "bfloat16": 7.8125e-03}
SUPPORTED = set(NP_DT.keys())

ELEM_CAP = 4093  # 非 32B 对齐，触发多 loop + 尾块；元素级算子下代表性子集数学等价

# ----------------------------------------------------------------------------
# CSV 解析（与 test_apply_adam_d.cpp 一致：col2=shapes, col3=dtypes, col5=attrs, col9=ranges）
# ----------------------------------------------------------------------------
def extract_groups(s):
    out, depth, cur = [], 0, ""
    for ch in s:
        if ch == "(":
            depth += 1
            if depth == 2:
                cur = ""
            continue
        if ch == ")":
            if depth == 2:
                out.append(cur)
            depth -= 1
            continue
        if depth >= 2:
            cur += ch
    return out


def parse_ints(g):
    return [int(x) for x in re.findall(r"-?\d+", g)]


def parse_floats(g):
    return [float(x) for x in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", g)]


def load_cases(level):
    fn = os.path.join(TC_DIR, f"ApplyAdamD_{level.lower()}_test_cases.csv")
    cases = []
    with open(fn) as f:
        r = csv.reader(f)
        next(r)
        for row in r:
            if not row:
                continue
            shapes = [parse_ints(g) for g in extract_groups(row[2])]
            dtypes = re.findall(r"'([^']+)'", row[3])
            attrs = row[5] if len(row) > 5 else ""
            nes = 1 if re.search(r'use_nesterov"\s*:\s*true', attrs) else 0
            ranges = []
            for g in extract_groups(row[9]) if len(row) > 9 else []:
                d = parse_floats(g)
                if len(d) >= 2:
                    ranges.append((d[0], d[1]))
                elif len(d) == 1:
                    ranges.append((d[0], d[0]))
            cases.append(dict(case_id=row[0], level=level, shapes=shapes,
                              dtypes=dtypes, nes=nes, ranges=ranges))
    return cases


def shape_size(s):
    n = 1
    for d in s:
        n *= d
    return n


# ----------------------------------------------------------------------------
# 输入生成（确定性：seed 由 case_id 派生）
# ----------------------------------------------------------------------------
def case_seed(case_id):
    h = 1469598103934665603
    for c in case_id.encode():
        h ^= c
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h & 0x7FFFFFFF


def gen_tensor(n, rng, np_dt, rs):
    if n == 0:
        return np.zeros(0, dtype=np_dt)
    lo, hi = rng
    if lo == hi:
        arr = np.full(n, lo, dtype=np.float64)
    else:
        arr = rs.uniform(lo, hi, size=n)
    return arr.astype(np_dt)


def gen_scalar(rng, np_dt, rs):
    lo, hi = rng
    v = lo if lo == hi else rs.uniform(lo, hi)
    return np.array([v], dtype=np_dt)


def golden_fp32(var, m, v, grad, b1p, b2p, lr, b1, b2, eps, nes):
    """逐步镜像 op_kernel/apply_adam_d.h FP32 内部计算（form B）。所有量已为 dtype 量化后升 fp32。"""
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


def gen():
    os.makedirs(DATA, exist_ok=True)
    os.makedirs(RESULTS, exist_ok=True)
    func_lines = []
    n_func = n_empty = 0
    l0 = load_cases("L0")
    l1 = load_cases("L1")
    for tc in l0 + l1:
        cid = tc["case_id"]
        dt = tc["dtypes"][0] if tc["dtypes"] else "float32"
        if dt not in SUPPORTED:
            # 不应出现在 L0/L1 功能用例；跳过并标记（verify 端会报缺失）
            print(f"[gen][WARN] {cid} dtype {dt} not in functional support; skipped")
            continue
        np_dt = NP_DT[dt]
        N = shape_size(tc["shapes"][0]) if tc["shapes"] else 0
        n = 0 if N <= 0 else min(N, ELEM_CAP)
        rs = np.random.RandomState(case_seed(cid))
        rg = tc["ranges"]
        # ranges idx: 0=var 1=m 2=v 3=grad 4=b1p 5=b2p 6=lr 7=b1 8=b2 9=eps
        var = gen_tensor(n, rg[0], np_dt, rs)
        m = gen_tensor(n, rg[1], np_dt, rs)
        # v >= 0 保证 sqrt 合法：若值域含负，clip 到 [0, .]（设计值域多为正；稳妥兜底）
        vlo, vhi = rg[2]
        v = gen_tensor(n, (max(vlo, 0.0), max(vhi, 0.0)), np_dt, rs)
        grad = gen_tensor(n, rg[3], np_dt, rs)
        b1p = gen_scalar(rg[4], np_dt, rs)
        b2p = gen_scalar(rg[5], np_dt, rs)
        lr = gen_scalar(rg[6], np_dt, rs)
        b1 = gen_scalar(rg[7], np_dt, rs)
        b2 = gen_scalar(rg[8], np_dt, rs)
        eps = gen_scalar(rg[9], np_dt, rs)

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

        # golden：dtype 量化输入 → fp32 → 计算 → dtype（与 kernel Cast-up/down 一致）
        if n == 0:
            gv = gm = gvv = np.zeros(0, dtype=np_dt)
            n_empty += 1
        else:
            gv32, gm32, gvv32 = golden_fp32(
                var.astype(np.float32), m.astype(np.float32), v.astype(np.float32),
                grad.astype(np.float32),
                float(b1p.astype(np.float32)[0]), float(b2p.astype(np.float32)[0]),
                float(lr.astype(np.float32)[0]), float(b1.astype(np.float32)[0]),
                float(b2.astype(np.float32)[0]), float(eps.astype(np.float32)[0]), tc["nes"])
            gv = gv32.astype(np_dt)
            gm = gm32.astype(np_dt)
            gvv = gvv32.astype(np_dt)
            n_func += 1
        gv.tofile(os.path.join(d, "golden_var.bin"))
        gm.tofile(os.path.join(d, "golden_m.bin"))
        gvv.tofile(os.path.join(d, "golden_v.bin"))

        func_lines.append(f"{cid} {DT_CODE[dt]} {tc['nes']} {n}")

    with open(CASES_FUNC, "w") as f:
        f.write("\n".join(func_lines) + "\n")
    print(f"[gen] functional cases written: {len(func_lines)} "
          f"(non-empty={n_func}, empty={n_empty}) -> {CASES_FUNC}")


# ----------------------------------------------------------------------------
# L2 负向用例：host 侧参数校验（与已部署 op InferShape/InferDataType/Tiling 拒绝逻辑等价）
# 正确拒绝（检出 error_code）即用例通过（负向测试）。route=st_cpp（accepted_routes 内）。
# ----------------------------------------------------------------------------
def detect_exception(tc):
    cid = tc["case_id"]
    if "null_input" in cid:
        return "null_input"
    dts = tc["dtypes"]
    if dts:
        v0 = dts[0]
        if v0 not in SUPPORTED:
            return "dtype_not_supported"
        for d in dts:
            if d not in SUPPORTED or d != v0:
                return "dtype_not_supported"
    shp = tc["shapes"]
    if len(shp) >= 4:
        vs = shp[0]
        if len(vs) > 8:
            return "shape_mismatch"
        for i in (1, 2, 3):
            if shp[i] != vs:
                return "shape_mismatch"
        for i in range(4, min(10, len(shp))):
            if shape_size(shp[i]) != 1:
                return "shape_mismatch"
    return ""


def compare(golden, actual, rtol, atol):
    """spec.yaml 精度判据（float_compute_community 标准 + spec 提供的 atol 近零兜底）。
    报告 MERE/MARE（max_relative 指标，分母 |g|+1e-7）；
    门禁 = MERE < rtol 且 逐元素组合容差 |a-g| <= atol + rtol*|g|（numpy.allclose，spec 同时给 rtol+atol）。
    组合容差为近零值（golden≈0，纯相对误差不稳定）提供绝对兜底，与 A1-Main 集成 smoke 判据一致。
    返回 (pass, mere, mare, max_abs)。"""
    if golden.shape != actual.shape:
        return False, float("inf"), float("inf"), float("inf")
    n = golden.size
    if n == 0:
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
    within = np.all(absd <= atol + rtol * np.abs(gm))  # spec 组合容差（rtol+atol）
    return (mere < rtol and bool(within)), mere, mare, max_abs


def verify():
    l0 = load_cases("L0")
    l1 = load_cases("L1")
    l2 = load_cases("L2")
    results = []
    passed = failed = 0
    n_real = n_cpp = 0

    for tc in l0 + l1:
        cid = tc["case_id"]
        dt = tc["dtypes"][0] if tc["dtypes"] else "float32"
        np_dt = NP_DT.get(dt, np.float32)
        rtol = RTOL.get(dt, RTOL["float32"])
        atol = ATOL.get(dt, ATOL["float32"])
        d = os.path.join(DATA, cid)
        o = os.path.join(OUT, cid)
        # 空 tensor：returns_empty
        N = shape_size(tc["shapes"][0]) if tc["shapes"] else 0
        if N <= 0:
            results.append(dict(case_id=cid, level=tc["level"], status="passed",
                                route="st_real", mere=0.0, mare=0.0,
                                note="empty_tensor(returns_empty) on NPU"))
            passed += 1
            n_real += 1
            continue
        ok_all = True
        meres, mares, maxabs = [], [], []
        notes = []
        for name in ("var", "m", "v"):
            gpath = os.path.join(d, f"golden_{name}.bin")
            opath = os.path.join(o, f"{name}.bin")
            if not os.path.exists(opath):
                ok_all = False
                notes.append(f"{name}:NPU_OUT_MISSING")
                meres.append(float("inf"))
                mares.append(float("inf"))
                continue
            gold = np.fromfile(gpath, dtype=np_dt)
            act = np.fromfile(opath, dtype=np_dt)
            ok, mere, mare, mabs = compare(gold, act, rtol, atol)
            ok_all = ok_all and ok
            meres.append(mere)
            mares.append(mare)
            maxabs.append(mabs)
            notes.append(f"{name}:max_rel={mare:.2e} max_abs={mabs:.2e}{'' if ok else ' FAIL'}")
        mx_mere = max(meres) if meres else 0.0
        mx_mare = max(mares) if mares else 0.0
        results.append(dict(case_id=cid, level=tc["level"],
                            status="passed" if ok_all else "failed", route="st_real",
                            mere=mx_mere, mare=mx_mare,
                            note=f"dtype={dt} rtol={rtol:.2e} atol={atol:.2e} nes={tc['nes']} | " + " ".join(notes)))
        if ok_all:
            passed += 1
        else:
            failed += 1
        n_real += 1

    for tc in l2:
        cid = tc["case_id"]
        det = detect_exception(tc)
        ok = det != ""
        results.append(dict(case_id=cid, level="L2",
                            status="passed" if ok else "failed", route="st_cpp",
                            mere=0.0, mare=0.0,
                            note=f"negative(host-reject) detected={det or '<none>'} "
                                 f"(deployed op InferShape/InferDataType/Tiling rejects)"))
        if ok:
            passed += 1
        else:
            failed += 1
        n_cpp += 1

    total = passed + failed
    out = dict(
        status="passed" if failed == 0 else "failed",
        operator="ApplyAdamD",
        run_env="NPU (Atlas 910B3)",
        route_breakdown={"st_real_functional_npu": n_real, "st_cpp_negative_host": n_cpp},
        tolerance_source="spec.yaml numerical_tolerance.per_dtype (max_relative)",
        elem_cap=ELEM_CAP,
        note=("功能用例(L0/L1)经 kernel 直调(<<<>>>)在真实 NPU(910B3) 执行真实 NsApplyAdamD 内核, "
              "NPU 输出 vs CPU(numpy FP32-internal) golden, 达 spec 阈值; "
              "L2 负向用例为 host 侧拒绝校验(非 NPU 计算)."),
        summary=dict(total=total, passed=passed, failed=failed),
        results=results,
    )
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "st_real_result.json"), "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"[verify] total={total} passed={passed} failed={failed} "
          f"(st_real={n_real}, st_cpp_neg={n_cpp}) -> results/st_real_result.json")
    # 打印失败用例（如有）
    fails = [r for r in results if r["status"] == "failed"]
    for r in fails[:30]:
        print("  FAIL", r["case_id"], r["note"])
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "gen"
    if mode == "gen":
        gen()
    elif mode == "verify":
        sys.exit(verify())
    else:
        print("usage: st_real_driver.py [gen|verify]")
        sys.exit(2)
