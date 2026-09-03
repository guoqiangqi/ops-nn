#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

WHITEBOX_DIR = Path(__file__).resolve().parent
OP_DIR = WHITEBOX_DIR.parents[1]
OPERATOR_DIR = WHITEBOX_DIR.parents[1]
DIRECT_INVOKE_DIR = OPERATOR_DIR / "tests" / "st" / "direct_invoke"
ASSETS_DIR = OPERATOR_DIR / "tests" / "assets"
RESULTS_DIR = WHITEBOX_DIR / "results"
KERNEL_SAMPLE_DIR = WHITEBOX_DIR / "kernel_sample"

sys.path.insert(0, str(ASSETS_DIR))
from golden import compute_golden_fp64  # noqa: E402  (独立参考实现，路径注入在前)

# ---- 平台真值（S2P2_param_def.json / S2P2_dim_spec.json：DAV_3510 / ASCEND950PR） ----
PLATFORM_UB_SIZE_BYTES = 248 * 1024  # 248KB（结构层真值来源：S2P2_dim_spec）
UB_RESERVED = 8 * 1024  # l2_normalize_tiling.cpp UB_RESERVED
UB_BUDGET = PLATFORM_UB_SIZE_BYTES - UB_RESERVED  # 240KB
AR_ROW_ALIGN_2VL = 128  # 2 * VL 行对齐（fp32 lanes）
VL_FP32 = 64
REDUCE_TMPBUF_MIN = 4096
FP16_MAX = 65504.0

# camodel 仿真器运行时上报的 UB（与结构层 248KB 不同：仿真环境 216KB；
# AR 子路由在运行时由 binary 内部阈值二次判定，exit 2 自动回落，见 run_kernel_case）
CANN_DEFAULT = "/workspace/cannbot-debug/L2Normalize/Ascend/cann-9.2.0"
CAMODEL_REL = "tools/simulator/Ascend950PR_9599/camodel"

# spec numerical_tolerance.per_dtype 真值源（与 tests/st/direct_invoke/scripts/run_st_kernel_level.py 同口径）
TOL = {
    "float16": {"rtol": 0.001953125, "atol": 0.001953125, "ratio": 0.99, "limit": 0.1},
    "float32": {
        "rtol": 0.0009765625,
        "atol": 0.0000152587890625,
        "ratio": 0.99,
        "limit": 0.01,
    },
}

TILING_MODE_BY_KEY = {
    1: "EMPTY",
    256: "ELEWISE",
    513: "AR_FULLLOAD",
    769: "AR_SPLIT_D",
    1025: "ARA_STRIDED",
    1281: "MULTI_SEG",
}

FINITE_PATTERNS = {
    "normal",
    "zero",
    "extreme",
    "negative",
    "tiny_pos",
    "all_ones",
    "near_zero",
}
NON_FINITE_PATTERNS = {"with_inf", "with_nan"}


# ======================================================================================================
# 1. 主线 host tiling 判定逻辑复刻（op_host/arch35/l2_normalize_tiling.cpp）
# ======================================================================================================


def _ceil_div(a: int, b: int) -> int:
    return -(-a // b)


def _ceil_align(x: int, align: int) -> int:
    return _ceil_div(x, align) * align


def resolve_axis(axis_raw, rank: int) -> list[int]:
    """ResolveAttrs 镜像：负轴按 rank 折叠 + 等价去重（排序唯一）。"""
    resolved = []
    for a in axis_raw:
        ax = a + rank if a < 0 else a
        if ax < 0 or ax >= rank:
            raise ValueError(f"axis {a} out of range for rank {rank}")
        resolved.append(ax)
    return sorted(set(resolved))


def collapse_dims(dims, axis_list):
    """CollapseDims 镜像：A/R 标记 -> size-1 A 维消除 -> 相邻同型合并 -> 段/A 侧账目。"""
    rank = len(dims)
    reduce_set = set(axis_list)
    is_reduce = [i in reduce_set for i in range(rank)]

    total_num = 1
    for d in dims:
        total_num *= d

    kept = []
    for i in range(rank):
        if (not is_reduce[i]) and dims[i] == 1:
            continue  # 冗余 A 维消除（size-1 R 维保留）
        kept.append((dims[i], is_reduce[i]))

    merged = []
    for size, red in kept:
        if merged and merged[-1][1] == red:
            merged[-1] = (merged[-1][0] * size, red)
        else:
            merged.append((size, red))

    seg_count = 0
    a1_size = 1
    r_size = 0
    a0_size = 1
    r_seg_seen = 0
    for i, (_size, red) in enumerate(merged):
        if red:
            if r_seg_seen == 0:
                r_size = _size
            r_seg_seen += 1
            if i == 0 or not merged[i - 1][1]:
                seg_count += 1
        else:
            if r_seg_seen == 0:
                a1_size *= _size
            else:
                a0_size *= _size
    return {
        "totalNum": total_num,
        "segCount": seg_count,
        "a1Size": a1_size,
        "rSize": r_size,
        "a0Size": a0_size,
        "dimNum": len(merged),
    }


def compute_reduce_buf_size(r_length_align: int) -> int:
    """ComputeReduceBufSize 镜像：repeats=ceil(len/64); bytes=ceil(repeats/8)*8*4; 下限 4096。"""
    repeats = _ceil_div(r_length_align, VL_FP32)
    tmp_buf = _ceil_div(repeats, 8) * 8 * 4
    return max(tmp_buf, REDUCE_TMPBUF_MIN)


def solve_ar_fullload_rows(cols_align_2vl: int, es: int, ub_budget: int) -> int:
    """SolveArFullLoadRows 镜像（DESIGN.md §3.10 UB 不等式自粗上界向下求解）。"""
    per_elem_bytes = 4 * es + 4  # in x2 + out x2 + sq(fp32)
    if cols_align_2vl <= 0 or per_elem_bytes <= 0 or ub_budget <= REDUCE_TMPBUF_MIN:
        return 0
    coarse = (ub_budget - REDUCE_TMPBUF_MIN - VL_FP32 * 4) // (
        per_elem_bytes * cols_align_2vl
    )
    u = max(coarse, 1)
    while u >= 1:
        nbytes = (
            per_elem_bytes * u * cols_align_2vl
            + _ceil_align(u, VL_FP32) * 4
            + compute_reduce_buf_size(u * cols_align_2vl)
        )
        if nbytes <= ub_budget:
            return u
        u -= 1
    return 0


def host_tiling_decision(
    shape, axis_raw, dtype: str, ub_budget: int = UB_BUDGET
) -> dict:
    """L2NormalizeTilingFunc 优先级表 1-7 镜像，返回 TilingKey 判定与合轴信息。

    TilingKey 编码 = mode * 256 + partition（ASCENDC_TPL 两维 8bit：partition 0=elementwise/1=reduction）
    """
    es = 2 if dtype == "float16" else 4
    rank = len(shape)
    axis_list = resolve_axis(axis_raw, rank)
    info = collapse_dims(shape, axis_list)

    if info["totalNum"] == 0:
        key, mode = 1, "EMPTY"  # partition=1(reduction), mode=0
    elif not axis_list:
        key, mode = 256, "ELEWISE"  # partition=0(elementwise), mode=1
    elif info["segCount"] == 1 and info["a0Size"] == 1:
        cols_align_2vl = _ceil_align(info["rSize"], AR_ROW_ALIGN_2VL)
        ub_factor_n = solve_ar_fullload_rows(cols_align_2vl, es, ub_budget)
        if ub_factor_n >= 1:
            key, mode = 513, "AR_FULLLOAD"  # partition=1, mode=2
        else:
            key, mode = 769, "AR_SPLIT_D"  # partition=1, mode=3
    elif info["segCount"] == 1:
        key, mode = 1025, "ARA_STRIDED"  # partition=1, mode=4
    else:
        key, mode = 1281, "MULTI_SEG"  # partition=1, mode=5

    return {
        "tiling_key": key,
        "mode": mode,
        "axis_resolved": axis_list,
        "collapsed": info,
        "ub_budget_bytes": ub_budget,
    }


# ======================================================================================================
# 2. 值域 pattern -> 确定性张量构造 + pattern 合法性判据
# ======================================================================================================


def seed_from(case_id: str) -> int:
    """用例名派生固定种子（sha256 前 8 字节，与 tests/st/scripts/gen_l2n_fixture.py 同 recipe）。"""
    return int.from_bytes(hashlib.sha256(case_id.encode("utf-8")).digest()[:8], "big")


def build_input_tensor(case_id: str, dtype: str, shape, pattern: str) -> np.ndarray:
    """值域 pattern -> 确定性张量（seed 固定可复现；dtype 感知边界，cast 后 pattern 仍成立）。"""
    np_dtype = np.float16 if dtype == "float16" else np.float32
    shape = list(shape)
    numel = 1
    for d in shape:
        numel *= d
    if numel == 0:
        return np.zeros(shape, dtype=np_dtype)

    rng = np.random.Generator(np.random.PCG64(seed_from(case_id)))
    if pattern == "normal":
        a = rng.uniform(-1.0, 1.0, numel)
    elif pattern == "zero":
        a = np.zeros(numel)
    elif pattern == "extreme":
        hi = 60000.0 if dtype == "float16" else 1.0e30
        mag = rng.uniform(1000.0, hi, numel)
        sign = rng.integers(0, 2, numel) * 2 - 1
        a = mag * sign
    elif pattern == "negative":
        a = rng.uniform(-2.0, -0.5, numel)
    elif pattern == "tiny_pos":
        # fp16 最小次正规数 ~5.96e-8：下界取 2 倍保证 cast 后恒 > 0；
        # 上界预留最近舍入余量，保证 cast 后恒 <= 1e-6
        lo = 1.19e-7 if dtype == "float16" else 1e-8
        hi = 9.7e-7 if dtype == "float16" else 9.999e-7
        a = rng.uniform(lo, hi, numel)
    elif pattern == "all_ones":
        a = np.ones(numel)
    elif pattern == "near_zero":
        # 上界预留最近舍入余量（fp16 次正规步长 5.96e-8 / fp32 相对精度 2^-24），cast 后恒 |x| <= 1e-6
        hi = 9.7e-7 if dtype == "float16" else 9.999e-7
        a = rng.uniform(-hi, hi, numel)
    elif pattern == "with_inf":
        a = rng.uniform(-1.0, 1.0, numel)
        if numel >= 3:
            a[0], a[numel // 3], a[2 * numel // 3] = np.inf, -np.inf, np.inf
        else:
            a[0] = np.inf
    elif pattern == "with_nan":
        a = rng.uniform(-1.0, 1.0, numel)
        if numel >= 3:
            a[0], a[numel // 3], a[2 * numel // 3] = np.nan, np.nan, np.nan
        else:
            a[0] = np.nan
    else:
        raise ValueError(f"unknown data_range pattern: {pattern!r}")
    return np.asarray(a).astype(np_dtype).reshape(shape)


def pattern_holds(x: np.ndarray, pattern: str) -> bool:
    """值域 pattern -> 张量构造合法性判据（空张量上恒真：无元素可违反）。"""
    if x.size == 0:
        return True
    if pattern == "normal":
        return bool(np.isfinite(x).all() and np.max(np.abs(x)) <= 1.0)
    if pattern == "zero":
        return bool(np.all(x == 0))
    if pattern == "extreme":
        return bool(np.isfinite(x).all() and np.max(np.abs(x)) >= 1e3)
    if pattern == "negative":
        return bool(np.isfinite(x).all() and np.all(x < 0))
    if pattern == "tiny_pos":
        return bool(np.all((x > 0) & (x <= 1e-6)))
    if pattern == "all_ones":
        return bool(np.all(x == 1))
    if pattern == "near_zero":
        return bool(np.isfinite(x).all() and np.max(np.abs(x)) <= 1e-6)
    if pattern == "with_inf":
        return bool(np.isinf(x).any())
    if pattern == "with_nan":
        return bool(np.isnan(x).any())
    raise ValueError(f"unknown data_range pattern: {pattern!r}")


# ======================================================================================================
# 3. FP64 golden 域分类 + 独立公式
# ======================================================================================================


def expected_golden_fp64(x: np.ndarray, axis_resolved, eps: float) -> np.ndarray:
    """独立公式（canndev 语义）：y = x / sqrt(max(sum(x^2, axis), eps))；空 axis 不归约。"""
    xf = np.asarray(x).astype(np.float64)
    sq = xf * xf
    if len(axis_resolved) > 0:
        s = np.sum(sq, axis=tuple(axis_resolved), keepdims=True)
    else:
        s = sq
    den = np.sqrt(np.maximum(s, eps))
    return xf / den


def golden_norm_ratio(x: np.ndarray, axis_resolved, eps: float) -> np.ndarray:
    """归约组范数比例 s / max(s, eps)：<= 1 恒成立，s > eps 时应 == 1。"""
    xf = np.asarray(x).astype(np.float64)
    sq = xf * xf
    if len(axis_resolved) > 0:
        s = np.sum(sq, axis=tuple(axis_resolved), keepdims=True)
    else:
        s = sq
    return s / np.maximum(s, eps)


def classify_golden_domain(pattern: str) -> str:
    if pattern in NON_FINITE_PATTERNS:
        return "out_of_domain"
    if pattern in FINITE_PATTERNS:
        return "normal"
    raise ValueError(f"unknown data_range pattern: {pattern!r}")


# ======================================================================================================
# 4. kernel 级抽样执行（tests/st/direct_invoke cannsim 通路）
# ======================================================================================================

# 抽样集：每 TilingKey x dtype 至少 1 条 + AR 全载 UB 阈值边界用例（fp16 阈值 20096/20097，
# fp32 阈值 12032/12033，S2P2_dim_spec 真值）+ 8D 深秩 MULTI_SEG + 网络源用例（验证映射 key）。
KERNEL_SAMPLE: dict[str, dict] = {
    "low_case_00": {"reason": "EMPTY x float16 路由确认（st_routes exit 4）"},
    "low_case_01": {"reason": "EMPTY x float32 路由确认（st_routes exit 4）"},
    "low_case_02": {"reason": "ELEWISE x float16"},
    "low_case_03": {"reason": "ELEWISE x float32"},
    "low_case_04": {"reason": "AR_FULLLOAD x float16（r=6141）"},
    "low_case_14": {"reason": "AR_FULLLOAD x float32（r=1913）"},
    "low_case_10": {"reason": "AR_SPLIT_D x float16（r=37844）"},
    "low_case_20": {"reason": "AR_SPLIT_D x float32（r=15688）"},
    "low_case_28": {"reason": "ARA_STRIDED x float16"},
    "low_case_32": {"reason": "ARA_STRIDED x float32"},
    "low_case_36": {"reason": "MULTI_SEG x float16"},
    "low_case_52": {"reason": "MULTI_SEG x float32"},
    "low_case_06": {
        "reason": "UB 阈值边界 fp16 下载（r=17308 <= 20096 -> 结构层 AR_FULLLOAD；"
        "camodel UB=216KB 运行时回落 AR_SPLIT_D，验证 exit-2 回落语义）"
    },
    "low_case_09": {
        "reason": "UB 阈值边界 fp16 上载（r=23480 >= 20097 -> AR_SPLIT_D）"
    },
    "low_case_16": {
        "reason": "UB 阈值边界 fp32 下载（r=9245 <= 12032 -> AR_FULLLOAD）"
    },
    "low_case_19": {
        "reason": "UB 阈值边界 fp32 上载（r=13906 >= 12033 -> AR_SPLIT_D）"
    },
    "low_case_46": {"reason": "MULTI_SEG x float16 8D 深秩（axis=[1,3,5,7]）"},
    "low_case_67": {
        "reason": "网络源用例（ArcFace_train [128,512] fp32；映射 key=513 对真实 host 判定验证）"
    },
    "low_case_77": {
        "reason": "网络源用例（MultiAxis [8,16,32,64] fp16；映射 key=1281 对真实 host 判定验证）"
    },
}

KERNEL_SAMPLE_TIMEOUT_S = 1800  # 与 ST 驱动一致


def _binaries() -> dict[str, Path]:
    build_dir = DIRECT_INVOKE_DIR / "build"
    return {
        "arfullload_fp16": build_dir / "l2n_arfullload",
        "arfullload_fp32": build_dir / "l2n_arfullload_fp32",
        "st_routes_fp16": build_dir / "l2n_st_routes",
        "st_routes_fp32": build_dir / "l2n_st_routes_fp32",
    }


def ensure_binaries() -> dict[str, Path]:
    """确保 cannsim 直调二进制存在；缺失时按 tests/st/direct_invoke/run.sh 同参数编译（-j16 上限）。"""
    bins = _binaries()
    if all(p.is_file() for p in bins.values()):
        return bins
    build_dir = DIRECT_INVOKE_DIR / "build"
    build_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["ASCEND_HOME_PATH"] = os.environ.get("L2N_S6_CANN", CANN_DEFAULT)
    subprocess.run(
        ["cmake", ".."],
        cwd=build_dir,
        env=env,
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    subprocess.run(
        ["make", "-j16"],
        cwd=build_dir,
        env=env,
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    missing = [str(p) for p in bins.values() if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"cannsim binaries missing after build: {missing}")
    return bins


def cannsim_env() -> dict[str, str]:
    """cannsim 环境注入（与 tests/st/direct_invoke/run.sh 完全一致）。"""
    cann = os.environ.get("L2N_S6_CANN", CANN_DEFAULT)
    camodel = os.path.join(cann, CAMODEL_REL)
    if not os.path.isdir(camodel):
        raise FileNotFoundError(f"camodel 目录不存在: {camodel}（cannsim 不可用）")
    env = dict(os.environ)
    env["ASCEND_HOME_PATH"] = cann
    env["ASCEND_TOOLKIT_HOME"] = cann
    env["ASCEND_OPP_PATH"] = os.path.join(cann, "opp")
    env["ASCEND_AICPU_PATH"] = cann
    env["LD_LIBRARY_PATH"] = (
        f"{camodel}:{cann}/lib64:{cann}/lib64/plugin/opskernel:{env.get('LD_LIBRARY_PATH', '')}"
    )
    return env


def _write_fixture(case: dict, work_dir: Path) -> tuple[Path, Path]:
    """抽样用例 fixture：输入 bin（dtype 小端）+ FP64 golden bin（与 ST fixture recipe 一致）。"""
    dtype = case["tensors"]["inputs"]["x"]["dtype"]
    shape = case["tensors"]["inputs"]["x"]["shape"]
    pattern = case["tensors"]["inputs"]["x"]["_data_range"]
    x = build_input_tensor(case["case_id"], dtype, shape, pattern)
    golden = compute_golden_fp64(
        x, axis=case["params"]["axis"], eps=case["params"]["eps"]
    )
    fixture_dir = work_dir / "fixtures"
    fixture_dir.mkdir(parents=True, exist_ok=True)
    suffix = "f16" if dtype == "float16" else "f32"
    input_path = fixture_dir / f"{case['case_id']}.input.{suffix}.bin"
    golden_path = fixture_dir / f"{case['case_id']}.golden.f64.bin"
    x.tofile(input_path)
    np.asarray(golden, dtype=np.float64).tofile(golden_path)
    return input_path, golden_path


def _run_binary(
    binary: Path,
    env: dict[str, str],
    extra: dict[str, str],
    output_path: Path,
    timeout: int,
) -> tuple[int, str]:
    e = dict(env)
    e.update(extra)
    e["L2N_OUTPUT"] = str(output_path)
    try:
        proc = subprocess.run(
            [str(binary)], env=e, capture_output=True, text=True, timeout=timeout
        )
    except subprocess.TimeoutExpired:
        return -10, f"timeout after {timeout}s"
    stdout = proc.stdout or ""
    route_lines = [
        ln
        for ln in stdout.splitlines()
        if ln.startswith("[route]") or ln.startswith("[tiling]")
    ]
    tail = "; ".join(route_lines[-3:])
    return proc.returncode, tail


def _compare_output(output_path: Path, golden_path: Path, dtype: str) -> dict:
    np_dtype = np.float16 if dtype == "float16" else np.float32
    actual = np.fromfile(output_path, dtype=np_dtype).astype(np.float64)
    golden = np.fromfile(golden_path, dtype=np.float64)
    if actual.size != golden.size:
        return {
            "ok": False,
            "detail": f"size mismatch: out={actual.size} golden={golden.size}",
        }
    tol = TOL[dtype]
    err = np.abs(actual - golden)
    thr = tol["atol"] + tol["rtol"] * np.abs(golden)
    matched = float(np.count_nonzero(err <= thr)) / golden.size if golden.size else 1.0
    max_abs = float(err.max()) if golden.size else 0.0
    ok = (matched >= tol["ratio"]) and (max_abs <= tol["limit"])
    return {
        "ok": ok,
        "matched_ratio": matched,
        "max_abs_error": max_abs,
        "detail": f"ratio={matched:.6f}, maxAbs={max_abs:.6e} (gates: ratio>={tol['ratio']}, maxAbs<={tol['limit']})",
    }


def run_kernel_case(
    case: dict,
    bins: dict[str, Path],
    base_env: dict[str, str],
    timeout: int = KERNEL_SAMPLE_TIMEOUT_S,
) -> dict:
    """单条抽样用例的 cannsim 真实执行。

    路由策略（与 tests/st/direct_invoke/scripts/run_st_kernel_level.py 一致）：
      EMPTY -> l2n_st_routes auto，断言 exit 4（EMPTY 领域确认，无 kernel 语义）；
      AR 家族（seg==1 && a0==1）-> l2n_arfullload 优先，exit 2（超全载阈值）回落 l2n_st_routes auto；
      其余 -> l2n_st_routes auto。
    可接受退出码：0 成功；134 (SIGABRT) 为 camodel 清理阶段已知问题，输出落盘即可（先例口径）。
    """
    case_id = case["case_id"]
    dtype = case["tensors"]["inputs"]["x"]["dtype"]
    shape = case["tensors"]["inputs"]["x"]["shape"]
    axis = case["params"]["axis"]
    eps = case["params"]["eps"]
    suffix = "fp32" if dtype == "float32" else "fp16"
    eps_repr = repr(float(eps))

    decision = host_tiling_decision(shape, axis, dtype)
    info = decision["collapsed"]

    work_dir = KERNEL_SAMPLE_DIR
    out_dir = work_dir / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    input_path, golden_path = _write_fixture(case, work_dir)
    output_path = out_dir / f"{case_id}.output.{suffix}.bin"

    result = {
        "case_id": case_id,
        "dtype": dtype,
        "structural_tiling_key": decision["tiling_key"],
        "structural_mode": decision["mode"],
        "collapsed": "seg=%d a1=%d r=%d a0=%d"
        % (info["segCount"], info["a1Size"], info["rSize"], info["a0Size"]),
        "evidence_level": "cannsim",
        "binary": "",
        "runtime_route": "",
        "status": "FAIL",
        "detail": "",
        "sample_reason": KERNEL_SAMPLE.get(case_id, {}).get("reason", ""),
    }

    if decision["mode"] == "EMPTY":
        binary = bins[f"st_routes_{suffix}"]
        result["binary"] = binary.name
        rc, tail = _run_binary(
            binary,
            base_env,
            {
                "L2N_INPUT": str(input_path),
                "L2N_SHAPE": ",".join(str(d) for d in shape),
                "L2N_AXIS": ",".join(str(a) for a in axis),
                "L2N_EPS": eps_repr,
                "L2N_MODE": "auto",
            },
            output_path,
            timeout,
        )
        if rc == 4:
            result["status"] = "PASS"
            result["runtime_route"] = "EMPTY"
            result["detail"] = (
                "EMPTY 领域确认（exit 4，无 kernel 语义，对齐主线 totalNum==0 回退）"
            )
        else:
            result["detail"] = f"EMPTY 用例预期 exit 4，实际 exit={rc}; {tail}"
        return result

    if decision["mode"] in ("AR_FULLLOAD", "AR_SPLIT_D"):
        binary = bins[f"arfullload_{suffix}"]
        result["binary"] = binary.name
        rc, tail = _run_binary(
            binary,
            base_env,
            {
                "L2N_INPUT": str(input_path),
                "L2N_A1": str(info["a1Size"]),
                "L2N_R": str(info["rSize"]),
                "L2N_EPS": eps_repr,
            },
            output_path,
            timeout,
        )
        if rc == 2:
            # host 运行时阈值判定超全载（如 camodel UB=216KB < 结构层 248KB 预算）-> 回落统一 harness
            fallback = bins[f"st_routes_{suffix}"]
            result["binary"] = fallback.name
            rc, tail = _run_binary(
                fallback,
                base_env,
                {
                    "L2N_INPUT": str(input_path),
                    "L2N_SHAPE": ",".join(str(d) for d in shape),
                    "L2N_AXIS": ",".join(str(a) for a in axis),
                    "L2N_EPS": eps_repr,
                    "L2N_MODE": "auto",
                },
                output_path,
                timeout,
            )
            result["runtime_route"] = "AR_SPLIT_D (exit-2 fallback)"
        else:
            result["runtime_route"] = "AR_FULLLOAD"
    else:
        binary = bins[f"st_routes_{suffix}"]
        result["binary"] = binary.name
        rc, tail = _run_binary(
            binary,
            base_env,
            {
                "L2N_INPUT": str(input_path),
                "L2N_SHAPE": ",".join(str(d) for d in shape),
                "L2N_AXIS": ",".join(str(a) for a in axis),
                "L2N_EPS": eps_repr,
                "L2N_MODE": "auto",
            },
            output_path,
            timeout,
        )
        result["runtime_route"] = decision["mode"]

    if rc == -10:
        result["status"] = "TIMEOUT"
        result["detail"] = tail
        return result
    if rc not in (0, 134):
        result["detail"] = f"exit={rc}; {tail}"
        return result
    if not output_path.is_file():
        result["detail"] = f"exit={rc} 但输出未落盘; {tail}"
        return result

    cmp = _compare_output(output_path, golden_path, dtype)
    result["matched_ratio"] = cmp.get("matched_ratio")
    result["max_abs_error"] = cmp.get("max_abs_error")
    result["status"] = "PASS" if cmp["ok"] else "FAIL"
    result["detail"] = cmp["detail"] + (f"; {tail}" if tail else "")
    return result


def record_kernel_sample_result(result: dict) -> None:
    """抽样执行结果留痕（jsonl 追加，真实执行结果原样记录）。"""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    entry = dict(result)
    entry["recorded_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    with (RESULTS_DIR / "kernel_sample_results.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def record_domain_classification(
    case_id: str, pattern: str, domain: str, action: str
) -> None:
    """域外值域（with_inf/with_nan）信息性记录：按 spec 治理不做 golden 断言。"""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with (RESULTS_DIR / "domain_classification.jsonl").open("a", encoding="utf-8") as f:
        f.write(
            json.dumps(
                {
                    "case_id": case_id,
                    "data_range": pattern,
                    "golden_domain": domain,
                    "action": action,
                    "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                },
                ensure_ascii=False,
            )
            + "\n"
        )
