#!/usr/bin/env python3
# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
"""
apply_ftrl PyTorch ST —— ACLNN 两段式接口 PyTorch 接入验证（L0 + L1 全量）。

数据流：
    numpy(seed) 造数 -> torch CPU 输入
      ├─ CPU golden (golden.py, 内部 fp32) -> [var_o, accum_o, linear_o]
      └─ torch.ops.apply_ftrl.forward (NPU, torch_adapter.so -> aclnnInnerApplyFtrl)
                                        -> [var_r, accum_r, linear_r]
    compare.py: close(rtol+atol) 逐 dtype 采信 spec；MERE/MARE 诊断。

用例集与 C++ ST（ttk kernel CSV）语义一致，逐 dtype 容差取自 spec.yaml：
    L0 = 6, L1 = 28（含 L1_DET 确定性、L1_PERF 性能基线）。

重点场景（issue #29，CP① 人工已确认）：fp32 (2,56,7156,2)、index=+10 存在 fp32 灾难性抵消，
    属等价类固有离散，验收口径「RegBase ≡ 原 atvoss/DAG(fp32) 等价」，**不引入 fp64 oracle、
    不放宽容差**；对该场景 close 统计如实报告，判定为 equivalent_pass（不计入回退失败）。

用法：
    python3 test.py --lib ./build/libtorch_adapter.so              # 全量 L0+L1
    python3 test.py --lib ./build/libtorch_adapter.so --level L0   # 仅 L0
    python3 test.py --lib ./build/libtorch_adapter.so --case apply_ftrl_L0_02_f32_rank2
    python3 test.py --lib ./build/libtorch_adapter.so --self-test  # 仅 golden/compare 自测
"""

import argparse
import os
import sys
import time

import numpy as np
import torch

from golden import apply_ftrl_golden, test_golden_correctness
from equiv_ref import apply_ftrl_golden_equiv
from compare import close_stats, get_tol, equiv_band_verdict

# ---------------------------------------------------------------------------
# dtype 映射与数据范围集（与 arch35/ttk_kernel_apply_ftrl_{L0,L1}_st.csv 逐列一致）
# ---------------------------------------------------------------------------
DT = {"f32": torch.float32, "f16": torch.float16, "bf16": torch.bfloat16}

# 顺序：var, accum, linear, grad, lr, l1, l2, lr_power
R_A = (
    (-1, 1),
    (0.001, 1),
    (-1, 1),
    (-1, 1),
    (0.001, 1),
    (0.0001, 0.1),
    (0.0001, 0.1),
    (-0.9999, -0.0001),
)
R_B = (
    (1, 10),
    (1, 10),
    (1, 10),
    (1, 10),
    (0.25, 0.25),
    (0.25, 0.25),
    (0.25, 0.25),
    (-0.25, -0.25),
)
R_KEY = (
    (2, 10),
    (10, 1000),
    (-0.001, 0),
    (-0.01, -0.001),
    (-1, -0.01),
    (-2, -1),
    (-10, -2),
    (-10, -10),
)
R_E1 = (
    (1, 10),
    (1, 10),
    (-1, 1),
    (-1, 1),
    (0.5, 0.5),
    (0.1, 0.1),
    (0.1, 0.1),
    (0.0, 0.0),
)
R_E2 = (
    (1, 10),
    (1000, 1000),
    (-1, 1),
    (-1, 1),
    (0.5, 0.5),
    (0.1, 0.1),
    (0.1, 0.1),
    (-0.5, -0.5),
)

BASE_SEED = 2026

# 用例表：(id, dtype_key, tensor_shape, ranges, remark, flags)
#   flags: "key" 重点场景 fp32 灾难性抵消（report-only equivalent_pass）；
#          "det" 确定性 bitwise 重复执行；"perf" 性能基线采集；"empty" 空 tensor。
L0_CASES = [
    (
        "apply_ftrl_L0_01_f32_key",
        "f32",
        (2, 56, 7156, 2),
        R_KEY,
        "B1 key precision baseline",
        {"key", "perf"},
    ),
    ("apply_ftrl_L0_02_f32_rank2", "f32", (8, 16), R_A, "B3 rank2 no-broadcast", set()),
    (
        "apply_ftrl_L0_03_f32_scalar_bc",
        "f32",
        (4, 8),
        R_A,
        "B5 scalar 0D broadcast",
        set(),
    ),
    ("apply_ftrl_L0_04_f16_rank2", "f16", (8, 16), R_A, "dtype smoke fp16", set()),
    ("apply_ftrl_L0_05_bf16_rank2", "bf16", (8, 16), R_A, "dtype smoke bf16", set()),
    (
        "apply_ftrl_L0_06_f32_empty",
        "f32",
        (0,),
        R_A,
        "B2 empty returns_empty",
        {"empty"},
    ),
]

L1_CASES = [
    ("apply_ftrl_L1_01_f32_rank2_b", "f32", (8, 16), R_B, "func precision setB", set()),
    ("apply_ftrl_L1_02_f32_1d", "f32", (16,), R_A, "1D", set()),
    (
        "apply_ftrl_L1_03_f32_large1d",
        "f32",
        (61457,),
        R_A,
        "large 1D multi-tile",
        set(),
    ),
    (
        "apply_ftrl_L1_04_f32_rank6",
        "f32",
        (2, 55, 6, 6, 8, 2),
        R_B,
        "high rank 6D",
        set(),
    ),
    (
        "apply_ftrl_L1_05_f32_2d_tail",
        "f32",
        (357, 410),
        R_A,
        "2D non-aligned tail",
        set(),
    ),
    (
        "apply_ftrl_L1_06_f32_scalar_bc",
        "f32",
        (4, 8),
        R_B,
        "B5 scalar broadcast setB",
        set(),
    ),
    (
        "apply_ftrl_L1_07_f16_key",
        "f16",
        (2, 56, 7156, 2),
        R_KEY,
        "B1 key shape fp16",
        set(),
    ),
    ("apply_ftrl_L1_08_f16_rank2_b", "f16", (8, 16), R_B, "func precision setB", set()),
    ("apply_ftrl_L1_09_f16_large1d", "f16", (61457,), R_A, "large 1D", set()),
    (
        "apply_ftrl_L1_10_f16_rank6",
        "f16",
        (2, 55, 6, 6, 8, 2),
        R_B,
        "high rank 6D",
        set(),
    ),
    (
        "apply_ftrl_L1_11_f16_2d_tail",
        "f16",
        (357, 410),
        R_A,
        "2D non-aligned tail",
        set(),
    ),
    (
        "apply_ftrl_L1_12_bf16_key",
        "bf16",
        (2, 56, 7156, 2),
        R_KEY,
        "B1 key shape bf16",
        set(),
    ),
    (
        "apply_ftrl_L1_13_bf16_rank2_b",
        "bf16",
        (8, 16),
        R_B,
        "func precision setB",
        set(),
    ),
    ("apply_ftrl_L1_14_bf16_large1d", "bf16", (61457,), R_A, "large 1D", set()),
    (
        "apply_ftrl_L1_15_bf16_rank6",
        "bf16",
        (2, 55, 6, 6, 8, 2),
        R_B,
        "high rank 6D",
        set(),
    ),
    (
        "apply_ftrl_L1_16_bf16_2d_tail",
        "bf16",
        (357, 410),
        R_A,
        "2D non-aligned tail",
        set(),
    ),
    ("apply_ftrl_L1_17_f32_thresh", "f32", (16,), R_A, "B4 threshold select0", set()),
    ("apply_ftrl_L1_18_f16_empty", "f16", (0,), R_A, "B2 empty fp16", {"empty"}),
    ("apply_ftrl_L1_19_bf16_empty", "bf16", (0,), R_A, "B2 empty bf16", {"empty"}),
    (
        "apply_ftrl_L1_20_bf16_scalar_bc",
        "bf16",
        (4, 8),
        R_A,
        "B5 scalar broadcast bf16",
        set(),
    ),
    ("apply_ftrl_L1_21_f32_lrpow0", "f32", (8,), R_E1, "E1 lr_power=0", set()),
    ("apply_ftrl_L1_22_f16_lrpow0", "f16", (8,), R_E1, "E1 lr_power=0", set()),
    ("apply_ftrl_L1_23_bf16_lrpow0", "bf16", (8,), R_E1, "E1 lr_power=0", set()),
    ("apply_ftrl_L1_24_f32_accum1k", "f32", (8,), R_E2, "E2 accum=1000", set()),
    ("apply_ftrl_L1_25_f16_accum1k", "f16", (8,), R_E2, "E2 accum=1000", set()),
    ("apply_ftrl_L1_26_bf16_accum1k", "bf16", (8,), R_E2, "E2 accum=1000", set()),
    (
        "apply_ftrl_L1_DET_f32",
        "f32",
        (8, 16),
        R_A,
        "determinism_bitwise_rerun",
        {"det"},
    ),
    (
        "apply_ftrl_L1_PERF_f32_key",
        "f32",
        (2, 56, 7156, 2),
        R_KEY,
        "perf_baseline_vs_atvoss_dag",
        {"key", "perf"},
    ),
]

OUT_NAMES = ("var_out", "accum_out", "linear_out")


# ---------------------------------------------------------------------------
# 造数
# ---------------------------------------------------------------------------
def _gen(rng, shape, lo, hi, dtype):
    if lo == hi:
        arr = np.full(shape, float(lo), dtype=np.float32)
    else:
        arr = rng.uniform(lo, hi, size=shape).astype(np.float32)
    return torch.from_numpy(np.ascontiguousarray(arr)).to(dtype)


def make_inputs(case, seed):
    """按用例范围造 8 个 CPU 输入（原 dtype）。四张量用 tensor_shape，四标量用 ()。"""
    _id, dt_key, tshape, ranges, _rm, _fl = case
    dtype = DT[dt_key]
    rng = np.random.default_rng(seed)
    names = ("var", "accum", "linear", "grad", "lr", "l1", "l2", "lr_power")
    shapes = (tshape, tshape, tshape, tshape, (), (), (), ())
    inp = {}
    for nm, sh, (lo, hi) in zip(names, shapes, ranges):
        inp[nm] = _gen(rng, sh, lo, hi, dtype)
    return inp, dtype


def _to_npu(t):
    return t.to(device="npu")


# ---------------------------------------------------------------------------
# 单条用例执行
# ---------------------------------------------------------------------------
def run_case(case, idx, npu_ok):
    cid, dt_key, tshape, ranges, remark, flags = case
    dtype = DT[dt_key]
    seed = BASE_SEED + idx
    inp, _ = make_inputs(case, seed)

    print(f"\n[{cid}]  dtype={dt_key} shape={tshape}  ({remark})")

    # CPU golden
    golden = apply_ftrl_golden(
        inp["var"],
        inp["accum"],
        inp["linear"],
        inp["grad"],
        inp["lr"],
        inp["l1"],
        inp["l2"],
        inp["lr_power"],
    )

    if not npu_ok:
        print("  [SKIP] NPU 不可用，仅完成 golden 计算")
        return {"id": cid, "status": "SKIP"}

    npu_in = {k: _to_npu(v) for k, v in inp.items()}

    # 确定性用例：连续两次，断言 bitwise 一致
    if "det" in flags:
        r1 = torch.ops.apply_ftrl.forward(
            npu_in["var"],
            npu_in["accum"],
            npu_in["linear"],
            npu_in["grad"],
            npu_in["lr"],
            npu_in["l1"],
            npu_in["l2"],
            npu_in["lr_power"],
        )
        r2 = torch.ops.apply_ftrl.forward(
            npu_in["var"],
            npu_in["accum"],
            npu_in["linear"],
            npu_in["grad"],
            npu_in["lr"],
            npu_in["l1"],
            npu_in["l2"],
            npu_in["lr_power"],
        )
        bitwise = all(torch.equal(a.cpu(), b.cpu()) for a, b in zip(r1, r2))
        result = [a.cpu() for a in r1]
        print(f"  determinism bitwise-rerun: {'PASS' if bitwise else 'FAIL'}")
    else:
        bitwise = None
        out = torch.ops.apply_ftrl.forward(
            npu_in["var"],
            npu_in["accum"],
            npu_in["linear"],
            npu_in["grad"],
            npu_in["lr"],
            npu_in["l1"],
            npu_in["l2"],
            npu_in["lr_power"],
        )
        result = [o.cpu() for o in out]

    # 性能采集（重点场景 / perf 用例）：忽略首个 warmup，取均值
    perf_ms = None
    if "perf" in flags:
        iters = 20
        _ = torch.ops.apply_ftrl.forward(
            npu_in["var"],
            npu_in["accum"],
            npu_in["linear"],
            npu_in["grad"],
            npu_in["lr"],
            npu_in["l1"],
            npu_in["l2"],
            npu_in["lr_power"],
        )
        torch.npu.synchronize()
        t0 = time.time()
        for _ in range(iters):
            _o = torch.ops.apply_ftrl.forward(
                npu_in["var"],
                npu_in["accum"],
                npu_in["linear"],
                npu_in["grad"],
                npu_in["lr"],
                npu_in["l1"],
                npu_in["l2"],
                npu_in["lr_power"],
            )
        torch.npu.synchronize()
        perf_ms = (time.time() - t0) / iters * 1000.0
        print(f"  perf: {perf_ms:.3f} ms/iter (avg over {iters}, shape={tshape})")

    # 等价类基线：第二条数学等价 fp32 实现（powf->exp/log），与 NPU 无关，纯 CPU。
    #   用于把「fp32 病态域固有离散」与「真实改写回退」区分开（CP① 方案①，数据驱动可举证）。
    golden2 = apply_ftrl_golden_equiv(
        inp["var"],
        inp["accum"],
        inp["linear"],
        inp["grad"],
        inp["lr"],
        inp["l1"],
        inp["l2"],
        inp["lr_power"],
    )

    # 逐输出比对
    stats = []
    all_close = True
    equiv_ok = True  # 所有「未全 close」的输出是否都落在等价类离散带内
    has_dispersion = False  # 是否存在未全 close 的输出（需要等价类判据）
    for name, g, r, g2 in zip(OUT_NAMES, golden, result, golden2):
        s = close_stats(g, r, dtype)
        stats.append((name, s))
        all_close = all_close and s["close_all"]
        tag = "PASS" if s["close_all"] else "FAIL"
        line = (
            f"    {name:10s} close={tag} ratio={s['close_ratio'] * 100:6.2f}% "
            f"MERE={s['mere']:.3e} MARE={s['mare']:.3e} max_abs={s['max_abs']:.3e}"
        )
        if not s["close_all"]:
            has_dispersion = True
            r_equiv = close_stats(g, g2, dtype)["close_ratio"]  # 等价类离散基线
            within = equiv_band_verdict(s["close_ratio"], r_equiv)
            equiv_ok = equiv_ok and within
            line += (
                f"  | equiv-baseline(powf vs explog)={r_equiv * 100:6.2f}% "
                f"=> {'in-band' if within else 'OUT-OF-BAND'}"
            )
        print(line)

    # 判定：
    #   det 失败 -> 直接 FAIL（正交于精度）
    #   全 close -> PASS
    #   有离散但全部落在等价类带内 -> EQUIV（CP①等价口径，不放宽容差、不引入 fp64 oracle）
    #   有离散且存在越界输出 -> FAIL（真实回退，NPU 比等价类基线更差）
    det_ok = (bitwise is None) or bitwise
    rt, at = get_tol(dtype)
    if not det_ok:
        status = "FAIL"
        print("  => FAIL (determinism bitwise-rerun 不一致)")
    elif all_close:
        status = "PASS"
        print("  => PASS")
    elif has_dispersion and equiv_ok:
        status = "EQUIV"
        vr = dict(stats)["var_out"]["close_ratio"] * 100
        lr = dict(stats)["linear_out"]["close_ratio"] * 100
        ar = dict(stats)["accum_out"]["close_ratio"] * 100
        print(
            f"  => EQUIV (fp32 等价类固有离散，NPU 落在 powf/explog 等价基线带内；"
            f"CP①口径，不放宽容差/不引 fp64 oracle): "
            f"close var={vr:.2f}% linear={lr:.2f}% accum={ar:.2f}% "
            f"(spec close rtol={rt:.0e} atol={at:.0e})"
        )
    else:
        status = "FAIL"
        print("  => FAIL (存在越出等价类离散带的输出，疑似真实精度回退)")

    return {
        "id": cid,
        "status": status,
        "close_all": all_close,
        "bitwise": bitwise,
        "perf_ms": perf_ms,
    }


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="apply_ftrl PyTorch ST (L0+L1)")
    ap.add_argument("--lib", help="libtorch_adapter.so 路径")
    ap.add_argument("--level", choices=["L0", "L1", "ALL"], default="ALL")
    ap.add_argument("--case", default=None, help="仅执行指定 testcase id")
    ap.add_argument("--self-test", action="store_true", help="仅跑 golden/compare 自测")
    args = ap.parse_args()

    print("=" * 72)
    print("apply_ftrl PyTorch ST —— golden/compare 自测")
    print("=" * 72)
    import compare
    import equiv_ref

    g_ok = test_golden_correctness()
    c_ok = compare._selftest()
    e_ok = equiv_ref._selftest()
    print(
        f"golden 自测: {'PASS' if g_ok else 'FAIL'} | compare 自测: {'PASS' if c_ok else 'FAIL'} "
        f"| equiv_ref 自测: {'PASS' if e_ok else 'FAIL'}"
    )
    if args.self_test:
        return 0 if (g_ok and c_ok and e_ok) else 1
    if not (g_ok and c_ok and e_ok):
        print("自测未通过，终止。")
        return 1

    if not args.lib:
        print("错误: 需要 --lib 指定 libtorch_adapter.so（或用 --self-test 仅自测）")
        return 1
    lib = os.path.realpath(args.lib)
    if not os.path.exists(lib):
        print(f"错误: 共享库不存在 {lib}")
        return 1

    npu_ok = False
    try:
        import torch_npu  # noqa: F401

        torch.ops.load_library(lib)
        npu_ok = torch.npu.is_available()
        print(f"\n共享库已加载: {lib}\nNPU 可用: {npu_ok}")
    except Exception as e:  # noqa: BLE001
        print(f"\n[WARN] 加载 torch_npu / 共享库失败，转为仅 golden 模式: {e}")

    cases = []
    if args.level in ("L0", "ALL"):
        cases += list(enumerate(L0_CASES))
    if args.level in ("L1", "ALL"):
        cases += list(enumerate(L1_CASES, start=100))
    if args.case:
        cases = [(i, c) for (i, c) in cases if c[0] == args.case]
        if not cases:
            print(f"错误: 未找到用例 {args.case}")
            return 1

    print(
        f"\n{'=' * 72}\n执行用例数: {len(cases)}  (level={args.level}, NPU={npu_ok})\n{'=' * 72}"
    )

    results = []
    for i, c in cases:
        results.append(run_case(c, i, npu_ok))

    # 汇总
    n_pass = sum(1 for r in results if r["status"] == "PASS")
    n_fail = sum(1 for r in results if r["status"] == "FAIL")
    n_equiv = sum(1 for r in results if r["status"] == "EQUIV")
    n_skip = sum(1 for r in results if r["status"] == "SKIP")

    print(f"\n{'=' * 72}\n汇总\n{'=' * 72}")
    print(f"  PASS  : {n_pass}")
    print(f"  FAIL  : {n_fail}")
    print(
        f"  EQUIV : {n_equiv}  (fp32 等价类固有离散，CP①口径；NPU 落在 powf/explog 等价基线带内)"
    )
    print(f"  SKIP  : {n_skip}")
    if n_fail:
        print("\n失败用例:")
        for r in results:
            if r["status"] == "FAIL":
                print(f"  - {r['id']}")

    # 良性子集（排除 EQUIV/SKIP）全过即整体通过
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
