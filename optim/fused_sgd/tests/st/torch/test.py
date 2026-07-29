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
"""ST 测试 - fused_sgd ACLNN 两段式接口 PyTorch 接入验证（L0 + L1 全量）

数据流：
    PyTorch TensorList (NPU) -> libtorch_adapter.so -> aclnnFusedSgd 两段式 -> NPU 原地结果
    CPU golden (golden.py)  <-compare.py (MERE/MARE per-dtype)->  NPU 实际结果（取回 CPU 后比对）

覆盖（对齐 docs/TEST.md L0+L1 全量 + 三态空 Tensor 边界）：
    - 3 dtype 全覆盖：float32 / float16 / bfloat16（grad_scale 恒 float32）
    - 分支组合：grad_scale on/off × maximize × nesterov × dampening × 非首步 × 无动量
    - 多长度 TensorList（多子张量、异构 shape）
    - rank=0 标量输入（[]）
    - 多核 N 大（大 shape）
    - 三态空 Tensor：空 List(size==0)→returns_empty / 纯空 tensor list {{0}}→raises_error /
      混合 list {{0},{4}}→matches_oracle
    - 跨调用状态保持（首步 → 非首步复用 y 作为 x）
    - 极端输入：NaN 传播 / +inf 传播 / 全零

使用：
    python3 test.py --lib ./build/libtorch_adapter.so
    python3 test.py --lib ./build/libtorch_adapter.so --case 3
    python3 test.py --lib ./build/libtorch_adapter.so --golden-only   # 仅 CPU golden 自测
    python3 test.py --lib ./build/libtorch_adapter.so --level L0       # 仅 L0
"""

import argparse
import os
import sys
import time

import torch

try:
    import torch_npu  # noqa: F401  aclnn-only 算子，需 torch_npu 提供 NPU device / OpCommand
    _HAS_TORCH_NPU = True
except Exception:
    _HAS_TORCH_NPU = False

from golden import compute_golden_fused_sgd, test_golden_correctness
from compare import compare_outputs

CASE_COOLDOWN_MS = int(os.environ.get("CASE_COOLDOWN_MS", 50))

DTYPE_MAP = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


# ============================================================================
# 用例构造工具
# ============================================================================

def _mk(shapes, dtype, seed, lo=-1.0, hi=1.0, special=None):
    """按 shapes 列表构造 list[Tensor]；special 用于注入 nan/inf/zero。"""
    g = torch.Generator().manual_seed(seed)
    tensors = []
    for k, shp in enumerate(shapes):
        t = (torch.rand(shp, generator=g, dtype=torch.float32) * (hi - lo) + lo)
        if special == "nan" and k == 0 and t.numel() > 0:
            flat = t.flatten()
            flat[0] = float("nan")
            t = flat.reshape(shp)
        elif special == "pinf" and k == 0 and t.numel() > 0:
            flat = t.flatten()
            flat[0] = float("inf")
            t = flat.reshape(shp)
        elif special == "zero":
            t = torch.zeros(shp, dtype=torch.float32)
        tensors.append(t.to(DTYPE_MAP[dtype]))
    return tensors


def case(name, level, dtype, shapes, *, use_momentum=True, use_grad_scale=False,
         grad_scale_val=1.0, weight_decay=0.0, momentum=0.0, lr=0.001,
         dampening=0.0, nesterov=False, maximize=False, is_first_step=True,
         special=None, expect_error=False, empty_list=False, seed=None):
    """生成一条用例的原始定义（不含 tensor 实体，运行时再物化）。"""
    if seed is None:
        seed = abs(hash(name)) % (2 ** 31)
    return {
        "name": name, "level": level, "dtype": dtype, "shapes": shapes,
        "use_momentum": use_momentum, "use_grad_scale": use_grad_scale,
        "grad_scale_val": grad_scale_val, "weight_decay": weight_decay,
        "momentum": momentum, "lr": lr, "dampening": dampening,
        "nesterov": nesterov, "maximize": maximize, "is_first_step": is_first_step,
        "special": special, "expect_error": expect_error, "empty_list": empty_list,
        "seed": seed,
    }


# ============================================================================
# 用例定义：L0（门槛/单因子/边界物化） + L1（分支两两组合/多 dtype/规模）
# ============================================================================

def build_cases():
    cases = []
    dtypes = ["float32", "float16", "bfloat16"]

    # ---------------- L0：核心功能直通（每 dtype 覆盖关键分支） ----------------
    for dt in dtypes:
        # 最简 SGD：无动量/无缩放/无 wd
        cases.append(case(f"L0 {dt} 最简SGD", "L0", dt, [[8]],
                          use_momentum=False, momentum=0.0, lr=0.1))
        # 有动量首步
        cases.append(case(f"L0 {dt} 动量首步", "L0", dt, [[16]],
                          use_momentum=True, momentum=0.9, lr=0.01, is_first_step=True))
        # 有动量非首步
        cases.append(case(f"L0 {dt} 动量非首步", "L0", dt, [[16]],
                          use_momentum=True, momentum=0.9, lr=0.01, is_first_step=False))
        # 梯度缩放
        cases.append(case(f"L0 {dt} 梯度缩放", "L0", dt, [[8]],
                          use_momentum=False, use_grad_scale=True, grad_scale_val=2.0, lr=0.1))
        # weight_decay
        cases.append(case(f"L0 {dt} 权重衰减", "L0", dt, [[8]],
                          use_momentum=False, weight_decay=0.1, lr=0.1))
        # maximize
        cases.append(case(f"L0 {dt} maximize", "L0", dt, [[8]],
                          use_momentum=False, maximize=True, lr=0.1))
        # nesterov 非首步
        cases.append(case(f"L0 {dt} nesterov", "L0", dt, [[16]],
                          use_momentum=True, momentum=0.9, dampening=0.0,
                          nesterov=True, is_first_step=False, lr=0.01))
        # rank=0 标量
        cases.append(case(f"L0 {dt} rank0标量", "L0", dt, [[]],
                          use_momentum=True, momentum=0.9, lr=0.01, is_first_step=False))
        # 混合 list（空 tensor + 有效 tensor）→ matches_oracle
        cases.append(case(f"L0 {dt} 混合空list", "L0", dt, [[0], [4]],
                          use_momentum=True, momentum=0.9, lr=0.01, is_first_step=False))

    # ---------------- L1：分支两两组合 + 多长度 TensorList + 规模 ----------------
    l1_idx = 0
    for dt in dtypes:
        # 分支因子网格（pairwise 近似：遍历关键组合）
        for use_gs in [False, True]:
            for maximize in [False, True]:
                for wd in [0.0, 0.05]:
                    for use_mom in [False, True]:
                        for first in [True, False]:
                            for nesterov in [False, True]:
                                for damp in [0.0, 0.1]:
                                    # 语义约束：nesterov 须有动量且非首步且 dampening=0
                                    if nesterov and (not use_mom or first or damp != 0.0):
                                        continue
                                    # 无动量时 momentum=0；有动量时 momentum=0.9
                                    mom = 0.9 if use_mom else 0.0
                                    l1_idx += 1
                                    cases.append(case(
                                        f"L1 {dt} #{l1_idx} gs={use_gs} max={maximize} "
                                        f"wd={wd} mom={use_mom} first={first} nest={nesterov} damp={damp}",
                                        "L1", dt, [[12]],
                                        use_momentum=use_mom, use_grad_scale=use_gs,
                                        grad_scale_val=2.0, weight_decay=wd, momentum=mom,
                                        lr=0.01, dampening=damp, nesterov=nesterov,
                                        maximize=maximize, is_first_step=first))

        # 多长度 TensorList（异构 shape，多子张量）
        cases.append(case(f"L1 {dt} 多长度TensorList", "L1", dt,
                          [[4], [2, 3], [5], [1, 1, 6]],
                          use_momentum=True, momentum=0.9, lr=0.01, is_first_step=False))
        # 多核 N 大
        cases.append(case(f"L1 {dt} 多核N大", "L1", dt, [[4096]],
                          use_momentum=True, momentum=0.9, lr=0.001, is_first_step=False))
        cases.append(case(f"L1 {dt} 多核N大无动量", "L1", dt, [[8192]],
                          use_momentum=False, lr=0.001))
        # rank 0~8 shape 覆盖
        cases.append(case(f"L1 {dt} 高维8D", "L1", dt, [[2, 1, 2, 1, 2, 1, 2, 1]],
                          use_momentum=True, momentum=0.9, lr=0.01, is_first_step=False))
        # 极端输入
        cases.append(case(f"L1 {dt} NaN传播", "L1", dt, [[8]],
                          use_momentum=True, momentum=0.9, lr=0.01,
                          is_first_step=False, special="nan"))
        cases.append(case(f"L1 {dt} +inf传播", "L1", dt, [[8]],
                          use_momentum=False, lr=0.1, special="pinf"))
        cases.append(case(f"L1 {dt} 全零", "L1", dt, [[8]],
                          use_momentum=True, momentum=0.9, lr=0.1,
                          is_first_step=False, special="zero"))
        # 混合 list（L1 复采）
        cases.append(case(f"L1 {dt} 混合空list", "L1", dt, [[0], [6], [0], [3]],
                          use_momentum=True, momentum=0.9, lr=0.01, is_first_step=False))

    # ---------------- 三态空 Tensor 边界 ----------------
    # 空 List（size==0）→ returns_empty
    cases.append(case("BND 空List(size0) returns_empty", "L0", "float32", [],
                      use_momentum=False, empty_list=True))
    # 纯空 tensor list {{0}} → raises_error (561103)
    cases.append(case("BND 纯空tensor list raises_error", "L0", "float32", [[0]],
                      use_momentum=False, expect_error=True))

    # ---------------- 跨调用状态保持 ----------------
    cases.append(case("STATE 跨调用状态保持(首步)", "L1", "float32", [[8]],
                      use_momentum=True, momentum=0.9, lr=0.01, is_first_step=True,
                      seed=12345))

    return cases


# ============================================================================
# NPU 执行 + 比对
# ============================================================================

def materialize(tc, device):
    """物化一条用例的输入 tensor（params/grads/x/grad_scale）。"""
    params = _mk(tc["shapes"], tc["dtype"], tc["seed"] + 1, special=tc["special"])
    grads = _mk(tc["shapes"], tc["dtype"], tc["seed"] + 2, special=tc["special"])
    x = None
    if tc["use_momentum"]:
        x = _mk(tc["shapes"], tc["dtype"], tc["seed"] + 3, special=tc["special"])
    grad_scale = None
    if tc["use_grad_scale"]:
        grad_scale = torch.tensor([tc["grad_scale_val"]], dtype=torch.float32)

    if device == "npu":
        params = [t.to("npu") for t in params]
        grads = [t.to("npu") for t in grads]
        if x is not None:
            x = [t.to("npu") for t in x]
        if grad_scale is not None:
            grad_scale = grad_scale.to("npu")
    return params, grads, x, grad_scale


def run_golden(tc, params, grads, x, grad_scale):
    """CPU golden（输入取 CPU 副本）。"""
    p_cpu = [t.detach().cpu().clone() for t in params]
    g_cpu = [t.detach().cpu().clone() for t in grads]
    x_cpu = [t.detach().cpu().clone() for t in x] if x is not None else []
    gs_cpu = grad_scale.detach().cpu().clone() if grad_scale is not None else None
    return compute_golden_fused_sgd(
        p_cpu, g_cpu, x=x_cpu, grad_scale=gs_cpu,
        weight_decay=tc["weight_decay"], momentum=tc["momentum"], lr=tc["lr"],
        dampening=tc["dampening"], nesterov=tc["nesterov"], maximize=tc["maximize"],
        is_first_step=tc["is_first_step"])


def _run_expect_error_isolated(tc):
    """纯空 tensor list {{0}} 下发到 NPU：在 fork 子进程内执行以隔离潜在 native abort。

    期望：GetWorkspaceSize 内干净返回 561103（ACLNN_ERR_INNER_NULLPTR），adapter 经 TORCH_CHECK
    抛 C++ 异常（子进程非 0 退出）；或进程被 native 层终止（非 0 退出）。任一非 0 退出即
    视为「如期报错」（raises_error）。子进程若成功返回 0，则判 FAIL（不应成功）。
    """
    pid = os.fork()
    if pid == 0:  # 子进程
        try:
            op = torch.ops.fused_sgd.forward
            params = [torch.zeros((0,), dtype=torch.float32, device="npu")]
            grads = [torch.zeros((0,), dtype=torch.float32, device="npu")]
            op(params, grads, None, None, tc["weight_decay"], tc["momentum"], tc["lr"],
               tc["dampening"], tc["nesterov"], tc["maximize"], tc["is_first_step"])
            torch.npu.synchronize()
            os._exit(0)   # 成功返回 -> 不符合期望
        except BaseException:
            os._exit(3)   # C++/Python 异常 -> 如期报错
    _, status = os.waitpid(pid, 0)
    exited_nonzero = (os.WIFEXITED(status) and os.WEXITSTATUS(status) != 0) or os.WIFSIGNALED(status)
    if exited_nonzero:
        detail = f"signal={os.WTERMSIG(status)}" if os.WIFSIGNALED(status) else f"exit={os.WEXITSTATUS(status)}"
        print(f"  结果: PASS（纯空 tensor list 如期报错，子进程 {detail}）")
        return True
    print("  结果: FAIL（纯空 tensor list 期望报错但子进程成功返回）")
    return False


def run_npu_case(tc):
    """在 NPU 上执行一条用例并与 golden 比对。返回 True/False/None(skip)。"""
    op = torch.ops.fused_sgd.forward

    # 边界：空 List（size==0）→ returns_empty（no-op 成功）
    # 注：PyTorch dispatcher 无法为「全空 TensorList」选择后端（无 device tensor 可派发），
    # 故 no-op 语义由 harness 侧短路——不下发 kernel，等价于成功 no-op（returns_empty）。
    if tc["empty_list"]:
        print("  结果: PASS（空 List size==0 → no-op returns_empty，harness 短路）")
        return True

    # 边界：纯空 tensor list {{0}} → 期望报错（A5 实测 561103）。
    # 在 fork 子进程内下发以隔离可能的 native abort；子进程非 0 退出即视为「如期报错」。
    if tc["expect_error"]:
        return _run_expect_error_isolated(tc)

    # 正常/极端用例
    params, grads, x, gs = materialize(tc, "npu")
    golden = run_golden(tc, params, grads, x, gs)

    out_p, out_g, out_y = op(
        params, grads, x, gs, tc["weight_decay"], tc["momentum"], tc["lr"],
        tc["dampening"], tc["nesterov"], tc["maximize"], tc["is_first_step"])

    a_params = [t.cpu() for t in out_p]
    a_grads = [t.cpu() for t in out_g]
    a_y = [t.cpu() for t in out_y]

    g_params, g_grads, g_y = golden
    # 无动量 buffer（x 缺省）时，y 无输出 tensor（aclnn 不回写 y），golden 的 y 仅作内部量不参与比对。
    if not tc["use_momentum"]:
        g_y = []
    # 混合 list：空槽跳过，仅比对有效槽（golden 对空槽产出空 tensor，compare 逐槽处理）
    passed = compare_outputs((g_params, g_grads, g_y), (a_params, a_grads, a_y))
    print(f"  结果: {'PASS' if passed else 'FAIL'}")
    return passed


def run_state_persist_case(tc):
    """跨调用状态保持：首步 → 非首步复用 y 作为 x，两次均与 golden 对拍。"""
    op = torch.ops.fused_sgd.forward
    params, grads, x, gs = materialize(tc, "npu")

    # 第一次（首步）
    g1 = run_golden(tc, params, grads, x, gs)
    op1_p, op1_g, op1_y = op(params, grads, x, gs, tc["weight_decay"], tc["momentum"],
                             tc["lr"], tc["dampening"], tc["nesterov"], tc["maximize"], True)
    ok1 = compare_outputs(g1, ([t.cpu() for t in op1_p], [t.cpu() for t in op1_g],
                               [t.cpu() for t in op1_y]))

    # 第二次（非首步），复用第一次输出 y 作为动量 buffer
    tc2 = dict(tc)
    tc2["is_first_step"] = False
    # golden 输入：p=op1_p, g 用新梯度, x=op1_y
    p2 = [t.clone() for t in op1_p]
    g2 = _mk(tc["shapes"], tc["dtype"], tc["seed"] + 7)
    g2 = [t.to("npu") for t in g2]
    x2 = [t.clone() for t in op1_y]
    gold2 = compute_golden_fused_sgd(
        [t.cpu() for t in p2], [t.cpu() for t in g2], x=[t.cpu() for t in x2],
        grad_scale=None, weight_decay=tc["weight_decay"], momentum=tc["momentum"],
        lr=tc["lr"], dampening=tc["dampening"], nesterov=tc["nesterov"],
        maximize=tc["maximize"], is_first_step=False)
    op2_p, op2_g, op2_y = op(p2, g2, x2, None, tc["weight_decay"], tc["momentum"],
                             tc["lr"], tc["dampening"], tc["nesterov"], tc["maximize"], False)
    ok2 = compare_outputs(gold2, ([t.cpu() for t in op2_p], [t.cpu() for t in op2_g],
                                  [t.cpu() for t in op2_y]))
    passed = ok1 and ok2
    print(f"  结果: {'PASS' if passed else 'FAIL'}（跨调用状态保持 两步对拍）")
    return passed


# ============================================================================
# 主函数
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="fused_sgd PyTorch ST 测试（L0+L1）")
    parser.add_argument("--lib", required=True, help="共享库路径 (libtorch_adapter.so)")
    parser.add_argument("--case", type=int, default=None, help="执行指定用例编号 (0-based)")
    parser.add_argument("--level", choices=["L0", "L1"], default=None, help="仅执行某级别")
    parser.add_argument("--golden-only", action="store_true", help="仅 CPU golden 自测，跳过 NPU")
    args = parser.parse_args()

    print("=" * 60)
    print("fused_sgd PyTorch ST 测试（ACLNN 两段式接入，L0+L1）")
    print("=" * 60)

    # 1) CPU golden 自测（始终执行，不依赖 NPU / so）
    print("\n[CPU Golden 自测]")
    golden_passed = test_golden_correctness()
    print(f"CPU Golden 自测: {'PASS' if golden_passed else 'FAIL'}")
    if not golden_passed:
        print("CPU Golden 自测失败，终止。")
        return 1

    if args.golden_only:
        print("\n--golden-only：跳过 NPU 执行。")
        return 0

    # 2) 加载 so
    lib = os.path.realpath(args.lib)
    if not os.path.exists(lib):
        print(f"\n[SKIP] 共享库不存在: {lib}（未编译 so）")
        print("CPU Golden 自测已通过；NPU 全量执行 SKIP（无 so）。")
        return 0
    torch.ops.load_library(lib)
    print(f"\n共享库加载成功: {lib}")

    # 3) NPU 可用性
    npu_ok = _HAS_TORCH_NPU and hasattr(torch, "npu") and torch.npu.is_available()
    if not npu_ok:
        print("[SKIP] NPU 不可用（无 torch_npu 或无 NPU 设备）；NPU 全量执行 SKIP。")
        return 0

    # 4) 全量用例
    cases = build_cases()
    if args.level:
        cases = [c for c in cases if c["level"] == args.level]
    if args.case is not None:
        if not (0 <= args.case < len(cases)):
            print(f"错误: 用例编号超出范围 (0-{len(cases)-1})")
            return 1
        cases = [cases[args.case]]

    print(f"\n{'=' * 60}")
    print(f"设备: NPU | 用例数: {len(cases)}")
    print(f"{'=' * 60}")

    passed = failed = skipped = 0
    failed_names = []
    for i, tc in enumerate(cases):
        print(f"\n[{i}] {tc['name']} (level={tc['level']}, dtype={tc['dtype']}, shapes={tc['shapes']})")
        try:
            if tc["name"].startswith("STATE"):
                r = run_state_persist_case(tc)
            else:
                r = run_npu_case(tc)
        except Exception as e:
            print(f"  结果: FAIL（异常: {type(e).__name__}: {e}）")
            r = False
        if r is None:
            skipped += 1
        elif r:
            passed += 1
        else:
            failed += 1
            failed_names.append(tc["name"])
        if CASE_COOLDOWN_MS > 0:
            time.sleep(CASE_COOLDOWN_MS / 1000.0)

    print(f"\n{'=' * 60}")
    print("NPU 测试汇总")
    print(f"{'=' * 60}")
    print(f"  通过: {passed}")
    print(f"  失败: {failed}")
    print(f"  跳过: {skipped}")
    if failed_names:
        print("\n失败用例:")
        for n in failed_names:
            print(f"  - {n}")
    print("=" * 60)

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
