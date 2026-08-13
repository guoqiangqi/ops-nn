# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""
foreach_addcmul_scalar / foreach_addcmul_scalar_list / foreach_addcdiv_scalar 精度验证脚本

覆盖受 issue #4519 修改影响的全部 3 个算子：
  1. foreach_addcmul_scalar      — out = x1 + scalar * x2 * x3   （支持 int32）
  2. foreach_addcmul_scalar_list — out[i] = x1[i] + scalars[i] * x2[i] * x3[i] （支持 int32）
  3. foreach_addcdiv_scalar      — out = x1 + scalar * (x2 / x3) （仅 half/bf16/float，验证未受波及）

验证目标：
  - int32 大标量（>2^24）精度修复（issue #4519 回归）
  - 各 dtype 历史功能不受影响（float16/bfloat16/float32/int32）
  - scalar 与 scalar_list 两种调用形态

运行方式（NPU 环境，需安装 torch + torch_npu，且已编译安装修改后的算子包）：
  python test_foreach_addcmul_scalar_precision.py

判定标准：
  - int32 场景：NPU 输出与 CPU 参考精确相等（torch.equal, atol=0）
  - 浮点场景：NPU 输出与 CPU 参考 allclose（half/bf16 atol=1e-3, float32 atol=1e-4）
  - 全部通过打印 ALL PASSED，否则打印 FAILED 并列出失败用例
"""

import sys
import torch

try:
    import torch_npu  # noqa: F401  注册 NPU 后端
    HAS_NPU = True
except ImportError:
    HAS_NPU = False
    print("[WARN] 未检测到 torch_npu，将以 CPU 模式运行（无法验证 NPU 算子精度）")


def _to_npu(t):
    return t.npu() if HAS_NPU else t


_DTYPE_MAP = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
    "int32": torch.int32,
}


def _tol(dtype):
    """返回 (atol, rtol, exact)"""
    if dtype == "int32":
        return 0, 0, True
    if dtype in ("float16", "bfloat16"):
        return 1e-3, 1e-3, False
    return 1e-4, 1e-4, False


def _compare(out, ref, dtype):
    atol, rtol, exact = _tol(dtype)
    if exact:
        return torch.equal(out, ref), f"exact"
    return torch.allclose(out, ref, atol=atol, rtol=rtol), f"atol={atol}"


def _make_addcmul_inputs(dtype, shape, seed=0):
    """addcmul 测试输入：x1=0, x2=1, x3=1 => out = scalar * 1 * 1 = scalar。"""
    torch.manual_seed(seed)
    td = _DTYPE_MAP[dtype]
    x1 = torch.zeros(shape, dtype=td)
    x2 = torch.ones(shape, dtype=td)
    x3 = torch.ones(shape, dtype=td)
    return x1, x2, x3


def _make_addcdiv_inputs(dtype, shape, seed=0):
    """addcdiv 测试输入：x1=0, x2=scalar_proxy, x3=1 => out = scalar * (x2/x3)。
    为使 out 便于校验，取 x2 = 1, x3 = 1 => out = scalar。"""
    torch.manual_seed(seed)
    td = _DTYPE_MAP[dtype]
    x1 = torch.zeros(shape, dtype=td)
    x2 = torch.ones(shape, dtype=td)
    x3 = torch.ones(shape, dtype=td)
    return x1, x2, x3


# ============================================================
# 测试用例执行器
# ============================================================

def run_addcmul_scalar(dtype, scalar, shape=(16,), desc=""):
    """foreach_addcmul_scalar（单标量）。"""
    x1, x2, x3 = _make_addcmul_inputs(dtype, shape)
    ref = torch._foreach_addcmul([x1], [x2], [x3], scalar)[0]
    out = torch._foreach_addcmul([_to_npu(x1)], [_to_npu(x2)], [_to_npu(x3)], scalar)[0]
    out_cpu = out.cpu() if HAS_NPU else out
    passed, tol_str = _compare(out_cpu, ref, dtype)
    got = out_cpu.flatten()[0].item()
    exp = ref.flatten()[0].item()
    tag = "OK" if passed else "FAIL"
    return passed, f"[addcmul_scalar] dtype={dtype} scalar={scalar} shape={shape} {desc} -> {tag} (exp={exp} got={got}, {tol_str})"


def run_addcmul_scalar_list(dtype, scalars, shape=(16,), desc=""):
    """foreach_addcmul_scalar_list（标量列表）。"""
    n = len(scalars)
    x1s, x2s, x3s = [], [], []
    for i in range(n):
        x1, x2, x3 = _make_addcmul_inputs(dtype, shape, seed=i)
        x1s.append(x1); x2s.append(x2); x3s.append(x3)
    ref = torch._foreach_addcmul(x1s, x2s, x3s, scalars)
    out = torch._foreach_addcmul([_to_npu(t) for t in x1s], [_to_npu(t) for t in x2s], [_to_npu(t) for t in x3s], scalars)
    out_cpu = [t.cpu() if HAS_NPU else t for t in out]
    passed_all = all(_compare(o, r, dtype)[0] for o, r in zip(out_cpu, ref))
    tol_str = _compare(out_cpu[0], ref[0], dtype)[1] if out_cpu else "n/a"
    gots = [o.flatten()[0].item() for o in out_cpu]
    exps = [r.flatten()[0].item() for r in ref]
    tag = "OK" if passed_all else "FAIL"
    return passed_all, f"[addcmul_list] dtype={dtype} scalars={scalars} shape={shape} {desc} -> {tag} (exp={exps} got={gots}, {tol_str})"


def run_addcdiv_scalar(dtype, scalar, shape=(16,), desc=""):
    """foreach_addcdiv_scalar（单标量）。仅 half/bf16/float。"""
    x1, x2, x3 = _make_addcdiv_inputs(dtype, shape)
    ref = torch._foreach_addcdiv([x1], [x2], [x3], scalar)[0]
    out = torch._foreach_addcdiv([_to_npu(x1)], [_to_npu(x2)], [_to_npu(x3)], scalar)[0]
    out_cpu = out.cpu() if HAS_NPU else out
    passed, tol_str = _compare(out_cpu, ref, dtype)
    got = out_cpu.flatten()[0].item()
    exp = ref.flatten()[0].item()
    tag = "OK" if passed else "FAIL"
    return passed, f"[addcdiv_scalar] dtype={dtype} scalar={scalar} shape={shape} {desc} -> {tag} (exp={exp} got={got}, {tol_str})"


def main():
    if HAS_NPU:
        torch.npu.set_device(0)
        print(f"[INFO] NPU 可用，device={torch.npu.get_device_name(0)}")
    else:
        print("[INFO] CPU 模式（仅 CPU 参考，不验证 NPU）")

    results = []

    # ============================================================
    # 一、Issue #4519 核心回归：int32 大标量精度（addcmul）
    # ============================================================
    print("\n===== Issue #4519: int32 大标量精度回归（addcmul_scalar + addcmul_scalar_list）=====")
    big_scalars = [16777217, 16777218, 1 << 24, (1 << 25) + 1, 2147483647, -16777217, 0, 1, -2147483648]
    INT32_MAX = 2147483647
    INT32_MIN = -2147483648
    for s in big_scalars:
        results.append(run_addcmul_scalar("int32", s, shape=(16,), desc="issue4519"))
        # 标量列表第二个值需控制在 int32 范围内，避免 s+1 越界溢出
        s2 = max(INT32_MIN, min(INT32_MAX, s + 1))
        results.append(run_addcmul_scalar_list("int32", [s, s2], shape=(16,), desc="issue4519"))

    # 多 tensor 大标量列表
    results.append(run_addcmul_scalar_list("int32", [16777217, 16777218, 33554433], shape=(64,), desc="multi-big"))

    # ============================================================
    # 二、addcmul 历史功能回归：各 dtype 常规场景
    # ============================================================
    print("\n===== addcmul 历史功能回归：各 dtype =====")
    # 浮点小数值（float 中转无精度问题）
    for dtype in ("float16", "bfloat16", "float32"):
        for s in (1.5, 2.0, 0.5, -3.25):
            results.append(run_addcmul_scalar(dtype, s, shape=(32,), desc="regression"))
            results.append(run_addcmul_scalar_list(dtype, [s, s * 2], shape=(32,), desc="regression"))
    # int32 小数值
    for s in (1, 2, 100, -50):
        results.append(run_addcmul_scalar("int32", s, shape=(32,), desc="regression"))
        results.append(run_addcmul_scalar_list("int32", [s, s + 1], shape=(32,), desc="regression"))

    # ============================================================
    # 三、addcdiv 回归验证（确认未受 op 签名变更波及）
    # ============================================================
    print("\n===== addcdiv_scalar 回归验证（确认未受波及）=====")
    for dtype in ("float16", "bfloat16", "float32"):
        for s in (1.5, 2.0, 0.5, -3.25, 100.0):
            results.append(run_addcdiv_scalar(dtype, s, shape=(32,), desc="regression"))

    # ============================================================
    # 四、多 tensor / 多 dtype 混合场景
    # ============================================================
    print("\n===== 多 tensor 混合场景 =====")
    results.append(run_addcmul_scalar_list("int32", [1, 16777217, 2, 33554433], shape=(128,), desc="mixed-big-small"))
    results.append(run_addcmul_scalar_list("float32", [1.0, 2.0, 3.0, 4.0], shape=(128,), desc="multi"))
    results.append(run_addcmul_scalar_list("float16", [0.5, 1.5, 2.5], shape=(128,), desc="multi"))
    results.append(run_addcmul_scalar_list("bfloat16", [1.0, 2.0, 3.0], shape=(128,), desc="multi"))

    # ============================================================
    # 汇总
    # ============================================================
    print("\n===== 结果汇总 =====")
    fail_count = 0
    for passed, msg in results:
        print(msg)
        if not passed:
            fail_count += 1

    total = len(results)
    print(f"\n总计 {total} 用例，通过 {total - fail_count}，失败 {fail_count}")
    if fail_count == 0:
        print("ALL PASSED")
        return 0
    print("FAILED")
    return 1


if __name__ == "__main__":
    sys.exit(main())

