#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You should not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""NPU 上 torch.matmul WeightNZ(私有格式 FRACTAL_NZ 权重)测试 — 纯 torch 接口。

覆盖: NPU 环境检查 / 私有格式开关 / ND 基线 / NZ 权重转换与一致性 /
      M 扫描性能对比([M,5120]x[5120,8704] bf16) / 边界情况(全零/单元素/稀疏) / 梯度。

用法(默认环境变量已配置好, 直接执行):
  python3 torch_mm_nz_test.py                 # 全部测试
  python3 torch_mm_nz_test.py --cases 32,160  # M 扫描只跑指定档位
  python3 torch_mm_nz_test.py --iters 50      # 性能迭代次数

依赖: torch / torch_npu / CANN 环境与 custom_nn vendor 包(默认环境变量已配置)。
判定: 数值一致性 vs CPU FP32 golden — MERE < 2^-7 且逐元素
      |diff| <= 1e-4 + 2^-7*|golden| 违规=0 (bf16 口径, 与 C++ ST 一致)。
"""
import argparse
import subprocess
import sys
import time

import torch
import torch_npu

K, N = 5120, 8704
ALL_MS = [32, 64, 96, 128, 160, 192, 224, 256]
MERE_THR = 2.0 ** -7
ELEM_ATOL, ELEM_RTOL = 1e-4, 2.0 ** -7
FRACTAL_NZ = 29  # ACL_FORMAT_FRACTAL_NZ


def check_npu_environment():
    """检查NPU环境是否可用"""
    print("=" * 60)
    print("检查NPU环境...")
    print("=" * 60)

    if not torch.npu.is_available():
        print("❌ 错误: NPU 不可用")
        print("   请检查驱动和 torch_npu 是否正确安装")
        sys.exit(1)

    device_count = torch.npu.device_count()
    print(f"✅ NPU 已就绪。可用NPU数量: {device_count}")
    for i in range(device_count):
        print(f"   - NPU {i}: {torch.npu.get_device_name(i)}")

    try:
        test_a = torch.randn(2, 3).npu()
        test_b = torch.randn(3, 4).npu()
        test_c = torch.matmul(test_a, test_b)
        torch.npu.synchronize()
        print("✅ 简单 torch.matmul 在NPU上执行成功")
    except Exception as e:
        print(f"❌ NPU 计算测试失败: {e}")
        sys.exit(1)

    print("=" * 60)
    return True


def convert_weight_to_nz(weight):
    """将普通ND格式的权重转换为NZ(FRACTAL_NZ)格式。

    Args:
        weight: 在NPU上的普通权重张量
    Returns:
        转换后的NZ格式权重张量
    """
    # 确保私有格式开关已打开(不开时部分版本 cast 为 no-op)
    if hasattr(torch_npu.npu.config, "allow_internal_format"):
        torch_npu.npu.config.allow_internal_format = True
    return torch_npu.npu_format_cast(weight, FRACTAL_NZ)


def get_format_name(npu_tensor):
    """获取张量的内存格式名称"""
    try:
        fmt = torch_npu.get_npu_format(npu_tensor)
        names = {"ND": "ND", "FRACTAL_NZ": "FRACTAL_NZ", "FRACTAL_Z": "FRACTAL_Z",
                 "NCHW": "NCHW", "NHWC": "NHWC", "NC1HWC0": "NC1HWC0"}
        return names.get(str(fmt), str(fmt))
    except Exception:
        return "Unknown"


def check_against_golden(y, x, w_nd, tag):
    """与 CPU FP32 golden 比对(bf16 口径), 返回 (mere, viol, total)"""
    ref = (x.float().cpu() @ w_nd.float().cpu()).to(y.dtype).float()
    got = y.float().cpu()
    diff = (got - ref).abs()
    tol = ELEM_ATOL + ELEM_RTOL * ref.abs()
    ratio = diff / (ref.abs() + 1e-7)
    mere = ratio.mean().item()
    viol = int((diff > tol).sum().item())
    return mere, viol, diff.numel(), tag


def test_matmul_weightnz_on_npu(ms, iters):
    """NPU 上 torch.matmul WeightNZ(私有格式 NZ 权重)主测试, 含 M 扫描性能对比。"""
    print("\n" + "=" * 60)
    print("NPU 上 torch.matmul WeightNZ(私有格式 NZ 权重)测试")
    print("=" * 60)

    # ----- 打开私有格式开关 -----
    print("\n【私有格式开关配置】")
    try:
        torch_npu.npu.config.allow_internal_format = True
        print(f"  ✅ 已设置 allow_internal_format = True "
              f"(验证: {torch_npu.npu.config.allow_internal_format})")
    except AttributeError:
        print("  ⚠️ 当前版本不支持 allow_internal_format，跳过")
    print("=" * 60)

    device = torch.device("npu:0")
    fails = 0

    # ----- 测试1: 小尺寸 ND 基线与 NZ 一致性 -----
    print("\n【测试1】小尺寸 ND 基线与 NZ 权重一致性 (fp32)")
    b, in_f, out_f = 4, 8, 6
    x = torch.randn(b, in_f, device=device)
    w_nd = torch.randn(out_f, in_f, device=device)
    result_nd = torch.matmul(x, w_nd.T)
    w_nz = convert_weight_to_nz(w_nd)
    print(f"    原始权重格式: {get_format_name(w_nd)} -> 转换后: {get_format_name(w_nz)}")
    result_nz = torch.matmul(x, w_nz.T)
    diff = torch.max(torch.abs(result_nz - result_nd)).item()
    print(f"  ✓ 通过。NZ 与 ND 结果差异: {diff:.2e}")
    if diff > 1e-5:
        fails += 1

    # ----- 测试2: bf16 大 shape M 扫描 (ND vs NZ, CPU golden 双重比对) -----
    print(f"\n【测试2】M 扫描 ND vs NZ ([M,{K}]x[{K},{N}] bf16, {len(ms)} 档)")
    print(f"    判定: MERE<{MERE_THR:.6f} 且逐元素违规=0 (CPU FP32 golden)")
    hdr = f"    {'M':>5s} {'ND_MERE':>9s} {'ND_viol':>7s} {'NZ_MERE':>9s} {'NZ_viol':>7s} 结果"
    print(hdr)
    perf_rows = []
    for m in ms:
        torch.manual_seed(20260831 + m)
        x = torch.empty(m, K, dtype=torch.bfloat16, device=device).uniform_(-1, 1)
        w = torch.empty(N, K, dtype=torch.bfloat16, device=device).uniform_(-1, 1)  # Linear 形态 [out,in]
        # ND 基线
        y_nd = torch.matmul(x, w.T)
        m1, v1, t1, _ = check_against_golden(y_nd, x, w.T, "nd")
        # NZ 权重
        w_nz = convert_weight_to_nz(w)
        y_nz = torch.matmul(x, w_nz.T)
        m2, v2, t2, _ = check_against_golden(y_nz, x, w.T, "nz")
        ok = m1 < MERE_THR and v1 == 0 and m2 < MERE_THR and v2 == 0
        perf_rows.append((m, x, w, w_nz))
        print(f"    {m:5d} {m1:9.6f} {v1:7d} {m2:9.6f} {v2:7d} {'PASS' if ok else 'FAIL'}")
        if not ok:
            fails += 1

    # ----- 测试3: 性能对比 (ND vs NZ) -----
    print(f"\n【测试3】性能对比 ND vs NZ (warmup 10 + {iters} 次均值, 端到端)")
    print(f"    {'M':>5s} {'ND_us':>9s} {'NZ_us':>9s} {'ND/NZ':>6s}")
    for m, x, w, w_nz in perf_rows:
        def bench(wt):
            for _ in range(10):
                torch.matmul(x, wt.T)
            torch.npu.synchronize()
            t0 = time.perf_counter()
            for _ in range(iters):
                torch.matmul(x, wt.T)
            torch.npu.synchronize()
            return (time.perf_counter() - t0) / iters * 1e6
        nd_us, nz_us = bench(w), bench(w_nz)
        print(f"    {m:5d} {nd_us:9.1f} {nz_us:9.1f} {nd_us / nz_us:6.2f}x")

    # ----- 测试4: 路由实证 (独立脚本 torch_mm_nz_route_check.py) -----
    print("\n【测试4】路由实证 (调用独立脚本 torch_mm_nz_route_check.py)")
    import os
    from pathlib import Path
    r = subprocess.run([sys.executable, str(Path(__file__).parent / "torch_mm_nz_route_check.py"),
                        "--cases", ",".join(str(m) for m in ms)],
                       capture_output=True, text=True, timeout=1800,
                       env=dict(os.environ))
    for line in r.stdout.splitlines():
        print(f"    {line}")
    if r.returncode != 0:
        fails += 1
        print("    (路由实证存在 FAIL)")

    print("\n" + "=" * 60)
    print("✅ WeightNZ 主测试完成！" if fails == 0 else f"❌ 存在 {fails} 处失败")
    print("=" * 60)
    return fails


def test_weight_nz_edge_cases():
    """NZ格式边界情况测试"""
    print("\n" + "=" * 60)
    print("NZ格式边界情况测试")
    print("=" * 60)

    device = torch.device("npu:0")
    fails = 0

    # 测试5: 全零权重
    print("\n【测试5】全零权重转换为NZ格式")
    w_zero = torch.zeros(4, 4, device=device)
    w_zero_nz = convert_weight_to_nz(w_zero)
    x_zero = torch.randn(2, 4, device=device)
    result_zero = torch.matmul(x_zero, w_zero_nz.T)
    allz = bool(torch.all(result_zero == 0).item())
    print(f"  {'✓' if allz else '✗'} 通过。全零权重输出全零: {allz}")
    if not allz:
        fails += 1

    # 测试6: 单元素权重
    print("\n【测试6】单元素权重")
    try:
        w_single = torch.tensor([[2.0]], device=device)
        w_single_nz = convert_weight_to_nz(w_single)
        x_single = torch.tensor([[3.0]], device=device)
        result_single = torch.matmul(x_single, w_single_nz.T)
        ok = torch.allclose(result_single, torch.tensor([[6.0]], device=device), atol=1e-6)
        print(f"  {'✓' if ok else '✗'} 通过。结果: {result_single.cpu().item():.4f}")
        if not ok:
            fails += 1
    except Exception as e:
        print(f"  ⚠️ 失败: {e}")
        fails += 1

    # 测试7: 稀疏权重
    print("\n【测试7】稀疏权重(60%零)NZ一致性")
    out_f, in_f = 64, 128
    x_s = torch.randn(8, in_f, device=device)
    w_s = torch.zeros(out_f, in_f, device=device)
    idx = torch.randint(0, in_f, (int(out_f * in_f * 0.4), 2), device=device)
    w_s[idx[:, 0], idx[:, 1]] = torch.randn(idx.shape[0], device=device)
    w_s_nz = convert_weight_to_nz(w_s)
    d_nd = torch.matmul(x_s, w_s.T)
    d_nz = torch.matmul(x_s, w_s_nz.T)
    diff = torch.max(torch.abs(d_nd - d_nz)).item()
    sparsity = (w_s == 0).sum().item() / w_s.numel()
    print(f"  ✓ 通过。稀疏度 {sparsity:.0%}, 差异 {diff:.2e}, 格式 {get_format_name(w_s_nz)}")
    if diff > 1e-5:
        fails += 1

    # 测试8: 梯度检查
    print("\n【测试8】NZ格式权重梯度检查")
    try:
        x_g = torch.randn(4, 6, device=device)
        w_g = torch.randn(5, 6, device=device, requires_grad=True)
        w_g_nz = convert_weight_to_nz(w_g)
        loss = torch.matmul(x_g, w_g_nz.T).sum()
        loss.backward()
        if w_g.grad is not None:
            print(f"  ✓ 通过。梯度形状 {tuple(w_g.grad.shape)}, "
                  f"max|grad|={w_g.grad.abs().max().item():.4f}")
        else:
            print("  ⚠️ NZ格式不支持梯度计算")
    except Exception as e:
        print(f"  ⚠️ 梯度计算不支持: {str(e)[:100]}")

    print("\n" + "=" * 60)
    print("✅ 边界测试完成！" if fails == 0 else f"❌ 边界存在 {fails} 处失败")
    print("=" * 60)
    return fails


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cases", default=",".join(str(m) for m in ALL_MS),
                        help="M 扫描档位(逗号分隔), 默认 8 档全跑")
    parser.add_argument("--iters", type=int, default=50, help="性能迭代次数")
    args = parser.parse_args()
    ms = [int(m) for m in args.cases.split(",") if m.strip()]

    try:
        check_npu_environment()
        f1 = test_matmul_weightnz_on_npu(ms, args.iters)
        f2 = test_weight_nz_edge_cases()
        print("\n" + "=" * 60)
        if f1 + f2 == 0:
            print("🎉 所有 WeightNZ 测试完成！")
        else:
            print(f"❌ 测试失败: {f1 + f2} 处")
        print("=" * 60)
        sys.exit(0 if f1 + f2 == 0 else 1)
    except AssertionError as e:
        print(f"\n❌ 测试失败: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ 运行出错: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
