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

"""MatMul WeightNZ 路由实证独立脚本(从 torch_mm_nz_test.py 测试4抽出)。

用子进程开 CANN 日志执行 NZ 权重 matmul, 逐档抓取三重证据, 确认是否走到 MatMulV3:
  1. route=V3-forced / native   — vendor 包 SC2 shape-aware 路由 (M<128 强制 V3)
  2. aclnnMatmulWeightNz        — WeightNZ 私有格式专用算子入口
  3. storage_format=FRACTAL_NZ  — 权重存储为私有 NZ 格式

用法(默认环境变量已配置好, 直接执行):
  python3 torch_mm_nz_route_check.py                 # 8 档全扫
  python3 torch_mm_nz_route_check.py --cases 32,160  # 指定档位

判定: 每档 route 与 M 阈值匹配(M<128 -> V3-forced, M>=128 -> native),
      WeightNz 入口与 FRACTAL_NZ 格式必须命中。
退出码: 0=全部符合预期  1=存在不符  2=前置检查失败。
"""
import argparse
import os
import subprocess
import sys

K, N = 5120, 8704
ALL_MS = [32, 64, 96, 128, 160, 192, 224, 256]
V3_M_MAX = 128  # SC2 路由阈值


def probe_case(m):
    """子进程开 CANN 日志执行单档 NZ matmul, 返回 (route, wnz, nz_fmt)。"""
    code = (f"import torch, torch_npu\n"
            f"try:\n"
            f"    torch_npu.npu.config.allow_internal_format = True\n"
            f"except Exception:\n"
            f"    pass\n"
            f"x = torch.empty({m}, {K}, dtype=torch.bfloat16, device='npu').uniform_(-1, 1)\n"
            f"w = torch.empty({N}, {K}, dtype=torch.bfloat16, device='npu').uniform_(-1, 1)\n"
            f"w = torch_npu.npu_format_cast(w, 29)\n"
            f"y = torch.matmul(x, w.T)\n"
            f"torch.npu.synchronize()\n")
    env = dict(os.environ)
    env.update(ASCEND_GLOBAL_LOG_LEVEL="1", ASCEND_SLOG_PRINT_TO_STDOUT="1")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True,
                       text=True, timeout=900, env=env)
    out = r.stdout + r.stderr
    route = "V3-forced" if "route=V3-forced" in out else (
            "native" if "route=native" in out else "")
    wnz = "aclnnMatmulWeightNz" in out
    nz_fmt = "storage_format = FRACTAL_NZ" in out
    return route, wnz, nz_fmt, out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", default=",".join(str(m) for m in ALL_MS),
                    help="M 档位(逗号分隔), 默认 8 档全扫")
    args = ap.parse_args()
    ms = [int(m) for m in args.cases.split(",") if m.strip()]

    try:
        import torch  # noqa: F401
        import torch_npu  # noqa: F401
    except ImportError as e:
        print(f"[CHECK-FAIL] torch/torch_npu 不可用: {e}")
        return 2

    print("=" * 72)
    print(" MatMul WeightNZ 路由实证 (SC2 路由 / WeightNz 入口 / FRACTAL_NZ 存储)")
    print(f" [M,{K}]x[{K},{N}] bf16 | 预期: M<{V3_M_MAX} -> route=V3-forced, M>={V3_M_MAX} -> native")
    print("=" * 72)
    print(f"{'M':>5s} {'route':>10s} {'WeightNz':>9s} {'NZ格式':>8s} 预期路由 结果")
    fails = 0
    for m in ms:
        route, wnz, nz_fmt, _ = probe_case(m)
        expect = "V3-forced" if m < V3_M_MAX else "native"
        ok = (route == expect) and wnz and nz_fmt
        if ok:
            print(f"{m:5d} {route:>10s} {'命中':>7s} {'命中':>6s} {expect:>10s} PASS")
        else:
            fails += 1
            print(f"{m:5d} {route or '(未捕获)':>10s} {'命中' if wnz else '未命中':>7s} "
                  f"{'命中' if nz_fmt else '未命中':>6s} {expect:>10s} FAIL")
    print("=" * 72)
    print(f" 结论: {'ALL PASS' if fails == 0 else f'FAILED({fails})'}  "
          f"({len(ms)} 档, M<{V3_M_MAX} 走 MatMulV3{' 已确认' if fails == 0 else ' 存在异常'})")
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
