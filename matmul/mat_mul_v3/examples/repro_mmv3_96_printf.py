#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
单算子用例：触发 MatMulV3 high_performance_96
(MatMulUnAlignedSingleCoreSplitKKernelGmToL1)，观察 MMV3_96 设备 printf。

布局与模型侧一致：
  A storage (K, M)=(32352, 3088), view 为 A.T -> (M, K)
  B (K, N)=(32352, 4096)
  out (M, N)=(3088, 4096), bf16

运行注意：
  - 不要设置 ASCEND_CUSTOM_OPP_PATH 指向含不完整 libcust_opapi.so 的包，
    否则 LegacyMmCheckHitV3Shape 为空会回落到 MatMulV2，看不到 MMV3_96。
  - 带 printf 的 BF16 high_performance.o 需装到
    cann.../opp/vendors/custom_nn/.../mat_mul_v3/（或系统能选到的 vendor）。
  - printf 会打到 stdout，同时 dump 在 $ASCEND_WORK_PATH/printf/。
"""

import os
import sys

# 避免自定义 op_api 劫持 aclnnMatmul 导致走 MatMulV2
os.environ.pop("ASCEND_CUSTOM_OPP_PATH", None)
os.environ.setdefault("ASCEND_SLOG_PRINT_TO_STDOUT", "0")
# 设备 printf dump 落盘目录（单算子场景也会解析到 stdout）
os.environ.setdefault("ASCEND_WORK_PATH", "/tmp/mmv3_printf_work")
os.makedirs("/tmp/mmv3_printf_work", exist_ok=True)

import torch  # noqa: E402
import torch_npu  # noqa: E402, F401

M, K, N = 3088, 32352, 4096
DEV = int(os.environ.get("DEV", "0"))


def main():
    torch.npu.set_device(DEV)
    print(f"[host] device={DEV} shape M={M} K={K} N={N} dtype=bf16", flush=True)

    # storage: (K,M) contiguous, logical matmul uses A.T @ B
    a_store = torch.randn(K, M, dtype=torch.bfloat16, device=f"npu:{DEV}")
    b = torch.randn(K, N, dtype=torch.bfloat16, device=f"npu:{DEV}")
    a = a_store.t()  # view (M,K), strides (1, M) — 与模型 plog 一致
    print(
        f"[host] A shape={tuple(a.shape)} stride={a.stride()} contig={a.is_contiguous()}",
        flush=True,
    )
    print(
        f"[host] B shape={tuple(b.shape)} stride={b.stride()} contig={b.is_contiguous()}",
        flush=True,
    )

    torch.npu.synchronize()
    print("[host] launching matmul ...", flush=True)
    c = torch.matmul(a, b)
    torch.npu.synchronize()
    print(
        f"[host] done out={tuple(c.shape)} mean={float(c.float().mean()):.6f}",
        flush=True,
    )

    printf_dir = "/tmp/mmv3_printf_work/printf"
    cwd_printf = os.path.join(os.getcwd(), "printf")
    print(f"[host] check printf dump: {printf_dir} or {cwd_printf}", flush=True)
    for d in (printf_dir, cwd_printf, "."):
        if os.path.isdir(d):
            files = os.listdir(d)[:20]
            if files:
                print(f"[host] files in {d}: {files}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
