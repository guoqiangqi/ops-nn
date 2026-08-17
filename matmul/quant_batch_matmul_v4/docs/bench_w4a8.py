# -*- coding: utf-8 -*-
"""w4a8 (A8W4 K_G) 310P 性能基准：测量 npu_quant_matmul 稳态单次调用时延。

用法:
  python3 bench_w4a8.py                    # 默认 M=1 K=512 N=1024
  W4A8_K=4096 W4A8_N=4096 BENCH_ITERS=200 python3 bench_w4a8.py

输出: us/call(含 host 侧 I4ZN 参考换算成本, 便于对比"被消除的 host 预处理")
"""
import os
import time
import torch
import torch_npu


def nd_to_ndpack(x2):
    K, N = x2.shape
    nib = x2.to(torch.uint8) & 0x0F
    nib = nib.reshape(K, N // 2, 2)
    packed = (nib[..., 1] << 4) | nib[..., 0]
    return packed.reshape(-1).view(torch.int32).reshape(K, N // 8)


def nd_to_i4zn_cost(x2_cpu):
    """被 kernel 内转换取代的 host 侧预排布成本(CPU 排布 + H2D), 仅作参照。"""
    K, N = x2_cpu.shape
    t0 = time.perf_counter()
    KF, NG = K // 64, N // 16
    nib = x2_cpu.to(torch.uint8) & 0x0F
    nib = nib.reshape(KF, 64, NG, 16).permute(0, 2, 3, 1).reshape(KF, NG, 16, 32, 2)
    packed = (nib[..., 1] << 4) | nib[..., 0]
    zn = packed.reshape(-1).view(torch.int32).reshape(K, N // 8).npu()
    torch.npu.synchronize()
    return (time.perf_counter() - t0) * 1e6


def main():
    M = int(os.environ.get("W4A8_M", "1"))
    K = int(os.environ.get("W4A8_K", "512"))
    N = int(os.environ.get("W4A8_N", "1024"))
    iters = int(os.environ.get("BENCH_ITERS", "100"))
    warmup = 10
    group_size = 256

    x1 = torch.arange(K, dtype=torch.int8).unsqueeze(0).repeat(M, 1)
    x2 = (torch.arange(K * N, dtype=torch.int32) % 7 + 1).reshape(K, N)
    torch.manual_seed(20260813)
    y_offset = torch.randn([N], dtype=torch.float32)
    x1_scale = torch.tensor([0.2, 0.3, 0.5], dtype=torch.float32)[:M].reshape(M, 1)
    x2_scale = ((torch.arange(K // group_size * N) % 5) * 0.1 + 0.1).reshape(K // group_size, N).float()

    x1_npu = x1.npu()
    x2_npu = nd_to_ndpack(x2).npu()          # ND int4 打包 (转换在 kernel 内)
    y_offset_npu = y_offset.npu()
    x1_scale_npu = x1_scale.npu()
    x2_scale_npu = torch_npu.npu_trans_quant_param(
        x2_scale.npu().reshape([K // group_size * N])).reshape([K // group_size, N])
    group_size_list = [0, 0, group_size]

    def call():
        return torch_npu.npu_quant_matmul(
            x1_npu, x2_npu, scale=x2_scale_npu, offset=y_offset_npu,
            pertoken_scale=x1_scale_npu, bias=None, output_dtype=torch.float16,
            group_sizes=group_size_list)

    for _ in range(warmup):
        out = call()
    torch.npu.synchronize()

    t0 = time.perf_counter()
    for _ in range(iters):
        out = call()
    torch.npu.synchronize()
    us = (time.perf_counter() - t0) / iters * 1e6

    host_us = nd_to_i4zn_cost(x2)
    print(f"[bench] M={M} K={K} N={N} iters={iters}: "
          f"op={us:.1f} us/call | host_i4zn_prep(参照,一次性)={host_us:.1f} us")


if __name__ == "__main__":
    main()
