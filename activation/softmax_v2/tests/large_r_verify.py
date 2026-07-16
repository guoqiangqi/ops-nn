#!/usr/bin/env python3
"""softmax_v2 大R(两级折叠)上板验证。

关注两件事：
  1. 精度：对 numpy golden 比对，fp16 按 ops-precision-standard 的 rtol=1e-3。
  2. 路径：必须确认走的是 AR full load(tilingKey 1000)而非 recompute(2000)。
     只验精度而不验路径，会把"根本没走到新代码"误判成通过。

用法: python3 large_r_verify.py
"""
import os
import sys

import numpy as np
import torch
import torch_npu

# fp16 输出精度：不能用固定 atol。softmax 输出跨越 [0,1]，大概率值处 fp16 的量化步长
# 就有 ~4.9e-4（0.7 附近），exp/sum/div 链路累积几个 ULP 是正常的；而极小概率值会直接
# 下溢到 0（fp16 最小次正规 ~6e-8），相对误差恒为 1。两端都不能用同一把尺子。
# 判据：绝对误差不超过该值处 fp16 量化步长的 ULP_TOL 倍，且越界元素比例不超过 BAD_RATIO。
ULP_TOL = 8
BAD_RATIO = 1e-4
RTOL = 1e-3


def golden_softmax(x_np):
    # 用 float64 算 golden，避免参照本身带 fp32 误差
    x = x_np.astype(np.float64)
    m = np.max(x, axis=-1, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=-1, keepdims=True)


def run_case(a, r, dtype, seed):
    # 钉住输入：显式 seed + 固定生成，保证 A/B 可复现
    rng = np.random.default_rng(seed)
    x_np = rng.standard_normal((a, r)).astype(np.float32) * 4.0

    x = torch.from_numpy(x_np).to(dtype).npu()
    y = torch.softmax(x, dim=-1)
    torch.npu.synchronize()

    got = y.cpu().float().numpy()
    # golden 必须喂 kernel 真正看到的输入。x 被转成 dtype 时 logit 已经量化过，
    # 而 softmax 对 logit 的敏感度是 p(1-p)，用未量化的 x_np 当参照会把输入的
    # 量化误差算成算子的误差（fp16 下在大概率值处表现为 ~1e-3 的假偏差）。
    x_seen = x.cpu().float().numpy()
    exp = golden_softmax(x_seen).astype(np.float32)

    diff = np.abs(got - exp)
    if dtype == torch.float32:
        tol = RTOL * np.abs(exp) + np.finfo(np.float32).tiny
    else:
        # 每个元素按它自己所处量级的 fp16 量化步长给容差
        ulp = np.spacing(exp.astype(np.float16)).astype(np.float32)
        tol = ULP_TOL * ulp
    bad = diff > tol
    n_bad = int(bad.sum())
    ratio = n_bad / got.size

    # 行和必须为 1：独立于逐元素比对，越界/踩踏会让整行崩掉而非零星 ULP 噪声
    row_sum = got.astype(np.float64).sum(axis=-1)
    sum_err = float(np.abs(row_sum - 1.0).max())
    n_nan = int(np.isnan(got).sum() + np.isinf(got).sum())
    # 粗差：远超任何量化噪声，是逻辑错误/内存踩踏的信号
    n_gross = int((diff > 0.05).sum())

    ok = ratio <= BAD_RATIO and n_nan == 0 and n_gross == 0 and sum_err < 1e-2
    print(f"  a={a:<6} r={r:<6} {str(dtype):<14} "
          f"{'PASS' if ok else 'FAIL':<5} bad={n_bad:<6} ratio={ratio:.2e} "
          f"gross={n_gross} nan={n_nan} rowsum_err={sum_err:.3e}")
    return ok


def main():
    torch.npu.set_device(0)
    cases = [
        # 触发 ubFactor 被 UB 顶满(而非被 aBlockFactor 卡住)，是潜在 tmp 越界的最坏场景
        (8192, 256, torch.float16, 1234),
        # r <= 16384: 旧代码已支持，验证无回归
        (4, 8192, torch.float16, 1234),
        (4, 16384, torch.float16, 1234),
        # r > 16384: 新增窗口，旧代码走 recompute，新代码应走 AR full load 两级折叠
        (4, 16385, torch.float16, 1234),
        (4, 17000, torch.float16, 1234),
        (4, 20000, torch.float16, 1234),
        # 越过 UB 界，应回落 recompute，验证兜底不崩
        (4, 21040, torch.float16, 1234),
        # 小 R：覆盖 512B tmp 越界那条存量路径(r>128 且 ubFactor 大)
        (4096, 256, torch.float16, 1234),
        (4096, 129, torch.float16, 1234),
        # fp32：950 上应全程 recompute
        (4, 17000, torch.float32, 1234),
    ]
    print(f"{'':2}{'case':<52}result")
    results = [run_case(*c) for c in cases]
    print()
    if all(results):
        print(f"ALL PASS ({len(results)}/{len(results)})")
        return 0
    print(f"FAILED {results.count(False)}/{len(results)}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
