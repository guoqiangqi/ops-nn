# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details on how to use this file.
# You should have received a copy of the License along with this program. If not, see <http://www.gnu.org/licenses/>.
# ----------------------------------------------------------------------------------------------------------

# ============================================================================
# Selu torch 通路冒烟测试脚本(三件套之一)
#
# 直接调用 torch.nn.functional.selu(NPU),与 numpy 参考实现比对。
# 参考实现与 ops/Selu/golden.py(T2.3 交付)的 _selu_f32 同构:
#   y = scale * (max(0, x) + min(0, alpha * (exp(x) - 1)))
#   alpha = 1.6732632423543772, scale = 1.0507009873554805
# dtype 策略与 spec.yaml 一致: fp16/bf16 在 fp32 空间计算后回 cast(RNE)。
#
# torch.selu 语义域为浮点 dtype(参考 oracle 声明 available_for_dtype);
# int32/int8 探针记录框架层拒绝形态(aclnn 层 161002 拦截),不计冒烟失败。
# ============================================================================

import sys

import numpy as np

ALPHA = 1.6732632423543772
SCALE = 1.0507009873554805

TOL = {"float32": 1e-4, "float16": 1e-3, "bfloat16": 4e-3}


def selu_f32(x):
    x = np.asarray(x, dtype=np.float32)
    neg = np.minimum(np.float32(ALPHA) * np.expm1(np.minimum(x, np.float32(0.0))), np.float32(0.0))
    pos = np.maximum(x, np.float32(0.0))
    return np.asarray(np.float32(SCALE) * (pos + neg), dtype=np.float32)


def run_case(name, x_f32, torch_dtype):
    import torch
    import torch.nn.functional as F

    tol = TOL[str(torch_dtype).split(".")[-1]]
    x_cpu = torch.from_numpy(x_f32.copy()).to(torch_dtype)
    y = F.selu(x_cpu.npu()).cpu()
    torch.npu.synchronize()
    # golden 策略与 golden.py _selu_torch 一致: 先按声明 dtype 量化输入,再在 fp32 空间计算,RNE 回 cast
    golden = torch.from_numpy(selu_f32(x_cpu.float().numpy())).to(torch_dtype)
    ok = bool(torch.allclose(y.float(), golden.float(), rtol=tol, atol=tol))
    rel = float(((y.float() - golden.float()).abs() / golden.float().abs().clamp_min(1e-30)).max())
    return name, ok, rel


def run_intercept_probe(name, np_input, torch_dtype):
    """int 域探针: torch.selu 语义域为浮点,记录框架层拒绝形态。"""
    import torch
    import torch.nn.functional as F

    x_npu = torch.from_numpy(np_input).to(torch_dtype).npu()
    try:
        y = F.selu(x_npu)
        torch.npu.synchronize()
        return name, "UNEXPECTED-PASS", str(y.dtype)
    except Exception as e:
        text = str(e)
        code = "161002" if "161002" in text else "OTHER"
        return name, f"INTERCEPTED({code})", text.splitlines()[0][:120]


def main():
    import os

    import torch

    print(f"SMOKE_PID={os.getpid()}")
    print(f"torch={torch.__version__}")
    results = []
    rng = np.random.default_rng(20261013)

    results.append(run_case("P1 fp32 random", rng.uniform(-8, 8, (64, 128)).astype(np.float32), torch.float32))

    special = np.array([0.0, -0.0, 1.0, -1.0, -20.0, 100.0, -100.0, 1e-8], dtype=np.float32)
    results.append(run_case("P2 fp32 special", special, torch.float32))

    results.append(run_case("P3 fp16 random", rng.uniform(-8, 8, (32, 64)).astype(np.float32), torch.float16))
    results.append(run_case("P4 bf16 random", rng.uniform(-8, 8, (32, 64)).astype(np.float32), torch.bfloat16))
    results.append(run_case("P5 fp32 large-shape", rng.uniform(-30, 30, (1 << 16,)).astype(np.float32), torch.float32))

    results.append(
        run_intercept_probe("P6 int32 domain-probe", rng.integers(-1000, 1000, (16, 16)).astype(np.int32), torch.int32)
    )
    results.append(
        run_intercept_probe("P7 int8 domain-probe", rng.integers(-100, 100, (16, 16)).astype(np.int8), torch.int8)
    )

    print(f"\n{'=' * 60}")
    print("Selu torch-path smoke results (torch.nn.functional.selu on NPU)")
    print(f"{'=' * 60}")
    failed = 0
    for name, status, detail in results:
        if status is True:
            print(f"  {name}: PASSED (max_rel={detail:.3e})")
        elif status is False:
            failed += 1
            print(f"  {name}: FAILED (max_rel={detail:.3e})")
        else:
            print(f"  {name}: {status} [{detail}]")
    print(f"{'=' * 60}")
    n_pass = sum(1 for _, s, _ in results if s is True)
    print(f"Total: {len(results)}, precision-pass: {n_pass}, failed: {failed} (domain probes excluded)")
    if failed == 0:
        print("Status: PASSED")
        sys.exit(0)
    print("Status: PRECISION-FINDINGS (call-path verified; per-case verdicts 归 TTK 正式执行)")
    sys.exit(1)


if __name__ == "__main__":
    main()
