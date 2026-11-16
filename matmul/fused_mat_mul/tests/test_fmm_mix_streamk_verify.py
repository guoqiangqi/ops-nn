#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Validate BF16 FusedMatMul Mix StreamK Add/Mul precision.

The 25 shapes target the DAV_3510 StreamK admission regions: the first 15
belong to pure SK and the remaining 10 to DPSK. Each shape runs Add and Mul,
giving 50 deterministic cases. The first shape uses batch size 2 to target the
batch Mix path; the remaining shapes use 2-D inputs. Actual tiling depends on
the device and runtime. USE_FP32_ADD explicitly requests high-precision fusion.
The reference is an independent NPU FP32 MatMul plus FP32 epilogue followed by
one BF16 output cast.

Run:
  ASCEND_RT_VISIBLE_DEVICES=5 python3 test_fmm_mix_streamk_verify.py
"""

import os
import time

import torch
import torch_npu


# (name, M, N, K). M/N are 256-aligned to remain in the StreamK regions.
STREAM_K_SHAPES = [
    ("sk_01", 256, 256, 4096),
    ("sk_02", 256, 512, 4160),
    ("sk_03", 512, 256, 4352),
    ("sk_04", 256, 768, 8192),
    ("sk_05", 512, 512, 8256),
    ("sk_06", 256, 1024, 12288),
    ("sk_07", 512, 768, 12352),
    ("sk_08", 768, 768, 4096),
    ("sk_09", 1024, 512, 4160),
    ("sk_10", 512, 1024, 4352),
    ("sk_11", 768, 1024, 8192),
    ("sk_12", 1024, 768, 8256),
    ("sk_13", 1024, 1024, 4096),
    ("sk_14", 256, 4096, 4160),
    ("sk_15", 2048, 512, 4352),
    ("dpsk_01", 256, 8448, 4096),
    ("dpsk_02", 512, 4352, 4160),
    ("dpsk_03", 768, 2816, 4352),
    ("dpsk_04", 1024, 2304, 8192),
    ("dpsk_05", 1280, 1792, 8256),
    ("dpsk_06", 1536, 1536, 4096),
    ("dpsk_07", 1792, 1280, 4160),
    ("dpsk_08", 2048, 1280, 4352),
    ("dpsk_09", 2304, 1024, 8192),
    ("dpsk_10", 2816, 768, 8256),
]
FUSED_OPS = ("add", "mul")
TOTAL_CASES = len(STREAM_K_SHAPES) * len(FUSED_OPS)
CASE_FILTER = {
    int(case_id)
    for case_id in os.environ.get("FMM_GENERALIZED_CASES", "").split(",")
    if case_id.strip()
}
LOOP_COUNT = int(os.environ.get("FMM_GENERALIZED_LOOPS", "1"))
if LOOP_COUNT < 1:
    raise ValueError("FMM_GENERALIZED_LOOPS must be positive")
DEVICE_INIT_RETRIES = max(1, int(os.environ.get("FMM_DEVICE_INIT_RETRIES", "3")))


def make_input(shape, profile, seed):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    if profile == 0:
        value = torch.rand(shape, generator=generator) * 0.02 - 0.01
    elif profile == 1:
        value = torch.rand(shape, generator=generator) - 0.5
    elif profile == 2:
        value = torch.randn(shape, generator=generator) * 0.05
    elif profile == 3:
        value = torch.rand(shape, generator=generator) * 0.009 + 0.001
    else:
        value = torch.randn(shape, generator=generator) * 0.001
    return value.to(torch.bfloat16)


def bf16_ulp_distance(actual, golden):
    actual_bits = (
        actual.reshape(-1).contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    )
    golden_bits = (
        golden.reshape(-1).contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    )
    actual_ordered = torch.where(
        (actual_bits & 0x8000) != 0, 0xFFFF - actual_bits, actual_bits + 0x8000
    )
    golden_ordered = torch.where(
        (golden_bits & 0x8000) != 0, 0xFFFF - golden_bits, golden_bits + 0x8000
    )
    return (actual_ordered - golden_ordered).abs()


def verify(actual, golden):
    actual_cpu = actual.cpu().reshape(-1)
    golden_cpu = golden.cpu().reshape(-1)
    actual_fp32 = actual_cpu.float()
    golden_fp32 = golden_cpu.float()
    close = torch.isclose(actual_fp32, golden_fp32, rtol=1e-3, atol=1e-3)
    ulp_match = torch.isfinite(actual_fp32) & torch.isfinite(golden_fp32)
    ulp_match &= bf16_ulp_distance(actual_cpu, golden_cpu) <= 1
    passed = close | ulp_match
    failed = int((~passed).sum())
    max_abs = float((actual_fp32 - golden_fp32).abs().max())
    return failed == 0, failed, passed.numel(), max_abs


def run_case(case_id, name, m, n, k, op_type):
    profile = (case_id - 1) % 5
    seed = 20260814 + case_id * 17
    x1 = make_input((m, k), profile, seed)
    x2 = make_input((k, n), profile, seed + 1)
    x3 = make_input((m, n), profile, seed + 2)
    if name == "sk_01":
        x1, x2, x3 = [tensor.unsqueeze(0).repeat(2, 1, 1) for tensor in (x1, x2, x3)]
    x1_npu, x2_npu, x3_npu = x1.npu(), x2.npu(), x3.npu()

    start = time.perf_counter()
    actual = torch_npu.npu_fused_matmul(
        x1_npu, x2_npu, x3=x3_npu, fused_op_type=op_type
    )
    torch.npu.synchronize()
    elapsed = time.perf_counter() - start

    matmul = torch.matmul(x1_npu.float(), x2_npu.float())
    if op_type == "add":
        golden = (matmul + x3_npu.float()).to(torch.bfloat16)
    else:
        golden = (matmul * x3_npu.float()).to(torch.bfloat16)
    torch.npu.synchronize()

    passed, failed, total, max_abs = verify(actual, golden)
    status = "PASS" if passed else "FAIL"
    print(
        f"[{case_id:02d}/{TOTAL_CASES}] {status} {name} {op_type} "
        f"M={m} N={n} K={k} profile={profile} "
        f"failed={failed}/{total} max_abs={max_abs:.4e} time={elapsed:.3f}s",
        flush=True,
    )
    del x1, x2, x3, x1_npu, x2_npu, x3_npu, actual, matmul, golden
    torch.npu.empty_cache()
    return passed


def initialize_device():
    for attempt in range(1, DEVICE_INIT_RETRIES + 1):
        try:
            torch.npu.set_device(0)
            health = torch.ones(1, device="npu")
            torch.npu.synchronize()
            del health
            return
        except RuntimeError:
            if attempt == DEVICE_INIT_RETRIES:
                raise
            print(
                f"NPU initialization failed, retrying ({attempt}/{DEVICE_INIT_RETRIES})",
                flush=True,
            )
            time.sleep(5)


def selected_cases():
    cases = []
    for shape_index, shape in enumerate(STREAM_K_SHAPES):
        for op_index, op_type in enumerate(FUSED_OPS):
            case_id = shape_index * len(FUSED_OPS) + op_index + 1
            if not CASE_FILTER or case_id in CASE_FILTER:
                cases.append((case_id, *shape, op_type))
    return cases


def main():
    torch_npu.npu.matmul.cube_math_type = torch_npu.npu.CubeMathType.USE_FP32_ADD
    initialize_device()
    cases = selected_cases()
    if not cases:
        raise ValueError("FMM_GENERALIZED_CASES did not select any cases")

    print(
        f"FusedMatMul Mix StreamK test: {len(cases)} selected, loops={LOOP_COUNT}",
        flush=True,
    )
    passed = 0
    failed = 0
    for _ in range(LOOP_COUNT):
        for case_id, name, m, n, k, op_type in cases:
            if run_case(case_id, name, m, n, k, op_type):
                passed += 1
            else:
                failed += 1

    total = passed + failed
    print(f"Results: {passed} passed, {failed} failed, {total} total", flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
