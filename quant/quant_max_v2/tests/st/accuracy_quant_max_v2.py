#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""CPU FP64 golden vs NPU small ops vs fused QuantMaxV2.

Run after installing the operator and its torch extension. Results are JSON so
that failed and passing cases remain inspectable after a remote run.
"""

import argparse
import json
from pathlib import Path

import torch
import torch_npu  # noqa: F401 - registers the NPU backend

try:
    from cann_ops_nn_custom.ops.quant.quant_max_v2 import quant_max
except RuntimeError:
    # Source-tree runs register once through the canonical package scan.
    from cann_ops_nn.ops.quant.quant_max_v2 import quant_max


MIN_ERR = 1e-7
ERR_THRESHOLD = 2 ** (-8)
CV_MAX_RE = 2.0
CV_AVER_RE = 1.2
CV_RMSE = 1.2


# 384-group cumulative boundaries on 8192 rows (P0-1 unlock verification).
_G384_ROWS = [21 * (i + 1) if i < 383 else 8192 for i in range(384)]

CASES = [
    ("dynamic_fp16_g2_large", (4096, 2048), torch.float16, None, [2048, 4096]),
    ("dynamic_fp32_g2_large", (2048, 2048), torch.float32, None, [1024, 2048]),
    ("dynamic_fp16_g384", (8192, 2048), torch.float16, None, _G384_ROWS),
    ("dynamic_tensor_bf16", (128, 256), torch.bfloat16, None, None),
    ("static_tensor_fp16", (128, 256), torch.float16, [0.125], None),
    ("dynamic_group_bf16", (12, 256), torch.bfloat16, None, [0, 3, 3, 12]),
    ("dynamic_group_zero_bf16", (12, 256), torch.bfloat16, None, [0, 1, 1, 12]),
    (
        "static_group_fp32",
        (12, 256),
        torch.float32,
        [0.25, 0.5, 1.0, 2.0],
        [0, 3, 3, 12],
    ),
    (
        "static_group_fp16",
        (12, 256),
        torch.float16,
        [0.25, 0.5, 1.0, 2.0],
        [0, 3, 3, 12],
    ),
    ("dynamic_tensor_e5m2", (128, 256), torch.bfloat16, None, None),
    (
        "static_group_e5m2",
        (12, 256),
        torch.float32,
        [0.25, 0.5, 1.0, 2.0],
        [0, 3, 3, 12],
    ),
    ("dynamic_tensor_hifloat8", (128, 256), torch.bfloat16, None, None),
    ("dynamic_group_hifloat8", (12, 256), torch.bfloat16, None, [0, 3, 3, 12]),
]


def segments(rows, boundaries):
    ends = [rows] if boundaries is None else boundaries
    start = 0
    for end in ends:
        yield start, end
        start = end


def cpu_golden(x, scale, boundaries, dst_type_max):
    """Compute reduction and multiplication on CPU in FP64 before output cast."""
    x64 = x.to(torch.float64)
    prequant = torch.empty_like(x64)
    amax = []
    y_scale = []
    for g, (start, end) in enumerate(segments(x.shape[0], boundaries)):
        segment = x64[start:end]
        maximum = segment.abs().max().item() if segment.numel() else 0.0
        amax.append(maximum)
        q = (
            scale[g]
            if scale is not None
            else (dst_type_max / maximum if maximum else 0.0)
        )
        if scale is None:
            y_scale.append(maximum / dst_type_max if maximum and dst_type_max else 0.0)
        prequant[start:end] = segment * q
    return (
        prequant,
        torch.tensor(amax, dtype=x.dtype),
        (torch.tensor(y_scale, dtype=torch.float32) if scale is None else None),
    )


def npu_small_ops(x, scale, boundaries, dst_type_max, out_dtype):
    """Same operation using PyTorch small ops on NPU, starting from CPU inputs .npu()."""
    parts = []
    maxima = []
    y_scales = []
    for g, (start, end) in enumerate(segments(x.shape[0], boundaries)):
        segment = x[start:end].float()
        maximum = (
            segment.abs().amax()
            if segment.numel()
            else torch.zeros((), device=x.device)
        )
        maxima.append(maximum)
        q = (
            scale[g]
            if scale is not None
            else torch.where(
                maximum > 0,
                dst_type_max / torch.clamp_min(maximum, 1e-30),
                torch.zeros_like(maximum),
            )
        )
        if scale is None:
            y_scales.append(
                torch.where(
                    maximum > 0, maximum / dst_type_max, torch.zeros_like(maximum)
                )
            )
        if segment.numel():
            product = segment * q
            parts.append(product if out_dtype is None else product.to(out_dtype))
    y = (
        torch.cat(parts, dim=0)
        if parts
        else torch.empty(x.shape, device=x.device, dtype=out_dtype or torch.float32)
    )
    return (
        y,
        torch.stack(maxima).to(x.dtype),
        (torch.stack(y_scales) if scale is None else None),
    )


def errors(actual, expected):
    actual = actual.float().cpu()
    expected = expected.float().cpu()
    delta = (actual - expected).abs()
    return {
        "max_abs": float(delta.max()) if delta.numel() else 0.0,
        "mean_abs": float(delta.mean()) if delta.numel() else 0.0,
        "rmse": float(delta.square().mean().sqrt()) if delta.numel() else 0.0,
    }


def compare_cv(golden, reference, actual):
    """Compare fused error with the NPU small-op error against CPU golden."""
    golden = golden.detach().to(torch.float64).cpu()
    reference = reference.detach().to(torch.float32).cpu()
    actual = actual.detach().to(torch.float32).cpu()

    def measures(value):
        absolute = torch.abs(value - golden)
        relative = absolute / (torch.abs(golden) + MIN_ERR)
        return {
            "max_relative": float(relative.max()) if relative.numel() else 0.0,
            "mean_relative": float(relative.mean()) if relative.numel() else 0.0,
            "rmse": float(torch.sqrt(torch.mean(absolute.square())))
            if absolute.numel()
            else 0.0,
        }

    small = measures(reference)
    fused = measures(actual)
    rates = {
        "max_relative": fused["max_relative"]
        / max(small["max_relative"], ERR_THRESHOLD),
        "mean_relative": fused["mean_relative"]
        / max(small["mean_relative"], ERR_THRESHOLD),
        "rmse": fused["rmse"] / max(small["rmse"], ERR_THRESHOLD),
    }
    passed = (
        rates["max_relative"] < CV_MAX_RE
        and rates["mean_relative"] < CV_AVER_RE
        and rates["rmse"] < CV_RMSE
    )
    return {"pass": passed, "small": small, "fused": fused, "rates": rates}


def run_case(case, dst_type):
    name, shape, dtype, scales, boundaries = case
    generator = torch.Generator().manual_seed(20261015)
    x_cpu = (torch.randn(shape, generator=generator) * 2).to(dtype)
    x_cpu[0] = 0
    x_npu = x_cpu.npu()
    scale_npu = (
        None if scales is None else torch.tensor(scales, dtype=torch.float32).npu()
    )
    group_npu = (
        None
        if boundaries is None
        else torch.tensor(boundaries, dtype=torch.int64).npu()
    )
    dst_type_max = 15.0
    # Align with the kernel/golden: FP8 types override dst_type_max to the
    # type's own maximum finite value (E5M2->57344, E4M3->448).
    effective_dst_type_max = {35: 57344.0, 36: 448.0}.get(dst_type, dst_type_max)
    round_mode = "round" if dst_type == 34 else "rint"
    out_dtype = {35: torch.float8_e5m2, 36: torch.float8_e4m3fn}.get(dst_type)

    prequant_cpu, amax_cpu, y_scale_cpu = cpu_golden(
        x_cpu, scales, boundaries, effective_dst_type_max
    )
    y_fused, y_scale_fused, amax_fused = quant_max(
        x_npu,
        scale_npu,
        group_npu,
        round_mode=round_mode,
        dst_type=dst_type,
        dst_type_max=dst_type_max,
    )
    torch.npu.synchronize()
    result = {
        "case": name,
        "dst_type": dst_type,
        "shape": list(shape),
        "dtype": str(dtype),
    }
    # amax is a mandatory output now.
    result["amax_fused_vs_cpu"] = errors(amax_fused, amax_cpu)
    result["amax_abs_pass"] = result["amax_fused_vs_cpu"]["max_abs"] <= (
        0.03125
        if dtype == torch.bfloat16
        else 0.001
        if dtype == torch.float16
        else 1e-6
    )

    if scales is None:
        result["y_scale_fused_vs_cpu"] = errors(y_scale_fused, y_scale_cpu)
        result["y_scale_abs_pass"] = (
            y_scale_fused.dtype == torch.float32
            and result["y_scale_fused_vs_cpu"]["max_abs"] <= 1e-5
        )
    else:
        # Design contract: static quantization returns a shape-[0] fp32
        # placeholder for y_scale (aclnn passes nullptr; no values produced).
        result["y_scale_pass"] = y_scale_fused is None or (
            y_scale_fused.dtype == torch.float32 and y_scale_fused.numel() == 0
        )

    if out_dtype is not None:
        y_small, amax_small, y_scale_small = npu_small_ops(
            x_npu, scale_npu, boundaries, effective_dst_type_max, out_dtype
        )
        if scales is None:
            result["y_scale_small_vs_cpu"] = errors(y_scale_small, y_scale_cpu)
        cpu_cast = prequant_cpu.to(out_dtype)
        result["y_fused_vs_cpu"] = errors(y_fused, cpu_cast)
        result["y_small_vs_cpu"] = errors(y_small, cpu_cast)
        result["y_fused_vs_small"] = errors(y_fused, y_small)
        result["amax_small_vs_cpu"] = errors(amax_small, amax_cpu)
        result["y_cv"] = compare_cv(prequant_cpu, y_small, y_fused)
        result["y_legacy_rmse_pass"] = result["y_fused_vs_cpu"]["rmse"] <= (
            result["y_small_vs_cpu"]["rmse"] + 0.15
        )
        result["y_pass"] = result["y_cv"]["pass"]
    else:
        prequant_small, amax_small, y_scale_small = npu_small_ops(
            x_npu, scale_npu, boundaries, effective_dst_type_max, None
        )
        if scales is None:
            result["y_scale_small_vs_cpu"] = errors(y_scale_small, y_scale_cpu)
        result["amax_small_vs_cpu"] = errors(amax_small, amax_cpu)
        result["_hifloat8_buffers"] = (
            y_fused.cpu(),
            prequant_cpu,
            prequant_small.cpu(),
        )
    result["amax_cv"] = compare_cv(amax_cpu, amax_small, amax_fused)
    result["amax_pass"] = result["amax_abs_pass"] and result["amax_cv"]["pass"]
    if scales is None:
        result["y_scale_cv"] = compare_cv(y_scale_cpu, y_scale_small, y_scale_fused)
        result["y_scale_pass"] = (
            result["y_scale_abs_pass"] and result["y_scale_cv"]["pass"]
        )
    return result


def finalize_hifloat8(result):
    import numpy as np
    from en_dtypes import hifloat8

    # All NPU calls finish before importing NumPy or en_dtypes.
    fused_cpu, prequant_cpu, small_cpu = result.pop("_hifloat8_buffers")
    golden_bits = (
        prequant_cpu.numpy().astype(np.float32).astype(hifloat8).view(np.uint8)
    )
    fused_bits = fused_cpu.numpy()
    small_bits = small_cpu.numpy().astype(hifloat8).view(np.uint8)

    def decode(bits):
        return torch.from_numpy(bits.view(hifloat8).astype(np.float32))

    result["y_fused_vs_cpu"] = errors(decode(fused_bits), decode(golden_bits))
    result["y_small_vs_cpu"] = errors(decode(small_bits), decode(golden_bits))
    result["y_fused_vs_small"] = errors(decode(fused_bits), decode(small_bits))
    result["y_fused_vs_cpu_bit_equal_rate"] = float(np.mean(fused_bits == golden_bits))
    result["y_small_vs_cpu_bit_equal_rate"] = float(np.mean(small_bits == golden_bits))
    result["y_cv"] = compare_cv(prequant_cpu, decode(small_bits), decode(fused_bits))
    result["y_legacy_rmse_pass"] = result["y_fused_vs_cpu"]["rmse"] <= (
        result["y_small_vs_cpu"]["rmse"] + 0.15
    )
    result["y_pass"] = result["y_cv"]["pass"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = []
    for case in CASES:
        dst_type = (
            34
            if case[0].endswith("hifloat8")
            else 35
            if case[0].endswith("e5m2")
            else 36
        )
        result = run_case(case, dst_type)
        results.append(result)
    for result in results:
        if "_hifloat8_buffers" in result:
            finalize_hifloat8(result)
        print(json.dumps(result, ensure_ascii=False), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if any(
        not r["amax_pass"] or not r["y_scale_pass"] or not r["y_pass"] for r in results
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
