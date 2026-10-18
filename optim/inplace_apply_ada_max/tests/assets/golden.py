#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""TTK kernel TestSpec for inplace_apply_ada_max.

AdaMax optimizer single-step inplace update, aligned with the CANN
InplaceApplyAdaMax operator (arch35, Ascend950).

Formula:
    m  = beta1 * m + (1 - beta1) * grad
    v  = max(beta2 * v, abs(grad))
    lr_adj = lr / (1 - beta1_power)
    var = var - lr_adj * (m / (v + epsilon))

Inputs (9): var, m, v, beta1_power, lr, beta1, beta2, epsilon, grad
Outputs (3): var, m, v  (inplace alias with inputs of the same name)
Attr (1): use_locking (bool, default=False, semantic placeholder)

Precision:
    When input dtype is FP16, ALL inputs are upcast to FP32 BEFORE
    any computation (not interleaved). The result is cast back to the
    original dtype (spec numerical_stability: fp32_compute_path_for_fp16,
    CAST_RINT round-to-nearest-even).

Third-party oracle (spec.yaml reference_oracle):
    tensorflow.raw_ops.ApplyAdaMax — epsilon added to the denominator
    (v + epsilon), same as CANN. Referenced declaratively via third_party;
    TTK executes it in an isolated subprocess on the XPU server. PyTorch
    torch.optim.Adamax is NOT equivalent (epsilon added to |g|, see
    REQUIREMENTS §3) and is not declared; the OA/LT baseline's torch
    re-implementation (ThirdPartyImpl) was dropped because golden and
    third_party must not be same-source (GOLDEN.05).
    Structural limitation (I-021): tf.raw_ops.ApplyAdaMax is single-output
    (in-place semantics — it returns only the updated var), so the
    third-party cross_check covers the var output only; the m/v outputs are
    covered by this golden's own formula implementation, which was
    cross-validated against an independent numpy reimplementation and the
    kernel (see GOLDEN_CROSSCHECK.md).

Registration:
    "inplace_apply_ada_max" — union of both repos' golden registration
    paths (two independently frozen copies of the baseline registration
    were cross-checked byte-identical during golden sourcing). No torch
    API name is registered: torch.optim.Adamax is Python-level only (no
    aten kernel, no op-plugin entry mapping a torch API to
    aclnnInplaceApplyAdaMax), so the torch-registration gate does not open.

Import discipline: torch is imported lazily inside function bodies only —
TTK loads this file inside the aclnn process where aclrt is already
initialized, and a module-level competitor-framework import risks SIGSEGV.
"""

import numpy

__spec__ = {
    "inplace_apply_ada_max": "InplaceApplyAdaMaxTestSpec",
    "InplaceApplyAdaMax": "InplaceApplyAdaMaxTestSpec",
}


def _is_low_precision(dtype_str):
    s = str(dtype_str).lower()
    return "float16" in s


class InplaceApplyAdaMaxTestSpec:
    """InplaceApplyAdaMax 算子测试规范（kernel 流程，numpy 入参）。"""

    def golden(
        var,
        m,
        v,
        beta1_power,
        lr,
        beta1,
        beta2,
        epsilon,
        grad,
        use_locking=False,
        **kwargs,
    ):
        import torch

        input_dtypes = kwargs.get("input_dtypes", [])
        orig_dtype = str(input_dtypes[0]) if input_dtypes else "float32"
        if kwargs.get("golden_mode") == "Promote" and not _is_low_precision(orig_dtype):
            # TTK Promote 已按 DTYPE_PROMOTE_MAP 把输入抬高一档(fp16→fp32,
            # fp32→fp64), 抬档后 input_dtypes 不再是算子原生 dtype。此处还原
            # 原生 dtype, 否则 golden 以 FP32 透传, 随后 TTK 溢出归一(>65504→
            # ±inf)与本算子契约 CAST_RINT 边界(≥65520→inf, (65504,65520)→
            # 65504, REQUIREMENTS §4)在溢出窄带不一致, 产生 inf-vs-65504 假FAIL
            # (任务10钉死数据复现定性, 证据见 LOG.md)。本算子仅 fp16/fp32
            # (opDef dtype 声明), 无 bf16 歧义。
            if orig_dtype == "float32":
                orig_dtype = "float16"
            elif orig_dtype == "float64":
                orig_dtype = "float32"
        need_upcast = _is_low_precision(orig_dtype)

        def _np_to_torch(arr):
            """numpy -> torch."""
            return torch.from_numpy(numpy.asarray(arr))

        # === Upcast ALL inputs to FP32 BEFORE any computation ===
        var = _np_to_torch(var)
        m = _np_to_torch(m)
        v = _np_to_torch(v)
        beta1_power = _np_to_torch(beta1_power)
        lr = _np_to_torch(lr)
        beta1 = _np_to_torch(beta1)
        beta2 = _np_to_torch(beta2)
        epsilon = _np_to_torch(epsilon)
        grad = _np_to_torch(grad)

        if need_upcast:
            var = var.to(torch.float32)
            m = m.to(torch.float32)
            v = v.to(torch.float32)
            beta1_power = beta1_power.to(torch.float32)
            lr = lr.to(torch.float32)
            beta1 = beta1.to(torch.float32)
            beta2 = beta2.to(torch.float32)
            epsilon = epsilon.to(torch.float32)
            grad = grad.to(torch.float32)

        # === Computation (all in FP32 when upcast) ===
        m_out = torch.add(torch.mul(beta1, m), torch.mul(torch.sub(1.0, beta1), grad))

        v_out = torch.maximum(torch.mul(beta2, v), torch.abs(grad))

        _lr_f64 = numpy.float64(lr.cpu().item())
        _b1p_f64 = numpy.float64(beta1_power.cpu().item())
        lr_adj = torch.tensor(
            numpy.float32(_lr_f64 / (numpy.float64(1.0) - _b1p_f64)), dtype=m_out.dtype
        )

        var_out = torch.sub(
            var, torch.mul(lr_adj, torch.div(m_out, torch.add(v_out, epsilon)))
        )

        # === Cast back to original dtype for FP16 (matching kernel output) ===
        if "float16" in orig_dtype.lower():
            var_out = var_out.to(torch.float16)
            m_out = m_out.to(torch.float16)
            v_out = v_out.to(torch.float16)

        # === torch -> numpy ===
        return [t.cpu().numpy() for t in (var_out, m_out, v_out)]

    third_party = {"tf": "tf.raw_ops.ApplyAdaMax"}

    tolerance = {
        "float32": {"standard": "cross_check", "level": "L0"},
        "float16": {"standard": "cross_check", "level": "L0"},
    }
