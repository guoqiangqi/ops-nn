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
"""TestSpec definitions for ApplyAdamW: Kernel/GEIR, ACLNN and Torch E2E.

Update rule (per docs/aclnnApplyAdamW.md; the previous golden's operation order
is preserved verbatim, only the executing framework changed):
    g_t   = -grad if maximize else grad
    m_t   = beta1 * m + (1 - beta1) * g_t
    v_t   = beta2 * v + (1 - beta2) * g_t * g_t
    b1_t  = beta1_power * beta1     (beta-power protocol, NOT a step counter)
    b2_t  = beta2_power * beta2
    v_eff = max(max_grad_norm, v_t) if amsgrad else v_t
    denom = sqrt(v_eff / (1 - b2_t)) + epsilon
    var   = var * (1 - lr * weight_decay) - lr * m_t / (1 - b1_t) / denom

Outputs: exactly three — var / m / v — as declared by @apply_adam_w_def.cpp
(Output("var"), Output("m"), Output("v")) and by the st CSV
(output_inplace_indexes="(0, 1, 2)"). The amsgrad running max is internal state
of the update, not an output of this operator, so it is never returned.

Registered names:
  - "apply_adam_w" / "ApplyAdamW"  <- CSV op_name (Kernel / GEIR path, numpy
                                      carrier; snake_case is the CSV dialect,
                                      CamelCase the GE/REG_OP type name)
  - "aclnnApplyAdamW"             <- CSV api_name (ACLNN path, torch carrier).
                                      Deployment verified by ABI probe:
                                      aclnnApplyAdamWGetWorkspaceSize is defined
                                      in the installed libopapi.so, and this
                                      operator ships op_api/aclnn_apply_adam_w.
  - "torch_npu.npu_apply_adam_w"  <- CSV api_name (Torch E2E path). Verified
                                      present in torch_npu 2.7.1.post6; the
                                      schema passes var/m/v through the ``out``
                                      list of the ``.out`` overload.

Benchmark: every spec golden() funnels into the module-level
``_benchmark_apply_adam_w`` — one shared torch basic-op composition owned by no
spec. Independence: torch-only, never calls the operator under test (no aclnn,
no npu dispatch, no device kernel, no reuse of DUT outputs). NumPy appears only
as an input/output carrier bridge (bf16 via int16 bit view) and never carries
the reference arithmetic.

Precision: BF16/FP16 carriers are up-cast to FP32 once, the whole update runs in
FP32 (mirroring the kernel), then each output is cast back to its input dtype.
Scalars keep their declared dtype and broadcast naturally, so the (1,)-shaped
scalars of the st CSV are not index-extracted.

Import rule: torch / ml_dtypes are imported lazily inside function bodies only,
so plugin discovery stays cheap.
"""

__spec__ = {
    "apply_adam_w": "ApplyAdamWKernelSpec",
    "ApplyAdamW": "ApplyAdamWKernelSpec",
    "aclnnApplyAdamW": "ApplyAdamWAclnnSpec",
    "torch_npu.npu_apply_adam_w": "ApplyAdamWTorchE2ESpec",
}

# Keep the legacy TTK loader working: newer runners resolve ``__spec__``, older
# probes only inspect ``__golden__``. Only the kernel entry is mirrored here —
# the aclnn / E2E goldens take torch carriers and different parameter names, so
# mapping them into the legacy dict would misbind.
__golden__ = {"kernel": {"apply_adam_w": "apply_adam_w_golden"}}

# Community default standard (stat_rel_err). cross_check is deliberately NOT
# pinned: it is a three-way comparison and TTK fails closed with GOLDEN_FAILURE
# when no third-party endpoint is alive. third_party is declared below, so
# `--compare cross_check --provider torch` enables three-way comparison whenever
# a GPU endpoint exists. The CSV per-case precision_tolerances /
# absolute_precision are injected separately (legacy namespace) and are left
# untouched — no tolerance is relaxed here.
_TOLERANCE = {
    "float32": {"standard": "stat_rel_err"},
    "float16": {"standard": "stat_rel_err"},
    "bfloat16": {"standard": "stat_rel_err"},
}


def _np_to_torch(x):
    """numpy ndarray -> torch tensor, bit-exact (bfloat16 via int16 bit view)."""
    import numpy as np
    import torch

    arr = np.asarray(x)
    if arr.dtype.name == "bfloat16":
        return torch.from_numpy(arr.view("int16")).view(torch.bfloat16)
    return torch.from_numpy(arr)


def _torch_to_np(t, dtype):
    """torch tensor -> numpy ndarray of ``dtype``, bit-exact for bfloat16."""
    import numpy as np
    import torch

    t = t.detach().cpu()
    if np.dtype(dtype).name == "bfloat16":
        import ml_dtypes

        return t.to(torch.bfloat16).view(torch.int16).numpy().view(ml_dtypes.bfloat16)
    return t.numpy().astype(dtype, copy=False)


def _as_torch(x):
    """Normalize a carrier to torch, preserving device for torch inputs.

    torch inputs are returned as-is — a GPU third-party leg must stay on its
    device, with no silent .cpu() round-trip; numpy inputs are bridged
    bit-exactly.
    """
    import torch

    if x is None:
        return None
    if isinstance(x, torch.Tensor):
        return x
    return _np_to_torch(x)


def _benchmark_apply_adam_w(
    var,
    m,
    v,
    beta1_power,
    beta2_power,
    lr,
    weight_decay,
    beta1,
    beta2,
    epsilon,
    grad,
    max_grad_norm=None,
    amsgrad=False,
    maximize=False,
):
    """Shared benchmark AdamW — module-level, owned by no spec.

    Pure torch basic-op composition evaluated in FP32. Returns the three torch
    FP32 tensors (var, m, v) in op-def output order; carrier/dtype restoration
    is the caller's job. Never touches the operator under test.
    """
    import torch

    def f32(x):
        t = _as_torch(x)
        return None if t is None else t.to(torch.float32)

    var_f, m_f, v_f, grad_f, mgn_f = (
        f32(var),
        f32(m),
        f32(v),
        f32(grad),
        f32(max_grad_norm),
    )
    b1p, b2p, lr_f, wd_f, b1_f, b2_f, eps_f = (
        f32(beta1_power),
        f32(beta2_power),
        f32(lr),
        f32(weight_decay),
        f32(beta1),
        f32(beta2),
        f32(epsilon),
    )

    g = -grad_f if maximize else grad_f
    m_out = m_f * b1_f + (1.0 - b1_f) * g
    v_out = v_f * b2_f + (1.0 - b2_f) * g * g

    # beta-power protocol: the powers are multiplied by beta, never derived from
    # a step counter (do not swap in the D / W-V2 step conventions).
    b1p_out = b1p * b1_f
    b2p_out = b2p * b2_f

    if amsgrad and mgn_f is not None:
        v_eff = torch.maximum(mgn_f, v_out)
    else:
        v_eff = v_out
    denom = torch.sqrt(v_eff / (1.0 - b2p_out)) + eps_f

    # Operation order is kept byte-for-byte equivalent to the previous golden:
    # var_t = var * (1 + (-lr * wd)); m_t = m_out / (b1_t - 1); then
    # var_t + lr * m_t / denom. Note (b1_t - 1) < 0, so the trailing "+" is the
    # subtraction of lr * m_hat / denom. Re-associating this (e.g. to
    # var * (1 - lr*wd) - lr * m_out / (1 - b1_t) / denom) is algebraically
    # identical but shifts FP32 rounding by ~1e-6 relative, so it is avoided.
    var_t = var_f * (1.0 + (-lr_f * wd_f))
    m_t = m_out / (b1p_out - 1.0)
    var_out = var_t + lr_f * m_t / denom
    return var_out, m_out, v_out


def apply_adam_w_golden(
    var,
    m,
    v,
    beta1_power,
    beta2_power,
    lr,
    weight_decay,
    beta1,
    beta2,
    epsilon,
    grad,
    max_grad_norm=None,
    amsgrad: bool = False,
    maximize: bool = False,
    **kwargs,
):
    """Kernel / GEIR golden (numpy carrier in, numpy carrier out).

    Parameter names and order follow @apply_adam_w_def.cpp inputs, then the
    attributes. Returns [var, m, v] — three tensors, matching the op def and the
    st CSV output_inplace_indexes="(0, 1, 2)".
    """
    import numpy as np

    outs = _benchmark_apply_adam_w(
        var,
        m,
        v,
        beta1_power,
        beta2_power,
        lr,
        weight_decay,
        beta1,
        beta2,
        epsilon,
        grad,
        max_grad_norm,
        amsgrad,
        maximize,
    )
    return [
        _torch_to_np(res, np.asarray(src).dtype) for res, src in zip(outs, (var, m, v))
    ]


class _ApplyAdamWTorchCompose:
    """torch third-party provider (spec-mode class form).

    Runs on the remote XPU endpoint, binding by parameter name against the
    operator's own input/attribute names. The GPU leg stays on its device — the
    benchmark keeps torch tensors where they are, so nothing is detoured through
    CPU or NumPy — and the operator under test is never called.
    """

    def __call__(
        self,
        var,
        m,
        v,
        beta1_power,
        beta2_power,
        lr,
        weight_decay,
        beta1,
        beta2,
        epsilon,
        grad,
        max_grad_norm=None,
        amsgrad: bool = False,
        maximize: bool = False,
        **kwargs,
    ):
        outs = _benchmark_apply_adam_w(
            var,
            m,
            v,
            beta1_power,
            beta2_power,
            lr,
            weight_decay,
            beta1,
            beta2,
            epsilon,
            grad,
            max_grad_norm,
            amsgrad,
            maximize,
        )
        srcs = [_as_torch(x) for x in (var, m, v)]
        return [res.to(src.dtype) for res, src in zip(outs, srcs)]


class ApplyAdamWKernelSpec:
    """Kernel / GEIR spec registered by CSV ``op_name`` (numpy carrier)."""

    golden = staticmethod(apply_adam_w_golden)
    third_party = {"torch": _ApplyAdamWTorchCompose}
    tolerance = _TOLERANCE


class ApplyAdamWAclnnSpec:
    """ACLNN spec registered by CSV ``api_name`` "aclnnApplyAdamW".

    Parameter names follow aclnnApplyAdamWGetWorkspaceSize exactly: varRef /
    mRef / vRef are the in-place state triple, ``eps`` (not ``epsilon``) is the
    aclnn name, and ``maxGradNormOptional`` is the optional amsgrad state.
    Returns the same three updated states in op-def order.
    """

    def golden(
        varRef,
        mRef,
        vRef,
        beta1Power,
        beta2Power,
        lr,
        weightDecay,
        beta1,
        beta2,
        eps,
        grad,
        maxGradNormOptional=None,
        amsgrad: bool = False,
        maximize: bool = False,
        **kwargs,
    ):
        outs = _benchmark_apply_adam_w(
            varRef,
            mRef,
            vRef,
            beta1Power,
            beta2Power,
            lr,
            weightDecay,
            beta1,
            beta2,
            eps,
            grad,
            maxGradNormOptional,
            amsgrad,
            maximize,
        )
        srcs = [_as_torch(x) for x in (varRef, mRef, vRef)]
        return [res.to(src.dtype) for res, src in zip(outs, srcs)]

    third_party = {"torch": _ApplyAdamWTorchCompose}
    tolerance = _TOLERANCE


class ApplyAdamWTorchE2ESpec:
    """Torch E2E spec registered by CSV ``api_name`` "torch_npu.npu_apply_adam_w".

    Bound to the real torch_npu schema (read back from torch_npu 2.7.1.post6)::

        npu_apply_adam_w(Scalar beta1_power, Scalar beta2_power, Scalar lr,
                         Scalar weight_decay, Scalar beta1, Scalar beta2,
                         Scalar epsilon, Tensor grad, Tensor? max_grad_norm,
                         bool? amsgrad, bool? maximize) -> (Tensor, Tensor, Tensor)

    var / m / v are not positional inputs of this schema: the in-place state
    triple is supplied through the ``out`` list of the ``.out`` overload, which
    is why ``out`` carries var/m/v here. The three returned tensors are the
    updated var / m / v — all three in-place states participate in comparison,
    not just the main weight.
    """

    def golden(
        beta1_power,
        beta2_power,
        lr,
        weight_decay,
        beta1,
        beta2,
        epsilon,
        grad,
        max_grad_norm=None,
        amsgrad: bool = False,
        maximize: bool = False,
        out=None,
        **kwargs,
    ):
        if out is None or len(out) < 3:
            raise ValueError(
                "npu_apply_adam_w golden needs out=(var, m, v): the schema "
                "passes the in-place state triple through the out list"
            )
        var, m, v = out[0], out[1], out[2]
        outs = _benchmark_apply_adam_w(
            var,
            m,
            v,
            beta1_power,
            beta2_power,
            lr,
            weight_decay,
            beta1,
            beta2,
            epsilon,
            grad,
            max_grad_norm,
            amsgrad,
            maximize,
        )
        srcs = [_as_torch(x) for x in (var, m, v)]
        return [res.to(src.dtype) for res, src in zip(outs, srcs)]

    third_party = {"torch": _ApplyAdamWTorchCompose}
    tolerance = _TOLERANCE


# 通路交付情况
# 已注册: kernel + GEIR(复用 kernel spec) + aclnn + e2e(torch_npu 前端)。
# aclnn: aclnnApplyAdamW 为正式接口 —— ABI 实测 nm -D libopapi.so 命中
#   aclnnApplyAdamWGetWorkspaceSize, 且本算子目录下有手写
#   op_api/aclnn_apply_adam_w.{cpp,h} 与 docs/aclnnApplyAdamW.md。参数名按头文件
#   口径(eps / maxGradNormOptional), 未与 D / V2 协议互换。
# e2e: torch_npu.npu_apply_adam_w 实测存在于 torch_npu 2.7.1.post6。目标命中与原位
#   更新需在装有 NPU 的 torch E2E 用例上验证; 本轮未新增 E2E CSV, 故"实际 NPU 分发
#   命中"记为未验证 —— 不等于不支持, 也不等于已通过。
# TensorFlow: 不注册 —— stock TF 无 ApplyAdamW raw op(TF 侧只有 Keras 层面的 AdamW
#   优化器, 不是单算子), 拼接体相对 torch 组合没有精度增量, 故三方腿只用 torch。
# GPU 三方实跑: 当前环境 ttk remote 未配置 endpoint, third_party 已声明但三方比对
#   结果记为未验证。
