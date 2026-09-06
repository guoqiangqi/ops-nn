#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""TTK TestSpec for INTrainingUpdateGradGammaBeta kernel and GEIR paths."""

import numpy as np
import torch


__spec__ = {
    "in_training_update_grad_gamma_beta": "INTrainingUpdateGradGammaBetaSpec",
}

CONTRACT_RTOL = 2**-10
CONTRACT_ATOL = 2**-16
CONTRACT_MIN_MATCHED_RATIO = 0.99
CONTRACT_MAX_ABS_ERROR = 1e-2


def _as_tensor(value):
    if isinstance(value, torch.Tensor):
        return value
    return torch.from_numpy(np.ascontiguousarray(value))


def _true_value_sum(value):
    """Compute the mathematical axis-zero sum with an FP64 CPU accumulator."""
    tensor = _as_tensor(value).detach().cpu()
    if tensor.dtype != torch.float64:
        tensor = tensor.to(torch.float64)
    return torch.sum(tensor, dim=0, keepdim=True)


def _contract_metrics(actual, expected):
    """Return the approved mixed-tolerance and special-value metrics."""
    actual_array = np.asarray(actual)
    expected_array = np.asarray(expected)
    if actual_array.shape != expected_array.shape:
        return {"passed": False, "matched_ratio": 0.0, "max_abs_error": np.inf}

    category_match = (
        (np.isnan(actual_array) == np.isnan(expected_array))
        & (np.isposinf(actual_array) == np.isposinf(expected_array))
        & (np.isneginf(actual_array) == np.isneginf(expected_array))
    )
    finite_pair = np.isfinite(actual_array) & np.isfinite(expected_array)
    matched = category_match.copy()
    if np.any(finite_pair):
        difference = np.abs(actual_array[finite_pair] - expected_array[finite_pair])
        limit = CONTRACT_ATOL + CONTRACT_RTOL * np.abs(expected_array[finite_pair])
        matched[finite_pair] = difference <= limit
        max_abs_error = float(np.max(difference))
    else:
        max_abs_error = 0.0
    if not np.all(category_match):
        max_abs_error = np.inf
    matched_ratio = float(np.count_nonzero(matched)) / float(matched.size)
    return {
        "passed": matched_ratio >= CONTRACT_MIN_MATCHED_RATIO
        and max_abs_error <= CONTRACT_MAX_ABS_ERROR,
        "matched_ratio": matched_ratio,
        "max_abs_error": max_abs_error,
    }


def validate_contract(actual_outputs, expected_outputs):
    """Validate both outputs independently; used by post-TTK precision evidence."""
    if len(actual_outputs) != 2 or len(expected_outputs) != 2:
        return False, []
    reports = [
        _contract_metrics(actual, expected)
        for actual, expected in zip(actual_outputs, expected_outputs)
    ]
    return all(report["passed"] for report in reports), reports


def _compare_contract(*outputs):
    """Apply the approved mixed contract to both outputs independently.

    The separate ``golden_precision.py`` TestSpec deliberately keeps TTK's
    three-way cross-check comparator for independent competitor evidence.
    """
    if len(outputs) != 4:
        return {
            "pass": False,
            "precision": 0.0,
            "error_info": f"expected 2 NPU + 2 golden outputs, got {len(outputs)}",
        }

    actual_outputs = outputs[:2]
    expected_outputs = outputs[2:]
    passed, reports = validate_contract(actual_outputs, expected_outputs)
    results = []
    for report in reports:
        matched_percent = report["matched_ratio"] * 100.0
        results.append(
            {
                "pass": report["passed"],
                "precision": matched_percent,
                "error_info": (
                    f"matched_ratio={report['matched_ratio']:.8f}, "
                    f"max_abs_error={report['max_abs_error']:.8g}, "
                    f"overall_pass={passed}"
                ),
                "metrics": report,
            }
        )
    return results


def _kernel_golden(res_gamma, res_beta, **kwargs):
    del kwargs
    pd_gamma = _true_value_sum(res_gamma).to(torch.float32)
    pd_beta = _true_value_sum(res_beta).to(torch.float32)
    return [
        np.ascontiguousarray(pd_gamma.cpu().numpy()),
        np.ascontiguousarray(pd_beta.cpu().numpy()),
    ]


def _customize_inputs(res_gamma, res_beta, **kwargs):
    """Inject exact DFX patterns for named cases; leave generalization inputs unchanged."""
    testcase_name = kwargs.get("testcase_name", "")
    if "_dfx_" not in testcase_name:
        return (res_gamma, res_beta)

    gamma = np.zeros_like(res_gamma)
    beta = np.zeros_like(res_beta)
    if testcase_name.endswith("_dfx_nan"):
        gamma[0].reshape(-1)[0] = np.nan
        beta[-1].reshape(-1)[-1] = np.nan
    elif testcase_name.endswith("_dfx_single_inf"):
        gamma[0].reshape(-1)[0] = np.inf
        beta[0].reshape(-1)[1] = -np.inf
    elif testcase_name.endswith("_dfx_mixed_inf"):
        gamma[0].reshape(-1)[0] = np.inf
        gamma[1].reshape(-1)[0] = -np.inf
        beta[0].reshape(-1)[1] = np.inf
    elif testcase_name.endswith("_dfx_finite_pattern"):
        values = np.arange(gamma.size, dtype=np.float32).reshape(gamma.shape)
        gamma[...] = (values % 17.0 - 8.0) * 0.25
        beta[...] = ((values * 3.0) % 19.0 - 9.0) * 0.125
    elif testcase_name.endswith("_dfx_subnormal"):
        positive = np.nextafter(np.float32(0.0), np.float32(1.0))
        negative = np.nextafter(np.float32(0.0), np.float32(-1.0))
        gamma[...] = positive
        beta[...] = negative
    elif testcase_name.endswith("_dfx_cancellation"):
        gamma[0, ...] = np.float32(1.0e8)
        gamma[1, ...] = np.float32(1.0)
        gamma[2, ...] = np.float32(-1.0e8)
        beta[0, ...] = np.float32(-1.0e8)
        beta[1, ...] = np.float32(-1.0)
        beta[2, ...] = np.float32(1.0e8)
    elif testcase_name.endswith("_dfx_gamma_zero_beta_pattern"):
        values = np.arange(beta.size, dtype=np.float32).reshape(beta.shape)
        beta[...] = (values % 23.0 - 11.0) * 0.0625
    elif testcase_name.endswith("_dfx_finite_overflow"):
        max_finite = np.finfo(np.float32).max
        gamma[...] = max_finite
        beta[...] = -max_finite
    return (gamma, beta)


def _torch_competitor(res_gamma, res_beta):
    """Public Torch composition used by the GPU competitor."""
    return [
        torch.sum(res_gamma, dim=0, keepdim=True).to(torch.float32),
        torch.sum(res_beta, dim=0, keepdim=True).to(torch.float32),
    ]


_TORCH_COMPILED_COMPETITOR = None
_TORCH_COMPILE_UNAVAILABLE = False


class _TorchCompose:
    """GPU competitor using the public primitive in its compiled form when available."""

    def __init__(self, **kwargs):
        del kwargs

    def __call__(self, res_gamma, res_beta, **kwargs):
        global _TORCH_COMPILED_COMPETITOR, _TORCH_COMPILE_UNAVAILABLE
        del kwargs
        if _TORCH_COMPILED_COMPETITOR is None and not _TORCH_COMPILE_UNAVAILABLE:
            try:
                _TORCH_COMPILED_COMPETITOR = torch.compile(
                    _torch_competitor,
                    dynamic=True,
                    fullgraph=True,
                    mode="reduce-overhead",
                )
            except (AttributeError, RuntimeError):
                _TORCH_COMPILE_UNAVAILABLE = True
        if _TORCH_COMPILED_COMPETITOR is not None:
            try:
                return _TORCH_COMPILED_COMPETITOR(res_gamma, res_beta)
            except RuntimeError:
                _TORCH_COMPILE_UNAVAILABLE = True
                _TORCH_COMPILED_COMPETITOR = None
        return _torch_competitor(res_gamma, res_beta)


class INTrainingUpdateGradGammaBetaSpec:
    """Kernel/GEIR TestSpec; names follow the public REG_OP signature."""

    def golden(res_gamma, res_beta, **kwargs):
        return _kernel_golden(res_gamma, res_beta, **kwargs)

    customize_inputs = _customize_inputs
    compare = _compare_contract
    third_party = {"torch": _TorchCompose}
    tolerance = {
        "float32": {"standard": "stat_rel_err"},
    }


# 【不适用】ACLNN：CMakeLists.txt declares ACLNNTYPE aclnn_exclude and no op_api is provided.
# 【不适用】e2e：the operator is an internal GE graph node and has no torch_npu binding.
