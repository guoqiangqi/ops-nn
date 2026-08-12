#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under
# the terms of CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in
# compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the
# License.
# ----------------------------------------------------------------------------

"""Golden for add_rms_norm_dynamic_mx_quant (arch35).

Reuses the proven MX quantization golden (_mx_quantize) from dynamic_mx_quant.

Computation:
  x = x1 + x2                      (fp32; if x0 present: x = x0 + x1 + x2)
  rstd = rsqrt(mean(x^2, -1) + eps)
  normed = x * rstd * gamma        (fp32; + beta if beta present)
  y, mxscale = MxQuant(normed)     (reuse _mx_quantize)

Output order (matches op def): y, x, mxscale, rstd.
When output_rstd is False, rstd is returned as None (TTK skips None outputs).
"""

import importlib.util
import os

import numpy as np

# Reuse the authoritative MX quant golden from dynamic_mx_quant.
# Load by file path to avoid a module-name collision (both files are golden.py).
_MX_QUANT_GOLDEN_PATH = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        "..",
        "..",
        "..",
        "..",
        "quant",
        "dynamic_mx_quant",
        "tests",
        "assets",
        "golden.py",
    )
)
_spec = importlib.util.spec_from_file_location(
    "_dynamic_mx_quant_golden", _MX_QUANT_GOLDEN_PATH
)
_dynamic_mx_quant_golden = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_dynamic_mx_quant_golden)
_mx_quantize = _dynamic_mx_quant_golden._mx_quantize
DATA_TYPE_INT_TO_STR = _dynamic_mx_quant_golden.DATA_TYPE_INT_TO_STR

__golden__ = {
    "kernel": {"add_rms_norm_dynamic_mx_quant": "add_rms_norm_dynamic_mx_quant_golden"},
    "aclnn": {
        "aclnnAddRmsNormDynamicMxQuant": "aclnn_add_rms_norm_dynamic_mx_quant_golden"
    },
}


def _to_fp32(arr):
    """numpy array (incl ml_dtypes.bfloat16) -> float32 numpy array."""
    return arr.astype(np.float32)


def add_rms_norm_dynamic_mx_quant_golden(
    x1,
    x2,
    gamma,
    beta=None,
    x0=None,
    epsilon=1e-6,
    scale_alg=0,
    round_mode="rint",
    dst_type=40,
    output_rstd=False,
    **kwargs,
):
    """Golden for add_rms_norm_dynamic_mx_quant.

    Args follow the op def order: inputs (x1, x2, gamma, beta, x0) then attrs
    (epsilon, scale_alg, round_mode, dst_type, output_rstd).
    All input tensors are numpy.ndarray; optional inputs beta/x0 are None when
    absent.  **kwargs carries TTK context (dtypes/shapes/formats, soc version,
    testcase_name, ...).

    Returns:
        (y, x, mxscale, rstd) matching the op def output order.  rstd is None
        when output_rstd is False (TTK skips None outputs).
    """
    in_dtype = x1.dtype  # np dtype: float16 or ml_dtypes.bfloat16

    x1_f = _to_fp32(x1)
    x2_f = _to_fp32(x2)
    gamma_f = _to_fp32(gamma)

    # x = x1 + x2  (or x = x0 + x1 + x2 when x0 present)
    if x0 is not None:
        x = _to_fp32(x0) + x1_f + x2_f
    else:
        x = x1_f + x2_f

    # rstd = rsqrt(mean(x^2, -1, keepdim) + eps)
    var = np.mean(x * x, axis=-1, keepdims=True)
    rstd = 1.0 / np.sqrt(var + float(epsilon))

    # normed = x * rstd * gamma  (+ beta if present)
    normed = x * rstd * gamma_f
    if beta is not None:
        normed = normed + _to_fp32(beta)

    # MX quantize: _mx_quantize returns (scale_array, ele_array)
    dst_type_str = DATA_TYPE_INT_TO_STR[dst_type]
    scale_array, ele_array = _mx_quantize(
        normed,
        mx_ele_dtype=dst_type_str,
        axis=-1,
        block_size=32,
        round_mode=round_mode,
        scale_alg=scale_alg,
    )

    # x output: cast fp32 add result back to input dtype
    x_out = x.astype(in_dtype)

    # rstd output: None when output_rstd is False (TTK skips None)
    rstd_out = rstd.astype(np.float32) if output_rstd else None

    # Output order: y, x, mxscale, rstd
    return ele_array, x_out, scale_array, rstd_out


def aclnn_add_rms_norm_dynamic_mx_quant_golden(*args, **kwargs):
    """ACLNN golden wrapper.

    TTK aclnn mode passes tensors and scalars positionally via build_args,
    matching the aclnnAddRmsNormDynamicMxQuantGetWorkspaceSize signature
    (output tensors are skipped). Scalar params may also arrive via kwargs
    (attributes). This wrapper normalizes both paths and delegates to the
    kernel golden which implements the actual computation.

    aclnn interface param order (outputs skipped by TTK):
      x1, x2, gamma, beta, x0, epsilon, scaleAlg, roundMode, dstType, outputRstd
    """
    x1 = args[0] if len(args) > 0 else kwargs.get("x1")
    x2 = args[1] if len(args) > 1 else kwargs.get("x2")
    gamma = args[2] if len(args) > 2 else kwargs.get("gamma")
    beta = args[3] if len(args) > 3 else kwargs.get("beta")
    x0 = args[4] if len(args) > 4 else kwargs.get("x0")
    epsilon = args[5] if len(args) > 5 else kwargs.get("epsilon", 1e-6)
    scale_alg = (
        args[6] if len(args) > 6 else kwargs.get("scaleAlg", kwargs.get("scale_alg", 0))
    )
    round_mode = (
        args[7]
        if len(args) > 7
        else kwargs.get("roundMode", kwargs.get("round_mode", "rint"))
    )
    dst_type = (
        args[8] if len(args) > 8 else kwargs.get("dstType", kwargs.get("dst_type", 40))
    )
    output_rstd = (
        args[9]
        if len(args) > 9
        else kwargs.get("outputRstd", kwargs.get("output_rstd", False))
    )

    return add_rms_norm_dynamic_mx_quant_golden(
        x1, x2, gamma, beta, x0, epsilon, scale_alg, round_mode, dst_type, output_rstd
    )


if __name__ == "__main__":
    # Self-test: small example, verify shapes/dtypes and x0 effect.
    np.random.seed(42)
    N, D = 4, 64
    x1 = np.random.uniform(-1, 1, (N, D)).astype(np.float16)
    x2 = np.random.uniform(-1, 1, (N, D)).astype(np.float16)
    x0 = np.random.uniform(-1, 1, (N, D)).astype(np.float16)
    gamma = np.random.uniform(-1, 1, (D,)).astype(np.float16)

    # Case 1: x0 absent, FP8 E4M3, OCP, output_rstd=True
    y1, x1_out, mx1, rstd1 = add_rms_norm_dynamic_mx_quant_golden(
        x1,
        x2,
        gamma,
        beta=None,
        x0=None,
        dst_type=36,
        scale_alg=0,
        round_mode="rint",
        output_rstd=True,
    )
    print(
        f"[x0_absent] y={y1.shape}/{y1.dtype}, x={x1_out.shape}/{x1_out.dtype}, "
        f"mxscale={mx1.shape}/{mx1.dtype}, rstd={rstd1.shape}/{rstd1.dtype}"
    )

    # Case 2: x0 present, FP8 E4M3, OCP, output_rstd=True
    y2, x2_out, mx2, rstd2 = add_rms_norm_dynamic_mx_quant_golden(
        x1,
        x2,
        gamma,
        beta=None,
        x0=x0,
        dst_type=36,
        scale_alg=0,
        round_mode="rint",
        output_rstd=True,
    )
    print(
        f"[x0_present] y={y2.shape}/{y2.dtype}, x={x2_out.shape}/{x2_out.dtype}, "
        f"mxscale={mx2.shape}/{mx2.dtype}, rstd={rstd2.shape}/{rstd2.dtype}"
    )

    # Verify x0 actually affects output (x_out must differ)
    assert not np.array_equal(x1_out, x2_out), "x0 did NOT affect x output!"
    # Verify x0_absent x_out == (x1+x2) cast to fp16
    expected_x_absent = (x1.astype(np.float32) + x2.astype(np.float32)).astype(
        np.float16
    )
    assert np.array_equal(x1_out, expected_x_absent), "x0_absent x mismatch"
    # Verify x0_present x_out == (x0+x1+x2) cast to fp16
    expected_x_present = (
        x0.astype(np.float32) + x1.astype(np.float32) + x2.astype(np.float32)
    ).astype(np.float16)
    assert np.array_equal(x2_out, expected_x_present), "x0_present x mismatch"

    # Verify rstd differs (x0 changes variance)
    assert not np.allclose(rstd1, rstd2), "x0 did NOT affect rstd!"

    # Case 3: FP4 E2M1, output_rstd=False -> rstd should be None
    y3, x3, mx3, rstd3 = add_rms_norm_dynamic_mx_quant_golden(
        x1,
        x2,
        gamma,
        beta=None,
        x0=None,
        dst_type=40,
        scale_alg=0,
        output_rstd=False,
    )
    assert rstd3 is None, "rstd should be None when output_rstd=False"
    print(f"[FP4 E2M1, no rstd] y={y3.shape}/{y3.dtype}, rstd={rstd3}")

    # Case 4: FP8 E5M2, cuBLAS scale_alg
    y4, x4, mx4, rstd4 = add_rms_norm_dynamic_mx_quant_golden(
        x1,
        x2,
        gamma,
        beta=None,
        x0=x0,
        dst_type=35,
        scale_alg=1,
        output_rstd=True,
    )
    print(
        f"[FP8 E5M2, cuBLAS] y={y4.shape}/{y4.dtype}, mxscale={mx4.shape}/{mx4.dtype}"
    )

    # Case 5: with beta
    beta = np.random.uniform(-1, 1, (D,)).astype(np.float16)
    y5, x5, mx5, rstd5 = add_rms_norm_dynamic_mx_quant_golden(
        x1,
        x2,
        gamma,
        beta=beta,
        x0=None,
        dst_type=36,
        scale_alg=0,
        output_rstd=True,
    )
    print(f"[with beta] y={y5.shape}/{y5.dtype}")

    print("SELF-TEST OK")
