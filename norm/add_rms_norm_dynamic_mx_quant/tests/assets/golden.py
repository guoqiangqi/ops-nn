#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""Golden for add_rms_norm_dynamic_mx_quant (arch35).

Reuses the proven MX quantization golden (_mx_quantize) from dynamic_mx_quant.

Computation:
  x = x1 + x2                      (fp32; if x3 present: x = (x3 + x1) + x2)
  rstd = rsqrt(mean(x^2, -1) + eps)
  normed = x * rstd * gamma        (fp32; + beta if beta present)
  y, mxscale = MxQuant(normed)     (reuse _mx_quantize)

Output order (matches op def): y, x, mxscale, rstd.
When output_rstd is False, rstd is returned as None (TTK skips None outputs).
"""

import importlib.util
import os

import numpy as np
import torch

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

# Version lock: the monkey-patch below replaces _mx_calculate_share_exp on the
# upstream dynamic_mx_quant golden module. If upstream renames or removes it,
# the assignment would silently succeed (just adds a new attr) while _mx_quantize
# keeps calling the old implementation — producing wrong goldens with no error.
# This assert makes such drift fail loudly instead of silently.
_expected_upstream_symbols = (
    "_mx_quantize",
    "_mx_calculate_share_exp",
    "DATA_TYPE_INT_TO_STR",
)
for _sym in _expected_upstream_symbols:
    assert hasattr(_dynamic_mx_quant_golden, _sym), (
        f"Upstream dynamic_mx_quant golden no longer exports '{_sym}'. "
        f"The monkey-patch below is stale and must be updated. "
        f"Check quant/dynamic_mx_quant/tests/assets/golden.py for API changes."
    )

_EMAX_MAP = {
    "float8_e4m3fn": 8,
    "float8_e5m2": 15,
    "float4_e2m1": 2,
    "float4_e1m2": 0,
}


def _mx_calculate_share_exp_ocp(fp_array, scale_axis, mx_ele_dtype):
    emax = _EMAX_MAP[mx_ele_dtype]
    arr = np.abs(fp_array)

    if fp_array.dtype.name == "float16":
        fp16_bits = arr.view(np.uint16)
        fp16_exp = (fp16_bits >> 10) & 0x1F
        fp16_man = fp16_bits & 0x3FF
        is_inf_nan = fp16_exp == 0x1F
        is_zero = (fp16_exp == 0) & (fp16_man == 0)
        bf16_exp = fp16_exp.astype(np.int32) + 112
        bf16_exp[is_inf_nan] = 255
        bf16_exp[is_zero] = 0
    elif fp_array.dtype.name == "bfloat16":
        bf16_bits = arr.view(np.uint16)
        bf16_exp = ((bf16_bits >> 7) & 0xFF).astype(np.int32)
        is_inf_nan = bf16_exp == 255
        is_zero = (bf16_exp == 0) & ((bf16_bits & 0x7F) == 0)
        bf16_exp[is_inf_nan] = 255
        bf16_exp[is_zero] = 0
    else:
        fp32_bits = arr.view(np.uint32)
        bf16_exp = ((fp32_bits >> 23) & 0xFF).astype(np.int32)
        is_inf_nan = bf16_exp == 255
        is_zero = (bf16_exp == 0) & ((fp32_bits & 0x7FFFFF) == 0)
        bf16_exp[is_inf_nan] = 255
        bf16_exp[is_zero] = 0

    max_exp_np = np.max(bf16_exp, axis=scale_axis, keepdims=True).astype(np.float32)
    share_exp = max_exp_np - float(127 + emax)
    share_exp[max_exp_np == 0] = -float("inf")
    share_exp[max_exp_np == 255] = float("NaN")
    return share_exp


_dynamic_mx_quant_golden._mx_calculate_share_exp = _mx_calculate_share_exp_ocp

__golden__ = {
    "kernel": {"add_rms_norm_dynamic_mx_quant": "add_rms_norm_dynamic_mx_quant_golden"},
    "aclnn": {
        "aclnnAddRmsNormDynamicMxQuant": "aclnn_add_rms_norm_dynamic_mx_quant_golden",
        "aclnnAddRmsNormDynamicMxQuantV2": "aclnn_add_rms_norm_dynamic_mx_quant_golden",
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
    x3=None,
    epsilon=1e-6,
    scale_alg=0,
    round_mode="rint",
    dst_type=40,
    output_rstd=False,
    **kwargs,
):
    """Golden for add_rms_norm_dynamic_mx_quant.

    Args follow the op def order: inputs (x1, x2, gamma, beta, x3) then attrs
    (epsilon, scale_alg, round_mode, dst_type, output_rstd).
    All input tensors are numpy.ndarray; optional inputs beta/x3 are None when
    absent.  **kwargs carries TTK context (dtypes/shapes/formats, soc version,
    testcase_name, ...).

    Returns:
        (y, x, mxscale, rstd) matching the op def output order.  rstd is None
        when output_rstd is False (TTK skips None outputs).
    """
    in_dtype = x1.dtype

    x1_f = _to_fp32(x1)
    x2_f = _to_fp32(x2)
    gamma_f = _to_fp32(gamma)

    if x3 is not None:
        x = (_to_fp32(x3) + x1_f) + x2_f
    else:
        x = x1_f + x2_f

    # x_out is cast to input dtype (fp16/bf16) — this is the truncation point.
    # The kernel writes x_out to GM in Phase 1 and re-reads it in Phase 2 (SPLIT_R).
    # Both FULL_LOAD and SPLIT_R cast x to in_dtype for x_out output.
    x_out = x.astype(in_dtype)

    # Variance is computed from fp32 x (Phase 1 uses fp32 x² accumulation).
    var = np.mean(x * x, axis=-1, keepdims=True)
    rstd = 1.0 / np.sqrt(var + float(epsilon))

    # FULL_LOAD (numCol < 16384): kernel keeps fp32 x in UB, normed = fp32 x * rstd * gamma
    # SPLIT_R (numCol >= 16384): kernel re-reads fp16 x_out from GM, normed = fp16_x_out * rstd * gamma
    # Threshold 16384 = DOUBLE_BUFFER(2) * vecLengthFP32(64)² * NUM_TWO(2).
    # At numCol=16384, UB cannot fit DOUBLE_BUFFER of x1/x2/x3 + gamma + outputs → falls back to SPLIT_R.
    FULL_LOAD_R_MAX = 16384
    if x1.shape[-1] >= FULL_LOAD_R_MAX:
        x_for_normed = x_out.astype(np.float32)
    else:
        x_for_normed = x
    normed = x_for_normed * rstd * gamma_f
    if beta is not None:
        normed = normed + _to_fp32(beta)

    normed_cast = normed.astype(in_dtype)
    normed_f = _to_fp32(normed_cast)

    dst_type_str = DATA_TYPE_INT_TO_STR[dst_type]
    scale_array, ele_array = _mx_quantize(
        normed_f,
        mx_ele_dtype=dst_type_str,
        axis=-1,
        block_size=32,
        round_mode=round_mode,
        scale_alg=scale_alg,
    )

    rstd_out = rstd.astype(np.float32) if output_rstd else None

    return ele_array, x_out, scale_array, rstd_out


def aclnn_add_rms_norm_dynamic_mx_quant_golden(*args, **kwargs):
    """ACLNN golden wrapper.

    TTK aclnn mode passes tensors and scalars positionally via build_args,
    matching the aclnnGetWorkspaceSize signature (output tensors skipped).

    V1 (aclnnAddRmsNormDynamicMxQuant) param order:
      x1, x2, gamma, beta, epsilon, scaleAlg, roundMode, dstType, outputRstd
    V2 (aclnnAddRmsNormDynamicMxQuantV2) param order:
      x1, x2, gamma, beta, x3, epsilon, scaleAlg, roundMode, dstType, outputRstd

    V1 has 4 tensors + 5 scalars = 9 positional args (no x3).
    V2 has 5 tensors + 5 scalars = 10 positional args (with x3, which may be None).
    Distinguish by arg count: len(args) >= 10 means V2 (x3 slot always present,
    even when x3 is None).  The old check `hasattr(args[4], "shape")` broke when
    V2 was called with x3=None — args[4] was None (no .shape), so the golden
    misdetected V2 as V1 and read epsilon from the wrong position.
    """

    def _to_np(t):
        if t is None:
            return None
        if hasattr(t, "detach"):
            t = t.detach().cpu()
        if hasattr(t, "numpy"):
            try:
                return t.numpy()
            except (TypeError, RuntimeError):
                if t.element_size() == 1:
                    return t.view(torch.uint8).numpy()
                return t.float().numpy()
        return np.asarray(t)

    testcase_name = kwargs.get("testcase_name", "")
    has_x3_in_name = "x31" in testcase_name

    # When called from TTK ACLNN, output tensors (y, x, mxscale, rstd) are appended
    # positionally. When called directly (self-test), no output tensors are present.
    # V1 direct: 9 args (4 input + 5 scalar)
    # V1 TTK: 13 args (4 input + 5 scalar + 4 output)
    # V2-x3 direct: 10 args (5 input + 5 scalar)
    # V2-x3 TTK: 14 args (5 input + 5 scalar + 4 output)
    num_output_tensors = 4 if len(args) > 10 else 0
    input_and_scalar_args = (
        args[: len(args) - num_output_tensors] if num_output_tensors else args
    )
    is_v2 = has_x3_in_name or len(input_and_scalar_args) >= 10

    x1 = _to_np(input_and_scalar_args[0]) if len(input_and_scalar_args) > 0 else None
    x2 = _to_np(input_and_scalar_args[1]) if len(input_and_scalar_args) > 1 else None
    gamma = _to_np(input_and_scalar_args[2]) if len(input_and_scalar_args) > 2 else None
    beta = _to_np(input_and_scalar_args[3]) if len(input_and_scalar_args) > 3 else None

    if is_v2:
        if len(input_and_scalar_args) > 4:
            x3 = _to_np(input_and_scalar_args[4])
        else:
            x3 = None
        offset = 5
    else:
        x3 = None
        offset = 4

    epsilon = (
        input_and_scalar_args[offset]
        if len(input_and_scalar_args) > offset
        else kwargs.get("epsilon", 1e-6)
    )
    scale_alg = (
        input_and_scalar_args[offset + 1]
        if len(input_and_scalar_args) > offset + 1
        else kwargs.get("scaleAlg", kwargs.get("scale_alg", 0))
    )
    round_mode = (
        input_and_scalar_args[offset + 2]
        if len(input_and_scalar_args) > offset + 2
        else kwargs.get("roundMode", kwargs.get("round_mode", "rint"))
    )
    dst_type = (
        input_and_scalar_args[offset + 3]
        if len(input_and_scalar_args) > offset + 3
        else kwargs.get("dstType", kwargs.get("dst_type", 40))
    )
    output_rstd = (
        input_and_scalar_args[offset + 4]
        if len(input_and_scalar_args) > offset + 4
        else kwargs.get("outputRstd", kwargs.get("output_rstd", False))
    )

    return add_rms_norm_dynamic_mx_quant_golden(
        x1, x2, gamma, beta, x3, epsilon, scale_alg, round_mode, dst_type, output_rstd
    )


# === E2E spec for torch_extension (cann_ops_nn_custom) ====================
# TTK e2e mode loads this via __spec__; the Spec class delegates to the
# golden function above.  Param-plan registration is needed because
# torch_extension OpOverloadPacket can't be parsed by inspect.signature.


__spec__ = {
    "cann_ops_nn_custom.add_rms_norm_dynamic_mx_quant": "AddRmsNormDynamicMxQuantE2ESpec",
    "aclnnAddRmsNormDynamicMxQuant": "AddRmsNormDynamicMxQuantAclnnSpec",
    "aclnnAddRmsNormDynamicMxQuantV2": "AddRmsNormDynamicMxQuantAclnnSpec",
}


class AddRmsNormDynamicMxQuantAclnnSpec:
    golden = aclnn_add_rms_norm_dynamic_mx_quant_golden


try:
    from ttk.utilities.simple_param_extractor import (
        APIParamInfo,
        ParamInfo,
        OverloadInfo,
    )
    from ttk.core_modules.framework_api.framework_api_info_keeper import (
        FrameworkApiInfoKeeper,
    )

    _E2E_API_NAME = "cann_ops_nn_custom.add_rms_norm_dynamic_mx_quant"
    _E2E_PARAMS = [
        ParamInfo(
            name="x1",
            type="Tensor",
            default=None,
            is_optional=False,
            is_keyword_only=False,
            is_var_positional=False,
        ),
        ParamInfo(
            name="x2",
            type="Tensor",
            default=None,
            is_optional=False,
            is_keyword_only=False,
            is_var_positional=False,
        ),
        ParamInfo(
            name="gamma",
            type="Tensor",
            default=None,
            is_optional=False,
            is_keyword_only=False,
            is_var_positional=False,
        ),
        ParamInfo(
            name="beta",
            type="Tensor|None",
            default=None,
            is_optional=True,
            is_keyword_only=False,
            is_var_positional=False,
        ),
        ParamInfo(
            name="x3",
            type="Tensor|None",
            default=None,
            is_optional=True,
            is_keyword_only=False,
            is_var_positional=False,
        ),
        ParamInfo(
            name="epsilon",
            type="float",
            default=1e-06,
            is_optional=True,
            is_keyword_only=False,
            is_var_positional=False,
        ),
        ParamInfo(
            name="scale_alg",
            type="int",
            default=0,
            is_optional=True,
            is_keyword_only=False,
            is_var_positional=False,
        ),
        ParamInfo(
            name="round_mode",
            type="str",
            default="rint",
            is_optional=True,
            is_keyword_only=False,
            is_var_positional=False,
        ),
        ParamInfo(
            name="dst_type",
            type="int",
            default=40,
            is_optional=True,
            is_keyword_only=False,
            is_var_positional=False,
        ),
        ParamInfo(
            name="output_rstd",
            type="bool",
            default=False,
            is_optional=True,
            is_keyword_only=False,
            is_var_positional=False,
        ),
    ]
    FrameworkApiInfoKeeper().register(
        _E2E_API_NAME,
        APIParamInfo(
            api_name=_E2E_API_NAME,
            params=_E2E_PARAMS,
            source="manual_e2e_spec",
            overloads=[OverloadInfo(params=_E2E_PARAMS, return_count=4)],
            is_tensor_method=False,
            is_inplace=False,
            inplace_param_indexes=[],
        ),
        source="manual_e2e_spec",
    )
except ImportError:
    pass


def _np_to_torch(arr):
    """numpy array -> torch tensor (handles fp8/fp4/e8m0/bfloat16 view types)."""
    if arr is None:
        return None
    dt = str(arr.dtype)
    if "float8_e4m3fn" in dt:
        raw = np.ascontiguousarray(arr).view(np.uint8)
        return torch.from_numpy(raw.copy()).view(torch.float8_e4m3fn)
    if "float8_e5m2" in dt:
        raw = np.ascontiguousarray(arr).view(np.uint8)
        return torch.from_numpy(raw.copy()).view(torch.float8_e5m2)
    if "float8_e8m0" in dt:
        raw = np.ascontiguousarray(arr).view(np.uint8)
        return torch.from_numpy(raw.copy())
    if "float4" in dt:
        raw = np.ascontiguousarray(arr).view(np.uint8)
        packed = raw[..., ::2] | (raw[..., 1::2] << np.uint8(4))
        return torch.from_numpy(np.ascontiguousarray(packed).copy())
    if "bfloat16" in dt:
        raw = np.ascontiguousarray(arr).view(np.int16)
        return torch.from_numpy(raw.copy()).view(torch.bfloat16)
    return torch.from_numpy(np.ascontiguousarray(arr).copy())


class AddRmsNormDynamicMxQuantE2ESpec:
    """E2E spec: torch<->numpy adapter + delegates to golden function."""

    @staticmethod
    def golden(
        x1,
        x2,
        gamma,
        beta=None,
        x3=None,
        epsilon=1e-6,
        scale_alg=0,
        round_mode="rint",
        dst_type=40,
        output_rstd=False,
        **kwargs,
    ):
        def _to_np(t):
            if t is None:
                return None
            if hasattr(t, "detach"):
                t = t.detach().cpu()
            if hasattr(t, "numpy"):
                try:
                    return t.numpy()
                except (TypeError, RuntimeError):
                    if t.dtype == torch.bfloat16:
                        from ml_dtypes import bfloat16 as np_bf16

                        return (
                            t.contiguous()
                            .view(torch.int16)
                            .numpy()
                            .copy()
                            .view(np_bf16)
                        )
                    return (
                        t.view(torch.uint8).numpy()
                        if t.element_size() == 1
                        else t.float().numpy()
                    )
            return np.asarray(t)

        dtypes = kwargs.get("dtypes", ("float16",) * 5)
        shapes = kwargs.get("shapes", None)
        formats = kwargs.get("formats", ("ND",) * 5)
        testcase_name = kwargs.get("testcase_name", "e2e")

        y_np, x_np, mx_np, rstd_np = add_rms_norm_dynamic_mx_quant_golden(
            _to_np(x1),
            _to_np(x2),
            _to_np(gamma),
            beta=_to_np(beta),
            x3=_to_np(x3),
            epsilon=epsilon,
            scale_alg=scale_alg,
            round_mode=round_mode,
            dst_type=dst_type,
            output_rstd=output_rstd,
            dtypes=dtypes,
            shapes=shapes,
            formats=formats,
            soc_version="ascend950",
            testcase_name=testcase_name,
        )

        return [
            _np_to_torch(y_np),
            _np_to_torch(x_np),
            _np_to_torch(mx_np),
            _np_to_torch(rstd_np) if rstd_np is not None else None,
        ]

    tolerance = {
        "float16": {
            "standard": "stat_rel_err",
            "mere": 0.0,
            "mare": 0.0,
            "threshold": 0.001,
        },
        "bfloat16": {
            "standard": "stat_rel_err",
            "mere": 0.0,
            "mare": 0.0,
            "threshold": 0.001,
        },
        "float32": {
            "standard": "stat_rel_err",
            "mere": 0.0,
            "mare": 0.0,
            "threshold": 0.0001,
        },
    }


if __name__ == "__main__":
    # Self-test: small example, verify shapes/dtypes and x3 effect.
    np.random.seed(42)
    N, D = 4, 64
    x1 = np.random.uniform(-1, 1, (N, D)).astype(np.float16)
    x2 = np.random.uniform(-1, 1, (N, D)).astype(np.float16)
    x3 = np.random.uniform(-1, 1, (N, D)).astype(np.float16)
    gamma = np.random.uniform(-1, 1, (D,)).astype(np.float16)

    # Case 1: x3 absent, FP8 E4M3, OCP, output_rstd=True
    y1, x1_out, mx1, rstd1 = add_rms_norm_dynamic_mx_quant_golden(
        x1,
        x2,
        gamma,
        beta=None,
        x3=None,
        dst_type=36,
        scale_alg=0,
        round_mode="rint",
        output_rstd=True,
    )
    print(
        f"[x3_absent] y={y1.shape}/{y1.dtype}, x={x1_out.shape}/{x1_out.dtype}, "
        f"mxscale={mx1.shape}/{mx1.dtype}, rstd={rstd1.shape}/{rstd1.dtype}"
    )

    # Case 2: x3 present, FP8 E4M3, OCP, output_rstd=True
    y2, x2_out, mx2, rstd2 = add_rms_norm_dynamic_mx_quant_golden(
        x1,
        x2,
        gamma,
        beta=None,
        x3=x3,
        dst_type=36,
        scale_alg=0,
        round_mode="rint",
        output_rstd=True,
    )
    print(
        f"[x3_present] y={y2.shape}/{y2.dtype}, x={x2_out.shape}/{x2_out.dtype}, "
        f"mxscale={mx2.shape}/{mx2.dtype}, rstd={rstd2.shape}/{rstd2.dtype}"
    )

    # Verify x3 actually affects output (x_out must differ)
    assert not np.array_equal(x1_out, x2_out), "x3 did NOT affect x output!"
    # Verify x3_absent x_out == (x1+x2) cast to fp16
    expected_x_absent = (x1.astype(np.float32) + x2.astype(np.float32)).astype(
        np.float16
    )
    assert np.array_equal(x1_out, expected_x_absent), "x3_absent x mismatch"
    # Verify x3_present x_out == ((x3+x1)+x2) cast to fp16 (kernel addition order)
    expected_x_present = (
        (x3.astype(np.float32) + x1.astype(np.float32)) + x2.astype(np.float32)
    ).astype(np.float16)
    assert np.array_equal(x2_out, expected_x_present), "x3_present x mismatch"

    # Verify rstd differs (x3 changes variance)
    assert not np.allclose(rstd1, rstd2), "x3 did NOT affect rstd!"

    # Case 3: FP4 E2M1, output_rstd=False -> rstd should be None
    y3, x3_out, mx3, rstd3 = add_rms_norm_dynamic_mx_quant_golden(
        x1,
        x2,
        gamma,
        beta=None,
        x3=None,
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
        x3=x3,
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
        x3=None,
        dst_type=36,
        scale_alg=0,
        output_rstd=True,
    )
    print(f"[with beta] y={y5.shape}/{y5.dtype}")

    # Verify beta actually affects y (y must differ from no-beta case)
    assert not np.array_equal(y1, y5), "beta did NOT affect y output!"

    # Case 6: aclnn V1 (no x3) — 9 positional args
    y_v1 = aclnn_add_rms_norm_dynamic_mx_quant_golden(
        x1, x2, gamma, beta, 1e-6, 0, "rint", 36, True
    )
    assert np.array_equal(y_v1[0], y5), "aclnn V1 y mismatch with kernel golden"
    assert y_v1[3] is not None, "aclnn V1 rstd should not be None when outputRstd=True"
    print(f"[aclnn V1, 9 args] y={y_v1[0].shape}, rstd is not None: OK")

    # Case 7: aclnn V2 with x3 present — 10 positional args
    y_ref_v2 = add_rms_norm_dynamic_mx_quant_golden(
        x1, x2, gamma, beta, x3, 1e-6, 0, "rint", 36, True
    )
    y_v2 = aclnn_add_rms_norm_dynamic_mx_quant_golden(
        x1, x2, gamma, beta, x3, 1e-6, 0, "rint", 36, True
    )
    assert np.array_equal(y_v2[0], y_ref_v2[0]), "aclnn V2 (x3 present) y mismatch"
    assert np.array_equal(y_v2[1], y_ref_v2[1]), "aclnn V2 (x3 present) x mismatch"
    print(f"[aclnn V2, 10 args, x3 present] y={y_v2[0].shape}: OK")

    # Case 8: aclnn V2 with x3=None — 10 positional args (the bug case)
    y_ref_none = add_rms_norm_dynamic_mx_quant_golden(
        x1, x2, gamma, beta, None, 1e-6, 0, "rint", 36, True
    )
    y_v2_none = aclnn_add_rms_norm_dynamic_mx_quant_golden(
        x1, x2, gamma, beta, None, 1e-6, 0, "rint", 36, True
    )
    assert np.array_equal(y_v2_none[0], y_ref_none[0]), (
        "aclnn V2 (x3=None) y mismatch — route detection bug!"
    )
    assert np.array_equal(y_v2_none[1], y_ref_none[1]), "aclnn V2 (x3=None) x mismatch"
    print("[aclnn V2, 10 args, x3=None] matches kernel golden: OK")

    # Case 9: aclnn V1 with beta=None — 9 positional args
    y_v1_nb = aclnn_add_rms_norm_dynamic_mx_quant_golden(
        x1, x2, gamma, None, 1e-6, 0, "rint", 40, False
    )
    assert y_v1_nb[3] is None, "aclnn V1 rstd should be None when outputRstd=False"
    print("[aclnn V1, beta=None, output_rstd=False] rstd=None: OK")

    # Case 10: all 4 dst_types with both scale_algs
    for dt in [40, 41, 36, 35]:
        for sa in [0, 1] if dt in (35, 36) else [0]:
            y_t, _, _, rstd_t = add_rms_norm_dynamic_mx_quant_golden(
                x1,
                x2,
                gamma,
                beta=beta,
                x3=x3,
                dst_type=dt,
                scale_alg=sa,
                output_rstd=True,
            )
            assert y_t is not None, f"Failed for dst_type={dt} scale_alg={sa}"
    print("[all dst_type×scale_alg combos] OK")

    print("SELF-TEST OK")
