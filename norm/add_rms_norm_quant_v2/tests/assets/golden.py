# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Ascend 950 AddRmsNormQuantV2 references, independent of the TTK package.

Kernel and GEIR use the native schema; ACLNN uses the public API schema.
The NumPy golden retains the FP32 residual sum until the final xOut cast.
The independent PyTorch reference computes normalization in FP64 on CPU.
"""

# TTK: use this file as --plugin for V2 Kernel/GEIR, ACLNN and shared E2E.
# Pass --pc=1; the E2E adapter covers V1 without beta and V2 with beta on 950.

import numpy as np
import torch
import ml_dtypes
from en_dtypes import hifloat8

__spec__ = {
    "add_rms_norm_quant_v2": "AddRmsNormQuantV2TestSpec",
    "aclnnAddRmsNormQuantV2": "AclnnAddRmsNormQuantV2TestSpec",
    "torch_npu.npu_add_rms_norm_quant": "TorchAddRmsNormQuantTestSpec",
    "torch.ops.npu.npu_add_rms_norm_quant": "TorchAddRmsNormQuantTestSpec",
}

_DST_TYPES = {2: "int8", 34: "hifloat8", 35: "float8_e5m2", 36: "float8_e4m3fn"}
_NUMPY_TYPES = {
    "int8": np.int8,
    "hifloat8": hifloat8,
    "float8_e5m2": ml_dtypes.float8_e5m2,
    "float8_e4m3fn": ml_dtypes.float8_e4m3fn,
}
_SATURATION = {
    "int8": (-128, 127),
    "hifloat8": (-32768, 32768),
    "float8_e5m2": (-57344, 57344),
    "float8_e4m3fn": (-448, 448),
}
# Mixed output dtypes require per-dtype tolerances. The FP8/HIFLOAT8
# code-distance rule (TTK 'requant' semantics) is provided by the TestSpec
# compare hook below; this map carries only the official standards that the
# hook does not take over (integer and float outputs of blocked-hook paths).
_TOLERANCE = {
    "int8": {"standard": "quant"},
    "float16": {"standard": "stat_rel_err"},
    "bfloat16": {"standard": "stat_rel_err"},
    "float32": {"standard": "stat_rel_err"},
}


def _numpy(value):
    if value is None or isinstance(value, np.ndarray):
        return value
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().contiguous()
        if value.dtype == torch.bfloat16:
            return value.view(torch.uint16).numpy().view(ml_dtypes.bfloat16)
        if value.dtype == torch.float8_e5m2:
            return value.view(torch.uint8).numpy().view(ml_dtypes.float8_e5m2)
        if value.dtype == torch.float8_e4m3fn:
            return value.view(torch.uint8).numpy().view(ml_dtypes.float8_e4m3fn)
        return value.numpy()
    return np.asarray(value)


def _torch(value):
    if value is None:
        return None
    value = np.ascontiguousarray(value)
    dtype = value.dtype.name
    if dtype == "bfloat16":
        return torch.from_numpy(value.view(np.uint16)).view(torch.bfloat16)
    if dtype in ("float8_e5m2", "float8_e4m3fn"):
        return torch.from_numpy(value.view(np.uint8)).view(getattr(torch, dtype))
    if dtype == "hifloat8":
        # PyTorch has no hifloat8 scalar type; TTK decodes these output bytes
        # using the dtype in the API/case metadata.
        return torch.from_numpy(value.view(np.int8))
    return torch.from_numpy(value)


def _quant_dtype(dst_type, output_dtypes=None, output=None):
    if output is not None:
        dtype = str(output.dtype).removeprefix("torch.")
    elif output_dtypes is not None:
        dtype = str(output_dtypes[0]).removeprefix("torch.")
    else:
        dtype = _DST_TYPES[dst_type]
    if dtype not in _NUMPY_TYPES:
        raise ValueError(f"Unsupported quantized output dtype: {dtype}")
    return dtype


def _quantize(value, scale, zero_point, div_mode, dtype):
    scale = np.asarray(scale, dtype=np.float32)
    value = value / scale if div_mode else value * scale
    if zero_point is not None:
        value = value + np.asarray(zero_point, dtype=np.float32)
    low, high = _SATURATION[dtype]
    value = np.nan_to_num(value, nan=0.0, neginf=low, posinf=high)
    if dtype == "int8":
        value = np.rint(value)
    return np.clip(value, low, high).astype(_NUMPY_TYPES[dtype])


def _reference(
    x1,
    x2,
    gamma,
    scales1,
    scales2,
    zero_points1,
    zero_points2,
    bias,
    epsilon,
    div_mode,
    dtype,
    output_res=False,
):
    x_sum = x1.astype(np.float32) + x2.astype(np.float32)
    if x_sum.size:
        # gamma describes the entire normalized suffix; axis is quantization's
        # axis and does not restrict RMS normalization to the final dimension.
        norm_rank = max(gamma.ndim, 1)
        axes = tuple(range(x_sum.ndim - norm_rank, x_sum.ndim))
        variance = np.mean(x_sum * x_sum, axis=axes, keepdims=True)
        normalized = x_sum / np.sqrt(variance + np.float32(epsilon))
        normalized = (normalized * gamma.astype(np.float32)).reshape(x1.shape)
    else:
        normalized = x_sum.copy()
    residual = normalized.astype(x1.dtype) if output_res else None
    value = normalized if bias is None else normalized + bias.astype(np.float32)
    y1 = _quantize(value, scales1, zero_points1, div_mode, dtype).reshape(x1.shape)
    y2 = None
    if scales2 is not None or zero_points2 is not None:
        y2 = _quantize(
            value, 1.0 if scales2 is None else scales2, zero_points2, div_mode, dtype
        ).reshape(x1.shape)
    return [y1, y2, x_sum.astype(x1.dtype), residual]


def _torch_reference(
    x1,
    x2,
    gamma,
    scales1,
    scales2,
    zero_points1,
    zero_points2,
    bias,
    epsilon,
    div_mode,
    dtype,
    output_res=False,
):
    # An independent mathematical reference: no NumPy normalization or golden
    # call. Only the final storage encoding is shared for hifloat8/FP8.
    arrays = [
        _numpy(v)
        for v in (x1, x2, gamma, scales1, scales2, zero_points1, zero_points2, bias)
    ]
    x1, x2, gamma, scales1, scales2, zero_points1, zero_points2, bias = arrays

    def to_double(a):
        return torch.from_numpy(a.astype(np.float64))

    x_sum = to_double(x1) + to_double(x2)
    axes = tuple(range(x_sum.ndim - max(gamma.ndim, 1), x_sum.ndim))
    if x_sum.numel():
        normalized = x_sum * torch.rsqrt(
            torch.mean(torch.square(x_sum), dim=axes, keepdim=True) + epsilon
        )
        normalized = (normalized * to_double(gamma)).reshape(x1.shape)
    else:
        normalized = x_sum.clone()
    residual = _torch(normalized.numpy().astype(x1.dtype)) if output_res else None
    value = normalized if bias is None else normalized + to_double(bias)

    def quant(scale, zero_point):
        scaled = value / to_double(scale) if div_mode else value * to_double(scale)
        if zero_point is not None:
            scaled = scaled + to_double(zero_point)
        low, high = _SATURATION[dtype]
        scaled = torch.nan_to_num(scaled, nan=0.0, neginf=low, posinf=high)
        if dtype == "int8":
            scaled = torch.round(scaled)
        encoded = scaled.clamp(low, high).numpy().astype(_NUMPY_TYPES[dtype])
        encoded = encoded.reshape(x1.shape)
        return encoded if dtype == "hifloat8" else _torch(encoded)

    y2 = None
    if scales2 is not None or zero_points2 is not None:
        y2 = quant(np.array(1.0) if scales2 is None else scales2, zero_points2)
    return [
        quant(scales1, zero_points1),
        y2,
        _torch(x_sum.numpy().astype(x1.dtype)),
        residual,
    ]


def add_rms_norm_quant_v2(
    x1,
    x2,
    gamma,
    scales1,
    scales2=None,
    zero_points1=None,
    zero_points2=None,
    bias=None,
    axis=-1,
    epsilon=1e-6,
    div_mode=True,
    dst_type=2,
    output_res=False,
    output_dtypes=None,
    **kwargs,
):
    return _reference(
        x1,
        x2,
        gamma,
        scales1,
        scales2,
        zero_points1,
        zero_points2,
        bias,
        epsilon,
        div_mode,
        _quant_dtype(dst_type, output_dtypes),
        output_res,
    )


def _aclnn_inputs(
    x1,
    x2,
    gamma,
    scales1,
    scales2_optional,
    zero_points1_optional,
    zero_points2_optional,
    beta_optional,
):
    values = [
        _numpy(v)
        for v in (
            x1,
            x2,
            gamma,
            scales1,
            scales2_optional,
            zero_points1_optional,
            zero_points2_optional,
            beta_optional,
        )
    ]
    # The public V2 API accepts a historical [1, N] alias for gamma/beta.
    for index in (2, 7):
        if (
            values[index] is not None
            and values[index].ndim == 2
            and values[index].shape[0] == 1
        ):
            values[index] = values[index].reshape(-1)
    return values


def aclnn_add_rms_norm_quant_v2(
    x1,
    x2,
    gamma,
    scales1,
    scales2_optional=None,
    zero_points1_optional=None,
    zero_points2_optional=None,
    beta_optional=None,
    axis=-1,
    epsilon=1e-6,
    div_mode=True,
    y1_out=None,
    y2_out=None,
    x_out=None,
    rms_norm_out=None,
    dst_type=2,
    **kwargs,
):
    values = _aclnn_inputs(
        x1,
        x2,
        gamma,
        scales1,
        scales2_optional,
        zero_points1_optional,
        zero_points2_optional,
        beta_optional,
    )
    result = _reference(
        *values,
        epsilon,
        div_mode,
        _quant_dtype(dst_type, output=y1_out),
        rms_norm_out is not None,
    )
    return [_torch(v) for v in result]


class TorchNativeReference:
    def __call__(
        self,
        x1,
        x2,
        gamma,
        scales1,
        scales2=None,
        zero_points1=None,
        zero_points2=None,
        bias=None,
        axis=-1,
        epsilon=1e-6,
        div_mode=True,
        dst_type=2,
        output_res=False,
        **kwargs,
    ):
        return _torch_reference(
            x1,
            x2,
            gamma,
            scales1,
            scales2,
            zero_points1,
            zero_points2,
            bias,
            epsilon,
            div_mode,
            _DST_TYPES[dst_type],
            output_res,
        )


# The third-party ACLNN route must forward output dtype and optional-output
# metadata when output tensors are omitted from the provider arguments.
class TorchAclnnReference:
    def __call__(
        self,
        x1,
        x2,
        gamma,
        scales1,
        scales2_optional=None,
        zero_points1_optional=None,
        zero_points2_optional=None,
        beta_optional=None,
        *,
        axis=-1,
        epsilon=1e-6,
        div_mode=True,
        y1_out=None,
        y2_out=None,
        x_out=None,
        rms_norm_out=None,
        dst_type=None,
        output_dtypes=None,
        output_shapes=None,
        **kwargs,
    ):
        if y1_out is None and dst_type is None and output_dtypes is None:
            raise ValueError(
                "ACLNN third_party requires output dtype metadata; "
                "this TTK XPU route must forward y1_out or dst_type"
            )
        values = _aclnn_inputs(
            x1,
            x2,
            gamma,
            scales1,
            scales2_optional,
            zero_points1_optional,
            zero_points2_optional,
            beta_optional,
        )
        output_res = rms_norm_out is not None or (
            output_shapes is not None
            and len(output_shapes) > 3
            and output_shapes[3] is not None
        )
        return _torch_reference(
            *values,
            epsilon,
            div_mode,
            _quant_dtype(dst_type, output_dtypes, y1_out),
            output_res,
        )


# ---------------------------------------------------------------------------
# Per-output comparison (TTK TestSpec.compare hook)
#
# 'requant' is a CLI-only comparison token in TTK: Spec.tolerance accepts
# only the official standards. The quantized FP8/HIFLOAT8 code-distance rule
# these cases need is therefore implemented here with the exact TTK
# re_quantize.py semantics: view the 1-byte codes as int8, require
# |code(out) - code(golden)| <= 1, exempt positions that are NaN on both
# sides, and allow at most 0.1% of the elements to exceed the distance.
# Integer outputs use the 1-LSB quant rule (|value diff| <= 1, no exempt
# ratio; int32 outputs carry packed int4 and are judged per nibble) and
# float outputs mirror the TTK stat_rel_err.py formula so the standard
# path and this hook agree for every legal dtype.
# ---------------------------------------------------------------------------

_FP8_DTYPES = ("float8_e5m2", "float8_e4m3fn", "hifloat8")
_LSB_INT_DTYPES = ("int8", "int4")
_PACKED_INT32_NIBBLES = 8
_FP8_EXEMPT_RATIO = 0.001
_MARE_RATIO = 10
_STAT_ERR_THRESHOLD = {
    "float16": 2.0**-10,
    "bfloat16": 2.0**-7,
    "float32": 2.0**-13,
}
_STAT_ERR_THRESHOLD_DEFAULT = 2.0**-13
_STAT_ERR_FLOOR = {
    "float16": 2.0**-11,
    "bfloat16": 2.0**-8,
    "float32": 2.0**-23,
}
_STAT_ERR_FLOOR_DEFAULT = 1e-7


def _pair_to_numpy(value):
    """Convert a compared value to numpy based on its own carrier dtype."""
    if value is None or isinstance(value, np.ndarray):
        return value
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().contiguous()
        if value.dtype == torch.bfloat16:
            return value.view(torch.uint16).numpy().view(ml_dtypes.bfloat16)
        if value.dtype == torch.float8_e5m2:
            return value.view(torch.uint8).numpy().view(ml_dtypes.float8_e5m2)
        if value.dtype == torch.float8_e4m3fn:
            return value.view(torch.uint8).numpy().view(ml_dtypes.float8_e4m3fn)
        return value.numpy()
    return np.asarray(value)


def _pair_dtype_name(value):
    if isinstance(value, torch.Tensor):
        return str(value.dtype).removeprefix("torch.")
    return np.dtype(value.dtype).name


def _pair_both_nan(actual, golden):
    with np.errstate(invalid="ignore"):
        try:
            return np.isnan(actual) & np.isnan(golden)
        except TypeError:
            return np.zeros(np.broadcast(actual, golden).shape, dtype=bool)


def _pair_bad_indices(bad, limit=20):
    return np.flatnonzero(bad)[:limit].tolist()


def _compare_fp8_codes(actual, golden, index):
    """TTK re_quantize rule: int8 code view, |diff| <= 1, both-NaN exempt, 0.1% ratio."""
    actual = np.ascontiguousarray(actual)
    golden = np.ascontiguousarray(golden)
    bad = (
        np.abs(
            actual.view(np.int8).astype(np.int16)
            - golden.view(np.int8).astype(np.int16)
        )
        > 1
    )
    bad &= ~_pair_both_nan(actual, golden)
    total = max(actual.size, 1)
    over = int(bad.sum())
    result = {"pass": over * 1000 <= total, "precision": 100.0 * (total - over) / total}
    if not result["pass"]:
        result["diff_indices"] = _pair_bad_indices(bad)
        result["error_info"] = (
            f"Output {index}: {over}/{total} codes exceed 1 ULP (limit 0.1%)"
        )
    return result


def _compare_int_lsb(actual, golden, index):
    """TTK quant rule: |value diff| <= 1 for every element (no exempt ratio)."""
    a = np.asarray(actual).astype(np.int64)
    g = np.asarray(golden).astype(np.int64)
    bad = np.abs(a - g) > 1
    total = max(a.size, 1)
    over = int(bad.sum())
    result = {"pass": over == 0, "precision": 100.0 * (total - over) / total}
    if not result["pass"]:
        result["diff_indices"] = _pair_bad_indices(bad)
        result["error_info"] = f"Output {index}: {over}/{total} elements exceed 1 LSB"
    return result


def _compare_packed_int4(actual, golden, index):
    """int32 outputs carry 8 packed int4 values; judge each nibble by the 1-LSB rule."""
    a = np.ascontiguousarray(actual).view(np.uint32).astype(np.uint64)
    g = np.ascontiguousarray(golden).view(np.uint32).astype(np.uint64)
    bad = np.zeros(a.shape, dtype=bool)
    for shift in range(0, 32, 4):
        na = ((a >> shift) & 0xF).astype(np.int64)
        ng = ((g >> shift) & 0xF).astype(np.int64)
        # Interpret each nibble as a signed int4 before differencing.
        bad |= np.abs((na ^ 8) - (ng ^ 8)) > 1
    total = max(a.size, 1) * _PACKED_INT32_NIBBLES
    over = int(bad.sum())
    result = {"pass": over == 0, "precision": 100.0 * (1 - over / total)}
    if not result["pass"]:
        result["diff_indices"] = _pair_bad_indices(bad)
        result["error_info"] = (
            f"Output {index}: {over}/{total} packed int4 values exceed 1 LSB"
        )
    return result


def _compare_stat_rel_err(actual, golden, index):
    """Mirror TTK stat_rel_err.py: mere < threshold and mare < 10 * threshold."""
    a = np.asarray(actual)
    g = np.asarray(golden)
    promote = np.promote_types(np.float32, np.promote_types(a.dtype, g.dtype))
    a = a.astype(promote, copy=False)
    g = g.astype(promote, copy=False)
    name = _pair_dtype_name(g)
    th = _STAT_ERR_THRESHOLD.get(name, _STAT_ERR_THRESHOLD_DEFAULT)
    floor = _STAT_ERR_FLOOR.get(name, _STAT_ERR_FLOOR_DEFAULT)
    with np.errstate(invalid="ignore", divide="ignore"):
        a_nan, g_nan = np.isnan(a), np.isnan(g)
        a_inf, g_inf = np.isinf(a), np.isinf(g)
        same_nan = a_nan & g_nan
        same_inf = a_inf & g_inf & (np.sign(a) == np.sign(g))
        mismatch = (a_nan | g_nan | a_inf | g_inf) & ~same_nan & ~same_inf
        if mismatch.any():
            return {
                "pass": False,
                "precision": 0.0,
                "diff_indices": _pair_bad_indices(mismatch),
                "error_info": f"Output {index}: {int(mismatch.sum())} NaN/Inf mismatch positions",
            }
        finite = np.isfinite(a) & np.isfinite(g)
        if not finite.any():
            return {"pass": True, "precision": 100.0}
        rel = np.abs(a - g) / (np.abs(g) + floor)
        rel = rel[finite]
        mere = float(rel.sum(dtype=np.float64) / rel.size)
        mare = float(rel.max())
    result = {
        "pass": mere < th and mare < _MARE_RATIO * th,
        "precision": 100.0 * (1.0 - mere),
    }
    if not result["pass"]:
        result["error_info"] = (
            f"Output {index}: mere({mere:.2e}) / mare({mare:.2e}) exceed "
            f"threshold({th:.2e}) x {_MARE_RATIO}"
        )
    return result


def _compare_pair(actual, golden, index):
    if golden is None:
        # Disabled or size-0 outputs keep whatever the operator produced.
        return {"pass": True, "precision": 100.0}
    if actual is None:
        return {
            "pass": False,
            "precision": 0.0,
            "error_info": f"Output {index}: missing runtime output",
        }
    golden = _pair_to_numpy(golden)
    actual = _pair_to_numpy(actual)
    golden_dtype = _pair_dtype_name(golden)
    if actual is None or actual.size != golden.size:
        return {
            "pass": False,
            "precision": 0.0,
            "error_info": f"Output {index}: size mismatch"
            f" {actual.size if actual is not None else None} != {golden.size}",
        }
    # An 8-bit float output may arrive semantically decoded (en/ml dtype) while the
    # golden encodes the same bytes as an int8/uint8 carrier (torch has no native
    # hifloat8); either side being an 8-bit float family dtype routes to the code
    # distance rule, which views both sides as raw int8 codes.
    actual_dtype = _pair_dtype_name(actual)
    fp8_pair = (
        golden_dtype in _FP8_DTYPES
        or actual_dtype in _FP8_DTYPES
        or "hifloat8" in str(golden.dtype)
        or "hifloat8" in str(actual.dtype)
    )
    if fp8_pair:
        return _compare_fp8_codes(actual, golden, index)
    if golden_dtype == "int32":
        return _compare_packed_int4(actual, golden, index)
    if golden_dtype in _LSB_INT_DTYPES or np.issubdtype(golden.dtype, np.integer):
        return _compare_int_lsb(actual, golden, index)
    return _compare_stat_rel_err(actual, golden, index)


def _compare_outputs(*pairs, **kwargs):
    """TestSpec.compare hook: receive (outputs..., goldens...) and judge each pair."""
    outputs = pairs[: len(pairs) // 2]
    goldens = pairs[len(pairs) // 2 :]
    return [
        _compare_pair(actual, golden, index)
        for index, (actual, golden) in enumerate(zip(outputs, goldens))
    ]


class AddRmsNormQuantV2TestSpec:
    golden = staticmethod(add_rms_norm_quant_v2)
    third_party = {"torch": TorchNativeReference}
    compare = staticmethod(_compare_outputs)
    tolerance = _TOLERANCE


class AclnnAddRmsNormQuantV2TestSpec:
    golden = staticmethod(aclnn_add_rms_norm_quant_v2)
    third_party = {"torch": TorchAclnnReference}
    compare = staticmethod(_compare_outputs)
    tolerance = _TOLERANCE


# torch_npu uses PyTorch/torch_npu scalar enums, rather than CANN's dst_type.
_TORCH_DST_TYPES = {
    1: "int8",
    23: "float8_e5m2",
    24: "float8_e4m3fn",
    290: "hifloat8",
    291: "float8_e5m2",
    292: "float8_e4m3fn",
}


def torch_add_rms_norm_quant(
    x1,
    x2,
    gamma,
    scales1,
    zero_points1=None,
    beta=None,
    scales2=None,
    zero_points2=None,
    *,
    axis=-1,
    epsilon=1e-6,
    div_mode=True,
    dst_type=None,
    **kwargs,
):
    """Actual torch_npu schema; on 950 beta selects V2, otherwise V1."""
    if axis != -1:
        raise ValueError("torch_npu.npu_add_rms_norm_quant requires axis=-1")
    values = _aclnn_inputs(
        x1, x2, gamma, scales1, scales2, zero_points1, zero_points2, beta
    )
    dtype = _TORCH_DST_TYPES[1 if dst_type is None else dst_type]
    return _reference(*values, epsilon, div_mode, dtype, False)[:3]


class TorchE2eReference:
    def __call__(
        self,
        x1,
        x2,
        gamma,
        scales1,
        zero_points1=None,
        beta=None,
        scales2=None,
        zero_points2=None,
        *,
        axis=-1,
        epsilon=1e-6,
        div_mode=True,
        dst_type=None,
        **kwargs,
    ):
        values = _aclnn_inputs(
            x1, x2, gamma, scales1, scales2, zero_points1, zero_points2, beta
        )
        dtype = _TORCH_DST_TYPES[1 if dst_type is None else dst_type]
        return _torch_reference(*values, epsilon, div_mode, dtype, False)[:3]


class TorchAddRmsNormQuantTestSpec:
    golden = staticmethod(torch_add_rms_norm_quant)
    third_party = {"torch": TorchE2eReference}
    compare = staticmethod(_compare_outputs)
    tolerance = _TOLERANCE

    @staticmethod
    def pre_compare(y1, y2, x_out, golden_y1, golden_y2, golden_x_out):
        # torch_npu stores HIFLOAT8 in uint8 tensors. Preserve the encoded bits
        # while restoring the semantic dtype used by the standard comparator.
        outputs = [y1, y2, x_out]
        goldens = [golden_y1, golden_y2, golden_x_out]
        for index in (0, 1):
            if (
                goldens[index] is not None
                and goldens[index].dtype.name == "hifloat8"
                and outputs[index].dtype in (np.dtype("uint8"), np.dtype("int8"))
            ):
                outputs[index] = outputs[index].view(hifloat8)
        return outputs + goldens
