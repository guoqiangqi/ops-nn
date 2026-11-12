# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# /
"""CPU references for the AddRmsNormDynamicQuant V1/V2 family on Ascend 950.

Adapted from MyTestCase/AddRmsNormDynamicQuant/golden/main.py. All defined
outputs participate in comparison. Disabled output slots return None. ACLNN
INT32 outputs store eight signed INT4 values per word, low nibble first.

The residual and RMS normalization retain FP32 intermediates. Native V2's y3
and y4 are the normalization result before beta; beta affects quantization.
The NumPy implementation and the independent PyTorch FP64 implementation
share only the final storage encoding and the interface adapters.
"""

from functools import wraps

import en_dtypes
import ml_dtypes
import numpy as np
import torch


__spec__ = {
    "add_rms_norm_dynamic_quant": "NativeV1TestSpec",
    "add_rms_norm_dynamic_quant_v2": "NativeV2TestSpec",
    "aclnnAddRmsNormDynamicQuant": "AclnnV1TestSpec",
    "aclnnAddRmsNormDynamicQuantV2": "AclnnV2TestSpec",
    "torch_npu.npu_add_rms_norm_dynamic_quant": "TorchTestSpec",
    "torch.ops.npu.npu_add_rms_norm_dynamic_quant": "TorchTestSpec",
}

_DTYPES = {
    "int8": np.int8,
    "int4": ml_dtypes.int4,
    "int32": np.int32,
    "float8_e4m3fn": ml_dtypes.float8_e4m3fn,
    "float8_e5m2": ml_dtypes.float8_e5m2,
    "hifloat8": en_dtypes.hifloat8,
}
_MAXIMUM = {
    "int8": 127.0,
    "int4": 7.0,
    "int32": 7.0,
    "float8_e4m3fn": 448.0,
    "float8_e5m2": 57344.0,
    "hifloat8": 32768.0,
}
_DST_TYPES = {
    2: "int8",
    29: "int4",
    34: "hifloat8",
    35: "float8_e5m2",
    36: "float8_e4m3fn",
}
_TOLERANCE = {
    "int8": {"standard": "quant"},
    "int4": {"standard": "quant"},
    # int32 (packed int4) outputs are judged per nibble by the compare
    # hook below; a tolerance entry is not declarable for them.
    "float16": {"standard": "stat_rel_err"},
    "bfloat16": {"standard": "stat_rel_err"},
    "float32": {"standard": "stat_rel_err"},
}


def _array(value):
    if hasattr(value, "detach"):
        return value.detach().float().cpu().numpy()
    return np.asarray(value, dtype=np.float32)


def _dtype_name(value):
    try:
        return np.dtype(value).name
    except (TypeError, ValueError):
        return str(value).split(".")[-1]


def _input_dtype(value, metadata):
    dtypes = metadata.get("input_dtypes") or metadata.get("tensor_dtypes")
    name = _dtype_name(dtypes[0] if dtypes else value.dtype)
    return ml_dtypes.bfloat16 if name == "bfloat16" else np.dtype(name)


def _encode_quantized(value, dtype):
    if dtype == "int32":
        if value.shape[-1] % 8:
            raise ValueError("Packed INT4 requires a last dimension divisible by 8")
        nibbles = (value.astype(np.int32) & 15).astype(np.uint32)
        nibbles = nibbles.reshape(*value.shape[:-1], value.shape[-1] // 8, 8)
        words = np.bitwise_or.reduce(
            nibbles << np.arange(0, 32, 4, dtype=np.uint32), axis=-1
        )
        return words.view(np.int32)
    return value.astype(_DTYPES[dtype])


def _numpy_reference(
    x1, x2, gamma, smooth1, smooth2, beta, epsilon, flags, dtype, input_dtype
):
    residual = _array(x1) + _array(x2)
    if residual.size == 0:
        normalized = np.empty_like(residual, dtype=np.float32)
    else:
        rstd = np.reciprocal(
            np.sqrt(
                np.mean(residual * residual, axis=-1, keepdims=True)
                + np.float32(epsilon)
            )
        )
        normalized = residual * rstd * _array(gamma)
    value = normalized if beta is None else normalized + _array(beta)
    quantized = []
    scales = []
    for enabled, smooth in zip(flags[:2], (smooth1, smooth2)):
        if not enabled:
            quantized.append(None)
            scales.append(None)
            continue
        if residual.size == 0:
            quantized.append(_encode_quantized(value, dtype))
            # ACLNN's empty shortcut does not initialize nonempty scale buffers.
            scales.append(None)
            continue
        smoothed = value if smooth is None else value * _array(smooth)
        scale = np.max(np.abs(smoothed), axis=-1, keepdims=True) / np.float32(
            _MAXIMUM[dtype]
        )
        q = smoothed / np.where(scale == 0, np.float32(1), scale)
        if dtype in ("int8", "int4", "int32"):
            q = np.clip(np.rint(q), -_MAXIMUM[dtype] - 1, _MAXIMUM[dtype])
        quantized.append(_encode_quantized(q, dtype))
        scales.append(scale.squeeze(-1).astype(np.float32))
    outputs = [*quantized, residual.astype(input_dtype), *scales]
    return outputs, normalized, normalized.astype(input_dtype)


def _torch_reference(
    x1, x2, gamma, smooth1, smooth2, beta, epsilon, flags, dtype, input_dtype
):
    import torch

    def tensor(value):
        if hasattr(value, "detach"):
            return value.detach().to(device="cpu", dtype=torch.float64)
        return torch.from_numpy(np.asarray(value).astype(np.float64))

    residual = tensor(x1) + tensor(x2)
    if residual.numel() == 0:
        normalized = torch.empty_like(residual)
    else:
        energy = (
            torch.sum(torch.square(residual), dim=-1, keepdim=True) / residual.shape[-1]
        )
        normalized = (
            residual / torch.sqrt(energy + float(np.float32(epsilon))) * tensor(gamma)
        )
    value = normalized if beta is None else normalized + tensor(beta)
    quantized = []
    scales = []
    for enabled, smooth in zip(flags[:2], (smooth1, smooth2)):
        if not enabled:
            quantized.append(None)
            scales.append(None)
            continue
        if residual.numel() == 0:
            quantized.append(_encode_quantized(value.numpy(), dtype))
            scales.append(None)
            continue
        smoothed = value if smooth is None else value * tensor(smooth)
        scale = torch.amax(torch.abs(smoothed), dim=-1, keepdim=True) / _MAXIMUM[dtype]
        q = smoothed / torch.where(scale == 0, torch.ones_like(scale), scale)
        if dtype in ("int8", "int4", "int32"):
            q = torch.round(q).clamp(-_MAXIMUM[dtype] - 1, _MAXIMUM[dtype])
        quantized.append(_encode_quantized(q.numpy(), dtype))
        scales.append(scale.squeeze(-1).numpy().astype(np.float32))
    norm_array = normalized.numpy()
    outputs = [*quantized, residual.numpy().astype(input_dtype), *scales]
    return outputs, norm_array.astype(np.float32), norm_array.astype(input_dtype)


def _reference(metadata):
    return (
        _torch_reference if metadata.get("_independent_reference") else _numpy_reference
    )


def _flags(mask, smooth1, smooth2, count):
    if mask is not None and len(mask):
        if len(mask) != count:
            raise ValueError(f"output mask must contain {count} flags")
        return [bool(value) for value in mask]
    return [True, smooth1 is not None and smooth2 is not None] + [True] * (count - 2)


def native_v1(
    x1,
    x2,
    gamma,
    smooth_scale1=None,
    smooth_scale2=None,
    beta=None,
    epsilon=1e-6,
    output_mask=None,
    dst_type=2,
    **kwargs,
):
    flags = _flags(output_mask, smooth_scale1, smooth_scale2, 2)
    return _reference(kwargs)(
        x1,
        x2,
        gamma,
        smooth_scale1,
        smooth_scale2,
        beta,
        epsilon,
        flags,
        _DST_TYPES[dst_type],
        _input_dtype(x1, kwargs),
    )[0]


def native_v2(
    x1,
    x2,
    gamma,
    smooth_scale1=None,
    smooth_scale2=None,
    beta=None,
    epsilon=1e-6,
    output_mask=None,
    dst_type=2,
    **kwargs,
):
    flags = _flags(output_mask, smooth_scale1, smooth_scale2, 4)
    base, norm32, norm_input = _reference(kwargs)(
        x1,
        x2,
        gamma,
        smooth_scale1,
        smooth_scale2,
        beta,
        epsilon,
        flags,
        _DST_TYPES[dst_type],
        _input_dtype(x1, kwargs),
    )
    return (
        base[:2]
        + [norm32 if flags[2] else None, norm_input if flags[3] else None]
        + base[2:]
    )


def aclnn_v1(
    x1,
    x2,
    gamma,
    smooth_scale1_optional=None,
    smooth_scale2_optional=None,
    epsilon=1e-6,
    y1_out=None,
    y2_out=None,
    x_out=None,
    scale1_out=None,
    scale2_out=None,
    **kwargs,
):
    if _array(x1).ndim not in range(2, 9):
        # Negative-rank cases require an actual API rejection, never numeric PASS.
        return [None] * 5
    dtypes = kwargs.get("tensor_dtypes")
    dtype = _dtype_name(dtypes[5] if dtypes else y1_out.dtype)
    return _reference(kwargs)(
        x1,
        x2,
        gamma,
        smooth_scale1_optional,
        smooth_scale2_optional,
        None,
        epsilon,
        [True, smooth_scale2_optional is not None],
        dtype,
        _input_dtype(x1, kwargs),
    )[0]


def aclnn_v2(
    x1,
    x2,
    gamma,
    smooth_scale1_optional=None,
    smooth_scale2_optional=None,
    beta_optional=None,
    epsilon=1e-6,
    output_mask=None,
    y1_out=None,
    y2_out=None,
    x_out=None,
    scale1_out=None,
    scale2_out=None,
    **kwargs,
):
    if _array(x1).ndim not in range(2, 9):
        return [None] * 5
    dtypes = kwargs.get("tensor_dtypes")
    dtype = _dtype_name(dtypes[6] if dtypes else y1_out.dtype)
    flags = _flags(output_mask, smooth_scale1_optional, smooth_scale2_optional, 2)
    return _reference(kwargs)(
        x1,
        x2,
        gamma,
        smooth_scale1_optional,
        smooth_scale2_optional,
        beta_optional,
        epsilon,
        flags,
        dtype,
        _input_dtype(x1, kwargs),
    )[0]


def torch_api(
    x1,
    x2,
    gamma,
    *,
    smooth_scale1=None,
    smooth_scale2=None,
    beta=None,
    epsilon=1e-6,
    output_mask=None,
    y_dtype=None,
    **kwargs,
):
    dtype = "int8" if y_dtype is None else _dtype_name(y_dtype)
    if dtype == "quint4x2":
        dtype = "int32"
    flags = _flags(output_mask, smooth_scale1, smooth_scale2, 2)
    return _reference(kwargs)(
        x1,
        x2,
        gamma,
        smooth_scale1,
        smooth_scale2,
        beta,
        epsilon,
        flags,
        dtype,
        _input_dtype(x1, kwargs),
    )[0]


def _independent(function):
    @wraps(function)
    def reference(*args, **kwargs):
        kwargs["_independent_reference"] = True
        return function(*args, **kwargs)

    return reference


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


class NativeV1TestSpec:
    golden = native_v1
    compare = staticmethod(_compare_outputs)
    tolerance = _TOLERANCE
    third_party = {"torch": _independent(native_v1)}


class NativeV2TestSpec:
    golden = native_v2
    compare = staticmethod(_compare_outputs)
    tolerance = _TOLERANCE
    third_party = {"torch": _independent(native_v2)}


class AclnnV1TestSpec:
    golden = aclnn_v1
    compare = staticmethod(_compare_outputs)
    tolerance = _TOLERANCE

    class TorchReference:
        def __call__(
            self,
            x1,
            x2,
            gamma,
            smoothScale1Optional=None,
            smoothScale2Optional=None,
            epsilon=1e-6,
            tensor_dtypes=None,
        ):
            return aclnn_v1(
                x1,
                x2,
                gamma,
                smoothScale1Optional,
                smoothScale2Optional,
                epsilon,
                tensor_dtypes=tensor_dtypes,
                _independent_reference=True,
            )

    third_party = {"torch": TorchReference}


class AclnnV2TestSpec:
    golden = aclnn_v2
    compare = staticmethod(_compare_outputs)
    tolerance = _TOLERANCE

    class TorchReference:
        def __call__(
            self,
            x1,
            x2,
            gamma,
            smoothScale1Optional=None,
            smoothScale2Optional=None,
            betaOptional=None,
            epsilon=1e-6,
            outputMask=None,
            tensor_dtypes=None,
        ):
            return aclnn_v2(
                x1,
                x2,
                gamma,
                smoothScale1Optional,
                smoothScale2Optional,
                betaOptional,
                epsilon,
                outputMask,
                tensor_dtypes=tensor_dtypes,
                _independent_reference=True,
            )

    third_party = {"torch": TorchReference}


class TorchTestSpec:
    golden = torch_api
    compare = staticmethod(_compare_outputs)
    tolerance = _TOLERANCE
    third_party = {"torch": _independent(torch_api)}
