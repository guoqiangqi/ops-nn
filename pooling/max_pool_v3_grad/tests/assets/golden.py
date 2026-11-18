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

"""Native TensorFlow CPU golden and GPU reference for MaxPoolV3Grad.

The CPU golden accumulates floating gradients in float64; the GPU reference uses
float32 before output rounding. A separate NumPy implementation remains available
for reference validation. Integer values retain exact native precision, including
int64 values above the exact floating-point range.
"""

__spec__ = {"max_pool_v3_grad": "MaxPoolV3GradKernelSpec"}

import ast
import numpy as np
import tensorflow as tf


_MISSING = object()


def _parse(value):
    if not isinstance(value, str):
        return value
    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return value


def _attr(params, name, default=_MISSING):
    if name in params:
        return _parse(params[name])
    for key in (
        "attributes",
        "attrs",
        "other_compilation_params",
        "other_runtime_params",
    ):
        values = _parse(params.get(key))
        if isinstance(values, dict) and name in values:
            return _parse(values[name])
    if default is not _MISSING:
        return default
    raise RuntimeError("Required attribute [{}] is missing.".format(name))


def _as_bool(value):
    value = _parse(value)
    if isinstance(value, str):
        return value.strip().lower() in ("true", "1")
    return bool(value)


def _tensor(value):
    try:
        return tf.convert_to_tensor(value)
    except (TypeError, ValueError, tf.errors.OpError):
        dtype = getattr(value, "dtype", None)
        if str(getattr(dtype, "name", dtype)).lower() == "bfloat16" and hasattr(
            value, "tolist"
        ):
            return tf.convert_to_tensor(value.tolist(), dtype=tf.bfloat16)
        raise


def _spatial(value, data_format):
    value = list(_parse(value))
    if len(value) == 1:
        return int(value[0]), int(value[0])
    if len(value) == 2:
        return int(value[0]), int(value[1])
    axes = (2, 3) if data_format == "NCHW" else (1, 2)
    return int(value[axes[0]]), int(value[axes[1]])


def _pads(value):
    value = list(_parse(value))
    if len(value) == 1:
        return int(value[0]), int(value[0]), int(value[0]), int(value[0])
    if len(value) == 2:
        return int(value[0]), int(value[0]), int(value[1]), int(value[1])
    return tuple(int(item) for item in value[:4])


def _pool_params(input_nhwc, output_nhwc, params, data_format):
    input_h, input_w = input_nhwc.shape.as_list()[1:3]
    output_h, output_w = output_nhwc.shape.as_list()[1:3]
    kernel_h, kernel_w = _spatial(_attr(params, "ksize"), data_format)
    stride_h, stride_w = _spatial(_attr(params, "strides"), data_format)
    mode = str(_attr(params, "padding_mode", "CALCULATED")).upper()

    if _as_bool(_attr(params, "global_pooling", False)):
        return input_h, input_w, 1, 1, 0, 0, output_h, output_w
    if mode == "SAME":
        pad_top = max((output_h - 1) * stride_h + kernel_h - input_h, 0) // 2
        pad_left = max((output_w - 1) * stride_w + kernel_w - input_w, 0) // 2
    elif mode == "VALID":
        pad_top, pad_left = 0, 0
    else:
        pad_top, _, pad_left, _ = _pads(_attr(params, "pads", [0, 0, 0, 0]))
    return kernel_h, kernel_w, stride_h, stride_w, pad_top, pad_left, output_h, output_w


def _select_index(window, floating):
    batch, height, width, channels = window.shape
    values = np.asarray(window, dtype=np.float32 if floating else window.dtype)
    values = values.reshape(batch, height * width, channels)
    selected = np.argmax(values, axis=1)
    if floating:
        nan = np.isnan(values)
        last_nan = height * width - 1 - np.argmax(nan[:, ::-1, :], axis=1)
        selected = np.where(np.any(nan, axis=1), last_nan, selected)
    return selected


def _tf_max_pool_grad(orig_input, orig_output, grad, pool_params, exact=False):
    kernel_h, kernel_w, stride_h, stride_w, pad_top, pad_left, output_h, output_w = (
        pool_params
    )
    batch, input_h, input_w, channels = orig_input.shape.as_list()
    if 0 in (batch, input_h, input_w, channels, output_h, output_w):
        dtype = (
            tf.float64 if exact and orig_input.dtype.is_floating else orig_input.dtype
        )
        return tf.zeros_like(orig_input, dtype=dtype)

    input_data = orig_input.numpy()
    grad_data = grad.numpy()
    floating = orig_input.dtype.is_floating
    if floating:
        # golden(exact=True) 用 f64 累加: cross_check 下 golden 必须比被测(NPU)与三方(f32)都准,
        # 否则三方误差恒为 0、mare 分母退化为 small_value 托底, 并行累加顺序的 1ulp 噪声即误报;
        # 三方(exact=False)保持 f32, 扮演真实竞品, 与 NPU 同为 f32 舍入、对 f64 golden 误差同量级.
        accumulator_dtype = np.float64 if exact else np.float32
    elif orig_input.dtype.name.startswith("uint"):
        accumulator_dtype = np.uint64
    else:
        accumulator_dtype = np.int64
    result = np.zeros(input_data.shape, dtype=accumulator_dtype)
    grad_data = np.asarray(grad_data, dtype=accumulator_dtype)
    batch_index = np.arange(batch)[:, np.newaxis]
    channel_index = np.arange(channels)[np.newaxis, :]

    for output_h_index in range(output_h):
        raw_h_start = output_h_index * stride_h - pad_top
        h_start = max(raw_h_start, 0)
        h_end = min(raw_h_start + kernel_h, input_h)
        if h_start >= h_end:
            continue
        for output_w_index in range(output_w):
            raw_w_start = output_w_index * stride_w - pad_left
            w_start = max(raw_w_start, 0)
            w_end = min(raw_w_start + kernel_w, input_w)
            if w_start >= w_end:
                continue

            window = input_data[:, h_start:h_end, w_start:w_end, :]
            index = _select_index(window, floating)
            selected_h = h_start + index // (w_end - w_start)
            selected_w = w_start + index % (w_end - w_start)
            np.add.at(
                result,
                (batch_index, selected_h, selected_w, channel_index),
                grad_data[:, output_h_index, output_w_index, :],
            )
    if exact and floating:
        return tf.convert_to_tensor(result)
    return tf.convert_to_tensor(result, dtype=orig_input.dtype)


def _golden(orig_input, orig_output, grad, params, exact=False):
    input_tensor, output_tensor, grad_tensor = (
        _tensor(orig_input),
        _tensor(orig_output),
        _tensor(grad),
    )
    data_format = str(_attr(params, "data_format", "NCHW")).upper()
    if data_format == "NCHW":
        input_nhwc, output_nhwc, grad_nhwc = (
            tf.transpose(input_tensor, [0, 2, 3, 1]),
            tf.transpose(output_tensor, [0, 2, 3, 1]),
            tf.transpose(grad_tensor, [0, 2, 3, 1]),
        )
    else:
        input_nhwc, output_nhwc, grad_nhwc = input_tensor, output_tensor, grad_tensor
    if 0 in input_nhwc.shape.as_list():
        dtype = (
            tf.float64
            if exact and input_tensor.dtype.is_floating
            else input_tensor.dtype
        )
        return tf.zeros_like(input_tensor, dtype=dtype).numpy()

    pool_params = _pool_params(input_nhwc, output_nhwc, params, data_format)
    result = _tf_max_pool_grad(
        input_nhwc, output_nhwc, grad_nhwc, pool_params, exact=exact
    )
    if data_format == "NCHW":
        result = tf.transpose(result, [0, 3, 1, 2])
    if exact and input_tensor.dtype.is_floating:
        # f64 高精度基准保持原精度返回(Promote 下 golden 声明 dtype 即为抬档后的 f64);
        # cast 回窄档会把 golden 重新舍入, 使其失去"比被测与三方都准"的基准地位.
        return result.numpy()
    return tf.cast(result, input_tensor.dtype).numpy()


def _native_tf_reference(
    orig_input, orig_output, grad, params, require_gpu=False, exact=False
):
    """Independent TensorFlow reductions, with bounded batches of pooling windows."""
    x, y, dy = _tensor(orig_input), _tensor(orig_output), _tensor(grad)
    nchw = str(_attr(params, "data_format", "NCHW")).upper() == "NCHW"
    if nchw:
        x, y, dy = (tf.transpose(t, [0, 2, 3, 1]) for t in (x, y, dy))
    n, height, width, channels = x.shape.as_list()
    kh, kw, sh, sw, top, left, oh, ow = _pool_params(
        x, y, params, "NCHW" if nchw else "NHWC"
    )
    if 0 in (n, height, width, channels, oh, ow):
        dtype = tf.float64 if exact and x.dtype.is_floating else x.dtype
        return tf.zeros_like(_tensor(orig_input), dtype=dtype).numpy()
    original_dtype = x.dtype
    if original_dtype in (tf.int8, tf.uint8, tf.int16, tf.uint16):
        # TF lacks GPU reduction/scatter kernels for narrow integers. Exact
        # int32 widening keeps all input values and preserves modular output.
        x = tf.cast(x, tf.int32)
    accumulator = (
        (tf.float64 if exact else tf.float32) if original_dtype.is_floating else x.dtype
    )
    result = tf.zeros([n * height * width * channels], dtype=accumulator)
    flat_x = tf.reshape(x, [n, height * width, channels])
    flat_dy = tf.reshape(dy, [n, oh * ow, channels])
    locations = tf.range(kh * kw, dtype=tf.int64)[None, :]
    batch_ids = tf.range(n, dtype=tf.int64)[:, None, None] * (height * width * channels)
    channel_ids = tf.range(channels, dtype=tf.int64)[None, None, :]
    chunk = max(1, min(1_048_576, 4_000_000 // (n * kh * kw * channels)))
    for start in range(0, oh * ow, chunk):
        end = min(start + chunk, oh * ow)
        outputs = tf.range(start, end, dtype=tf.int64)[:, None]
        h = outputs // ow * sh - top + locations // kw
        w = outputs % ow * sw - left + locations % kw
        valid = (h >= 0) & (h < height) & (w >= 0) & (w < width)
        spatial = tf.clip_by_value(h, 0, height - 1) * width + tf.clip_by_value(
            w, 0, width - 1
        )
        window = tf.gather(flat_x, spatial, axis=1)
        valid_values = valid[None, :, :, None]
        lowest = (
            -np.inf
            if original_dtype.is_floating
            else np.iinfo(original_dtype.as_numpy_dtype).min
        )
        maxima = tf.reduce_max(
            tf.where(valid_values, window, tf.cast(lowest, x.dtype)),
            axis=2,
            keepdims=True,
        )
        if require_gpu and "GPU" not in maxima.device.upper():
            raise RuntimeError("TensorFlow maximum reduction did not execute on GPU")
        if exact and "CPU" not in maxima.device.upper():
            raise RuntimeError("TensorFlow golden maximum did not execute on CPU")
        candidates = valid_values & tf.equal(window, maxima)
        selected = tf.reduce_min(
            tf.where(candidates, locations[None, :, :, None], kh * kw), axis=2
        )
        if x.dtype.is_floating:
            nan = valid_values & tf.math.is_nan(window)
            last_nan = tf.reduce_max(
                tf.where(nan, locations[None, :, :, None], -1), axis=2
            )
            selected = tf.where(last_nan >= 0, last_nan, selected)
        has_input = tf.reduce_any(valid, axis=1)[None, :, None]
        selected = tf.where(has_input, selected, tf.zeros_like(selected))
        h_selected = outputs[:, 0][None, :, None] // ow * sh - top + selected // kw
        w_selected = outputs[:, 0][None, :, None] % ow * sw - left + selected % kw
        indices = batch_ids + (h_selected * width + w_selected) * channels + channel_ids
        updates = tf.cast(flat_dy[:, start:end, :], accumulator)
        updates = tf.where(has_input, updates, tf.zeros_like(updates))
        # Completely padded windows have no destination; their zero updates use index 0.
        indices = tf.where(has_input, indices, tf.zeros_like(indices))
        result = tf.tensor_scatter_nd_add(
            result, tf.reshape(indices, [-1, 1]), tf.reshape(updates, [-1])
        )
    if require_gpu and "GPU" not in result.device.upper():
        raise RuntimeError("TensorFlow gradient scatter did not execute on GPU")
    if exact and "CPU" not in result.device.upper():
        raise RuntimeError("TensorFlow golden scatter did not execute on CPU")
    result = tf.reshape(result, [n, height, width, channels])
    if nchw:
        result = tf.transpose(result, [0, 3, 1, 2])
    if exact and original_dtype.is_floating:
        return result.numpy()
    return tf.cast(result, original_dtype).numpy()


class MaxPoolV3GradKernelSpec:
    @staticmethod
    def customize_inputs(orig_input, orig_output, grad, **kwargs):
        # Infinite range endpoints may be finite-clamped by input generators.
        name = str(kwargs.get("testcase_name", ""))
        if name.startswith("general_") and name.endswith("_neginf"):
            orig_input.fill(-np.inf)
        return orig_input, orig_output, grad

    @staticmethod
    def golden(orig_input, orig_output, grad, **kwargs):
        with tf.device("/CPU:0"):
            return [
                _native_tf_reference(orig_input, orig_output, grad, kwargs, exact=True)
            ]

    class ThirdPartyImpl:
        def __init__(self, **kwargs):
            self.params = kwargs

        def __call__(self, orig_input, orig_output, grad, device=None, **kwargs):
            # Preserve attributes supplied at call time as well as construction.
            params = dict(self.params)
            params.update(kwargs)
            require_gpu = device is not None and "GPU" in str(device).upper()
            if require_gpu:
                # Keep scatter accumulation reproducible when cancellation
                # makes cross-check ratios sensitive to atomic update order.
                tf.config.experimental.enable_op_determinism()
            with tf.device(device):
                return [
                    _native_tf_reference(
                        orig_input, orig_output, grad, params, require_gpu=require_gpu
                    )
                ]

    third_party = {"tf": ThirdPartyImpl}
    tolerance = {
        "float16": {"standard": "cross_check", "level": "L1"},
        "float32": {"standard": "cross_check", "level": "L1"},
        "bfloat16": {"standard": "cross_check", "level": "L1"},
        "int8": {"standard": "binary_equal"},
        "uint8": {"standard": "binary_equal"},
        "int16": {"standard": "binary_equal"},
        "uint16": {"standard": "binary_equal"},
        "int32": {"standard": "binary_equal"},
        "int64": {"standard": "binary_equal"},
    }
