# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""BatchNormGrad kernel/GEIR golden and Torch/TensorFlow third-party references.

Training consumes saved mean and inverse standard deviation, not variance.
Inference consumes running mean/variance and only writes enabled output_mask
entries. None skips comparison of unwritten outputs; the two unused reserve
outputs have shape (0,), as specified by BatchNormGradInferShape. The optional
reserve_space_3 is unused. No reference recomputes the supplied statistics.
"""

import numpy as np


__golden__ = {"kernel": {"batch_norm_grad": "batch_norm_grad_golden"}}
__spec__ = {"batch_norm_grad": "BatchNormGradSpec"}


def _geometry(shape, data_format):
    ranks = {"NHWC": 4, "NCHW": 4, "NDHWC": 5, "NCDHW": 5}
    if data_format not in ranks or len(shape) != ranks[data_format]:
        raise ValueError(f"Unsupported shape/format: {shape}, {data_format}")
    channel = len(shape) - 1 if data_format in ("NHWC", "NDHWC") else 1
    axes = tuple(i for i in range(len(shape)) if i != channel)
    broadcast = tuple(shape[channel] if i == channel else 1 for i in range(len(shape)))
    count = int(np.prod([shape[i] for i in axes]))
    return axes, broadcast, count


def _mask_outputs(outputs, is_training, output_mask):
    if is_training:
        return outputs
    if len(output_mask) != 3:
        raise ValueError("output_mask must contain three entries")
    return [
        value if enabled else None for value, enabled in zip(outputs[:3], output_mask)
    ] + outputs[3:]


def _output_dtype(kwargs, index, default):
    dtypes = kwargs.get("output_dtypes") or ()
    dtype = dtypes[index] if index < len(dtypes) else default
    if isinstance(dtype, (list, tuple)):
        dtype = dtype[0]
    return default if dtype is None else dtype


def batch_norm_grad_golden(
    y_backprop,
    x,
    scale,
    reserve_space_1,
    reserve_space_2,
    reserve_space_3=None,
    *,
    epsilon=1e-4,
    data_format="NHWC",
    is_training=True,
    output_mask=(True, False, False),
    device="cpu",
    **kwargs,
):
    """NumPy CPU/Promote reference, or device-native Torch for NPU mode."""
    if device != "cpu":
        import torch

        def to_device(value):
            if value is None:
                return None
            # NumPy's bfloat16 extension has no torch.from_numpy mapping.
            if value.dtype.name == "bfloat16":
                return torch.from_numpy(value.astype(np.float32)).to(
                    device=device, dtype=torch.bfloat16
                )
            return torch.from_numpy(value).to(device)

        inputs = [
            to_device(value)
            for value in (y_backprop, x, scale, reserve_space_1, reserve_space_2)
        ]
        return _BatchNormGradTorch(epsilon, data_format, is_training, output_mask)(
            *inputs
        )
    axes, broadcast, count = _geometry(x.shape, data_format)
    compute_dtype = np.result_type(y_backprop.dtype, x.dtype, scale.dtype, np.float32)
    dy = y_backprop.astype(compute_dtype)
    centered = x.astype(compute_dtype) - reserve_space_1.astype(compute_dtype).reshape(
        broadcast
    )
    stats = reserve_space_2.astype(compute_dtype)
    rstd = stats if is_training else 1 / np.sqrt(stats + compute_dtype.type(epsilon))
    rstd = rstd.reshape(broadcast)
    normalized = centered * rstd
    dscale = np.sum(dy * normalized, axis=axes)
    doffset = np.sum(dy, axis=axes)
    if is_training:
        dx = (
            dy
            - doffset.reshape(broadcast) / count
            - normalized * dscale.reshape(broadcast) / count
        )
    else:
        dx = dy
    dx = dx * scale.astype(compute_dtype).reshape(broadcast) * rstd
    outputs = [
        dx.astype(_output_dtype(kwargs, 0, x.dtype)),
        dscale.astype(_output_dtype(kwargs, 1, scale.dtype)),
        doffset.astype(_output_dtype(kwargs, 2, scale.dtype)),
        np.empty((0,), dtype=_output_dtype(kwargs, 3, scale.dtype)),
        np.empty((0,), dtype=_output_dtype(kwargs, 4, scale.dtype)),
    ]
    return _mask_outputs(outputs, is_training, output_mask)


class _BatchNormGradTorch:
    """Device-preserving Torch composition using the supplied saved statistics."""

    def __init__(
        self,
        epsilon=1e-4,
        data_format="NHWC",
        is_training=True,
        output_mask=(True, False, False),
        **kwargs,
    ):
        self.epsilon = epsilon
        self.data_format = data_format
        self.is_training = is_training
        self.output_mask = output_mask

    def __call__(
        self,
        y_backprop,
        x,
        scale,
        reserve_space_1,
        reserve_space_2,
        reserve_space_3=None,
        **kwargs,
    ):
        import torch

        axes, broadcast, count = _geometry(x.shape, self.data_format)
        dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        dy = y_backprop.to(dtype)
        centered = x.to(dtype) - reserve_space_1.to(dtype).reshape(broadcast)
        stats = reserve_space_2.to(dtype)
        rstd = stats if self.is_training else torch.rsqrt(stats + self.epsilon)
        rstd = rstd.reshape(broadcast)
        normalized = centered * rstd
        dscale = (dy * normalized).sum(dim=axes)
        doffset = dy.sum(dim=axes)
        dx = dy
        if self.is_training:
            dx = (
                dy
                - doffset.reshape(broadcast) / count
                - normalized * dscale.reshape(broadcast) / count
            )
        dx = dx * scale.to(dtype).reshape(broadcast) * rstd
        outputs = [
            dx.to(x.dtype),
            dscale.to(scale.dtype),
            doffset.to(scale.dtype),
            scale.new_empty((0,)),
            scale.new_empty((0,)),
        ]
        return _mask_outputs(outputs, self.is_training, self.output_mask)


class _BatchNormGradTensorFlow:
    """TensorFlow composition, including CPU-safe channel-first and 5D paths.

    FusedBatchNormGradV3's reserve_space_2 is backend-specific (CPU variance,
    GPU invstd). Compose explicitly so the Ascend saved-invstd contract also
    works for arbitrary supplied statistics on either TensorFlow backend.
    """

    def __init__(
        self,
        epsilon=1e-4,
        data_format="NHWC",
        is_training=True,
        output_mask=(True, False, False),
        **kwargs,
    ):
        self.epsilon = epsilon
        self.data_format = data_format
        self.is_training = is_training
        self.output_mask = output_mask

    def __call__(
        self,
        y_backprop,
        x,
        scale,
        reserve_space_1,
        reserve_space_2,
        reserve_space_3=None,
        **kwargs,
    ):
        import tensorflow as tf

        axes, broadcast, count = _geometry(x.shape, self.data_format)
        dtype = tf.float64 if x.dtype == tf.float64 else tf.float32
        dy = tf.cast(y_backprop, dtype)
        centered = tf.cast(x, dtype) - tf.reshape(
            tf.cast(reserve_space_1, dtype), broadcast
        )
        stats = tf.cast(reserve_space_2, dtype)
        rstd = (
            stats
            if self.is_training
            else tf.math.rsqrt(stats + tf.constant(self.epsilon, dtype=dtype))
        )
        rstd = tf.reshape(rstd, broadcast)
        normalized = centered * rstd
        dscale = tf.reduce_sum(dy * normalized, axis=axes)
        doffset = tf.reduce_sum(dy, axis=axes)
        dx = dy
        if self.is_training:
            dx = (
                dy
                - tf.reshape(doffset, broadcast) / count
                - normalized * tf.reshape(dscale, broadcast) / count
            )
        dx = dx * tf.reshape(tf.cast(scale, dtype), broadcast) * rstd
        outputs = [
            tf.cast(dx, x.dtype),
            tf.cast(dscale, scale.dtype),
            tf.cast(doffset, scale.dtype),
            tf.zeros((0,), dtype=scale.dtype),
            tf.zeros((0,), dtype=scale.dtype),
        ]
        return _mask_outputs(outputs, self.is_training, self.output_mask)


class BatchNormGradSpec:
    golden = staticmethod(batch_norm_grad_golden)
    third_party = {"torch": _BatchNormGradTorch, "tf": _BatchNormGradTensorFlow}
    tolerance = {
        dtype: {"standard": "cross_check", "level": "L1"}
        for dtype in ("float16", "bfloat16", "float32")
    }
