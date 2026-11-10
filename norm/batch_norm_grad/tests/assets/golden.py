# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""BatchNormGrad CPU/Promote/NPU golden and native TensorFlow third party.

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
        return _native_npu_golden(
            *inputs,
            epsilon=epsilon,
            data_format=data_format,
            is_training=is_training,
            output_mask=output_mask,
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


def _native_npu_golden(
    y_backprop,
    x,
    scale,
    reserve_space_1,
    reserve_space_2,
    *,
    epsilon,
    data_format,
    is_training,
    output_mask,
):
    """NPU-only native reference, not a Torch third-party baseline.

    No backward formula is composed. The native ATen NPU operator accepts
    saved mean/invstd in training and running mean/variance in inference.
    """
    import torch

    _geometry(x.shape, data_format)
    channel_last = data_format in ("NHWC", "NDHWC")
    native_x = x.movedim(-1, 1).contiguous() if channel_last else x
    native_dy = y_backprop.movedim(-1, 1).contiguous() if channel_last else y_backprop
    running_mean = None if is_training else reserve_space_1
    running_var = None if is_training else reserve_space_2
    saved_mean = reserve_space_1 if is_training else None
    saved_invstd = reserve_space_2 if is_training else None
    outputs = list(
        torch.ops.aten.native_batch_norm_backward(
            native_dy,
            native_x,
            scale,
            running_mean,
            running_var,
            saved_mean,
            saved_invstd,
            is_training,
            epsilon,
            [True, True, True],
        )
    )
    if channel_last:
        outputs[0] = outputs[0].movedim(1, -1)
    outputs.extend((scale.new_empty((0,)), scale.new_empty((0,))))
    return _mask_outputs(outputs, is_training, output_mask)


class ThirdPartyImpl:
    """Native TF counterpart registered by batch_norm_grad_tf_plugin.cpp.

    Only layout/statistics adapters surround FusedBatchNormGradV3; no backward
    formula is composed here. GPU training consumes saved invstd directly.
    TF's CPU kernel instead expects variance, so CPU-only reference tests
    convert positive saved invstd to that backend's representation.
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

        _geometry(x.shape, self.data_format)
        if x.dtype not in (tf.float16, tf.bfloat16, tf.float32):
            raise TypeError("FusedBatchNormGradV3 supports FP16/BF16/FP32 activations")
        shape = tuple(int(dim) for dim in x.shape)
        channel_first = self.data_format in ("NCHW", "NCDHW")
        perm = (
            (0, *range(2, len(shape)), 1) if channel_first else tuple(range(len(shape)))
        )
        channel_last_shape = tuple(shape[i] for i in perm)
        # TF GPU inference fused grad supports NHWC only. Flattening spatial
        # dimensions is a layout adaptation, preserving N, C and reduce count.
        native_shape = (shape[0], -1, 1, int(scale.shape[0]))
        native_x = tf.reshape(tf.transpose(x, perm), native_shape)
        native_dy = tf.reshape(tf.transpose(y_backprop, perm), native_shape)
        stats = reserve_space_2
        # NumPy arrays (NumPy < 2.0) carry no .device attribute; treat as CPU.
        device = str(getattr(x, "device", ""))
        if self.is_training and "GPU:" not in device.upper():
            tf.debugging.assert_positive(
                stats, message="TF CPU variance adapter requires positive saved invstd"
            )
            stats = tf.math.reciprocal(tf.square(stats)) - tf.constant(
                self.epsilon, dtype=stats.dtype
            )
        outputs = list(
            tf.raw_ops.FusedBatchNormGradV3(
                y_backprop=native_dy,
                x=native_x,
                scale=scale,
                reserve_space_1=reserve_space_1,
                reserve_space_2=stats,
                # The Ascend optional input is unused, not a TF opaque workspace.
                reserve_space_3=tf.zeros((0,), dtype=scale.dtype),
                epsilon=self.epsilon,
                data_format="NHWC",
                is_training=self.is_training,
            )
        )
        dx = tf.reshape(outputs[0], channel_last_shape)
        outputs[0] = tf.transpose(dx, tuple(int(i) for i in np.argsort(perm)))
        # TF releases disagree on the trailing reserve outputs (() scalars vs
        # (0,)); align them with BatchNormGradInferShape instead of passing
        # the framework's shape through.
        empty = tf.zeros((0,), dtype=scale.dtype)
        outputs = outputs[:3] + [empty, empty]
        return _mask_outputs(outputs, self.is_training, self.output_mask)


class BatchNormGradSpec:
    golden = staticmethod(batch_norm_grad_golden)
    third_party = {"tf": ThirdPartyImpl}
    tolerance = {
        dtype: {"standard": "cross_check", "level": "L1"}
        for dtype in ("float16", "bfloat16", "float32")
    }
