"""Conv3DTransposeV2 的独立 CPU golden，用于复现本目录冻结用例。"""

__spec__ = {"conv3d_transpose_v2": "Conv3DTransposeV2TestSpec"}

import ml_dtypes
import numpy as np
import torch
import torch.nn.functional as functional


class Conv3DTransposeV2TestSpec:
    @staticmethod
    def golden(input_size, x, filter, bias=None, offset_w=None, *, strides, pads, dilations, groups,
               data_format, output_padding, offset_x=0, **kwargs):
        del offset_w, kwargs
        if data_format != "NCDHW":
            raise ValueError("padding validation golden supports NCDHW only")
        if len(strides) != 5 or len(dilations) != 5 or len(pads) != 6:
            raise ValueError("invalid Conv3DTransposeV2 spatial attributes")
        if any(int(value) < 0 for value in pads):
            raise ValueError("padding validation requires non-negative original padding")
        if offset_x != 0:
            raise ValueError("padding validation requires offset_x=0")

        x_tensor = torch.from_numpy(np.asarray(x, dtype=np.float32))
        filter_tensor = torch.from_numpy(np.asarray(filter, dtype=np.float32))
        bias_tensor = None if bias is None else torch.from_numpy(np.asarray(bias, dtype=np.float32))
        full = functional.conv_transpose3d(
            x_tensor,
            filter_tensor,
            bias=bias_tensor,
            stride=tuple(int(value) for value in strides[-3:]),
            padding=(0, 0, 0),
            output_padding=tuple(int(value) for value in output_padding[-3:]),
            groups=int(groups),
            dilation=tuple(int(value) for value in dilations[-3:]),
        )

        front, back, top, bottom, left, right = (int(value) for value in pads)
        d_end = full.shape[2] - back
        h_end = full.shape[3] - bottom
        w_end = full.shape[4] - right
        if front >= d_end or top >= h_end or left >= w_end:
            raise ValueError("padding crops the full transpose-convolution output to an empty tensor")
        result = full[:, :, front:d_end, top:h_end, left:w_end]

        expected_shape = tuple(int(value) for value in np.asarray(input_size).reshape(-1))
        if tuple(result.shape) != expected_shape:
            raise ValueError(f"golden shape {tuple(result.shape)} does not match input_size {expected_shape}")
        return [np.asarray(result.numpy(), dtype=ml_dtypes.bfloat16)]
