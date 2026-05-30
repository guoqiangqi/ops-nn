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
__golden__ = {
    "kernel": {
        "mat_mul_v3": "mat_mul_v3_golden"
    }
}

import torch
import numpy as np
import re
from ml_dtypes import bfloat16


class MatMulV3GoldenHelper:

    CUBE_M0 = 16
    CUBE_BLOCK_BITS = 256

    DTYPE_TO_FRACTAL = {
        'float16': (CUBE_M0, CUBE_BLOCK_BITS // 16),
        'bfloat16': (CUBE_M0, CUBE_BLOCK_BITS // 16),
        'float32': (CUBE_M0, CUBE_BLOCK_BITS // 32),
    }

    RESOLVE_DTYPE_MAP = {
        'bfloat16': bfloat16,
        'float16': np.float16,
        'float32': np.float32,
        'int8': np.int8,
        'int32': np.int32,
    }

    COMPUTE_DTYPE = np.float32

    SUPPORTED_INPUT_DTYPES = ('float16', 'bfloat16', 'float32')
    VALID_IMPL_MODES = (0, 1, 32, 64)
    VALID_OUTPUT_FOR_INPUT = {
        'float16': ('float16', 'float32'),
        'bfloat16': ('bfloat16', 'float32'),
        'float32': ('float32',),
    }

    # ================================================================
    # 1. __init__: 解析参数，存储实例属性
    # ================================================================

    def __init__(self, x1, x2, bias=None, offset_w=None, *,
                 transpose_x1=False, transpose_x2=False,
                 offset_x=0, **kwargs):
        self._x1_raw = x1
        self._x2_raw = x2
        self._bias_raw = bias
        self._offset_w_raw = offset_w
        self._transpose_x1 = transpose_x1
        self._transpose_x2 = transpose_x2
        self._offset_x = offset_x

        self._input_formats = kwargs.get('input_formats', ())
        self._output_formats = kwargs.get('output_formats', ())
        self._impl_mode = kwargs.get('impl_mode',
                                     kwargs.get('opImplMode', None))
        self._output_dtypes = kwargs.get('output_dtypes')
        self._input_ori_shapes = kwargs.get('input_ori_shapes', None)

        self._x1_dtype = self._get_dtype_name(x1)
        self._x2_dtype = self._get_dtype_name(x2)
        self._bias_dtype = self._get_dtype_name(bias)
        self._offset_w_dtype = self._get_dtype_name(offset_w)

        self._format_x1 = self._get_safe(self._input_formats, 0, 'ND')
        self._format_x2 = self._get_safe(self._input_formats, 1, 'ND')
        self._format_bias = self._get_safe(self._input_formats, 2, 'ND')
        self._format_out = self._get_safe(self._output_formats, 0, 'ND')

        self._is_hf32 = (self._impl_mode == 64
                         and self._x1_dtype == 'float32')

        self._out_dtype = self._resolve_output_dtype(
            self._output_dtypes, fallback_dtype_str=self._x1_dtype)

        self._x1 = None
        self._x2 = None
        self._bias_tensor = None

    def _fractal_shape(self, dtype_str):
        if dtype_str in self.DTYPE_TO_FRACTAL:
            return self.DTYPE_TO_FRACTAL[dtype_str]
        res = re.match(r'[^\d]+(\d+)', dtype_str)
        if res:
            bit_width = int(res[1])
            return self.CUBE_M0, self.CUBE_BLOCK_BITS // bit_width
        return self.CUBE_M0, self.CUBE_M0

    def _gen_axes_for_transpose(self, offset, base):
        return [x for x in range(offset)] + [x + offset for x in base]

    def _nz_to_nd(self, data, dtype_str, ori_shape=None):
        m0, n0 = self._fractal_shape(dtype_str)
        batch_dims = data.shape[:-4]
        n1, m1 = data.shape[-4], data.shape[-3]
        padded_shape = list(batch_dims) + [m1 * m0, n1 * n0]
        array_trans = self._gen_axes_for_transpose(
            len(data.shape) - 4, [1, 2, 0, 3])
        data = data.transpose(*array_trans).reshape(padded_shape)
        if ori_shape is not None:
            m_ori, n_ori = ori_shape[-2:]
            slices = ([slice(None)] * len(batch_dims)
                      + [slice(None, m_ori), slice(None, n_ori)])
            data = data[tuple(slices)]
        return data

    def _hf_32_input_generate(self, input_fp32):
        """
        FP32 → HF32 精度转换，模拟昇腾 Cube 单元内部 HF32 计算行为。

        HF32 定义：
            32位浮点格式，与 FP32 数值范围相同但尾数精度降低：
            ┌─────────┬──────────┬──────────────────┬─────────────────┐
            │  类型   │ 符号位   │   指数位(bias=127)│  显式尾数位      │
            ├─────────┼──────────┼──────────────────┼─────────────────┤
            │  FP32   │  1 bit   │  8 bits           │  23 bits        │
            │  HF32   │  1 bit   │  8 bits           │  11 bits        │
            └─────────┴──────────┴──────────────────┴─────────────────┘
            FP32/HF32 共享相同的 bit layout 高 20 位（bit31..bit12）：
              bit31:     符号位（不变）
              bit30-23:  指数位（不变，bias=127，数值范围与FP32相同）
              bit22-12:  HF32 尾数位（保留FP32尾数的最高11位）
              bit11-0:   被截断的FP32尾数低12位（HF32中置零）

            因此 HF32 精度 ≈ FP16（10位显式尾数 + 1位隐式1 → 12位有效精度），
            而 FP32 为 24位有效精度。

        转换原理：
            1. 使用 uint32 视图操作 bit，避免有符号算术右移导致负数符号扩展
               污染指数域的问题
            2. 截断：保留 bit31..bit12，清除 bit11..bit0（mask = 0xFFFFF000）
            3. 舍入：采用 IEEE RNE（Round to Nearest Even）策略
               - guard  bit: bit11（截断边界的第一位，即 FP32 尾数 M11）
               - round  bit: bit10（截断边界的第二位，即 FP32 尾数 M10）
               - sticky bit: bit9..bit0 任一非0（截断区域的其余位）
               - lsb    bit: bit12（保留区域的最低位，用于 round-to-even 判断）
               舍入规则：
                 当 guard=1 时：
                   - 若 round=1 或 sticky≠0：向上舍入（+1 到 bit12）
                   - 若 round=0 且 sticky=0：round-to-even（lsb=1则舍入，lsb=0则保留）
                 当 guard=0 时：直接截断（已精确，无需舍入）
               简化公式：round_up = guard & (round | sticky | lsb)

            4. 若需向上舍入，在 bit12 位置加 1（即 +0x1000），进位自然传播到指数
        """
        x = input_fp32.view(np.uint32)
        truncated = x & np.uint32(0xFFFFF000)
        guard = (x >> np.uint32(11)) & np.uint32(1)
        round_bit = (x >> np.uint32(10)) & np.uint32(1)
        sticky = ((x & np.uint32(0x3FF)) != np.uint32(0)).astype(np.uint32)
        lsb = (x >> np.uint32(12)) & np.uint32(1)
        round_up = guard & (round_bit | sticky | lsb)
        result = truncated + (round_up << np.uint32(12))
        return result.view(np.float32)

    def _get_safe(self, container, idx, out_of_range=None):
        if container is None or len(container) == 0:
            return out_of_range
        if idx >= len(container) or idx < -len(container):
            if out_of_range is not None:
                return out_of_range
        return container[idx]

    def _get_dtype_name(self, arr):
        if arr is None:
            return None
        return (arr.dtype.name
                if hasattr(arr.dtype, 'name') else str(arr.dtype))

    def _to_compute_tensor(self, arr):
        if isinstance(arr, torch.Tensor):
            return arr.to(dtype=torch.float32)
        arr_np = np.asarray(arr)
        if arr_np.dtype == np.float32:
            return torch.from_numpy(arr_np)
        return torch.from_numpy(arr_np.astype(np.float32))

    def _resolve_output_dtype(self, output_dtypes, fallback_dtype_str=None):
        if not output_dtypes:
            if (fallback_dtype_str is not None
                    and fallback_dtype_str in self.RESOLVE_DTYPE_MAP):
                return self.RESOLVE_DTYPE_MAP[fallback_dtype_str]
            return self.COMPUTE_DTYPE
        dtype_str = (output_dtypes[0]
                     if isinstance(output_dtypes, (list, tuple))
                     else output_dtypes)
        if isinstance(dtype_str, str) and dtype_str in self.RESOLVE_DTYPE_MAP:
            return self.RESOLVE_DTYPE_MAP[dtype_str]
        try:
            return np.dtype(dtype_str)
        except Exception:
            return self.COMPUTE_DTYPE

    # ================================================================
    # 2. validate_inputs: 用例输入规则检测
    # ================================================================

    def validate_inputs(self):
        if self._x1_dtype != self._x2_dtype:
            raise ValueError(
                f"x1 dtype ({self._x1_dtype}) must match "
                f"x2 dtype ({self._x2_dtype})")

        if self._x1_dtype not in self.SUPPORTED_INPUT_DTYPES:
            raise ValueError(
                f"x1/x2 dtype must be one of {self.SUPPORTED_INPUT_DTYPES}, "
                f"got {self._x1_dtype}")

        if self._bias_raw is not None:
            valid_bias_dtypes = (self._x1_dtype, 'float32')
            if self._bias_dtype not in valid_bias_dtypes:
                raise ValueError(
                    f"bias dtype ({self._bias_dtype}) must be one of "
                    f"{valid_bias_dtypes}")

        if (self._offset_w_raw is not None
                and self._offset_w_dtype != 'int8'):
            raise ValueError(
                f"offset_w dtype must be int8, "
                f"got {self._offset_w_dtype}")

        if (self._impl_mode is not None
                and self._impl_mode not in self.VALID_IMPL_MODES):
            raise ValueError(
                f"impl_mode must be one of {self.VALID_IMPL_MODES}, "
                f"got {self._impl_mode}")

        if self._impl_mode == 64 and self._x1_dtype != 'float32':
            raise ValueError(
                f"HF32 mode (impl_mode=64) requires float32 inputs, "
                f"got {self._x1_dtype}")

        if self._format_x1 == 'FRACTAL_NZ':
            raise ValueError(
                "FRACTAL_NZ format is not supported for x1, "
                "x1 must be ND format")
        if self._format_x2 == 'FRACTAL_NZ':
            ori = (self._get_safe(self._input_ori_shapes, 1)
                   if self._input_ori_shapes else None)
            if ori is None:
                raise ValueError(
                    "FRACTAL_NZ format for x2 requires input_ori_shapes")

        if self._output_dtypes is not None:
            out_dtype_str = (self._output_dtypes[0]
                             if isinstance(self._output_dtypes, (list, tuple))
                             else self._output_dtypes)
            allowed = self.VALID_OUTPUT_FOR_INPUT.get(self._x1_dtype, ())
            if out_dtype_str not in allowed:
                raise ValueError(
                    f"input dtype {self._x1_dtype} supports "
                    f"output dtypes {allowed}, got {out_dtype_str}")

    # ================================================================
    # 3. generate_inputs: 数据生成（格式转换、精度截断、
    #                       dtype提升、transpose）
    # ================================================================

    def generate_inputs(self):
        self._x1 = np.asarray(self._x1_raw)
        self._x2 = np.asarray(self._x2_raw)

        if self._format_x2 == 'FRACTAL_NZ':
            x2_ori = (self._get_safe(self._input_ori_shapes, 1)
                      if self._input_ori_shapes else None)
            self._x2 = self._nz_to_nd(self._x2, self._x2_dtype, x2_ori)

        if self._is_hf32:
            self._x1 = self._hf_32_input_generate(self._x1)
            self._x2 = self._hf_32_input_generate(self._x2)

        self._x1 = self._to_compute_tensor(self._x1)
        self._x2 = self._to_compute_tensor(self._x2)

        if self._transpose_x1:
            self._x1 = self._x1.transpose(-2, -1)
        if self._transpose_x2:
            self._x2 = self._x2.transpose(-2, -1)

        if self._bias_raw is not None:
            self._bias_tensor = self._to_compute_tensor(self._bias_raw)

    # ================================================================
    # 4. compute_golden: golden计算（matmul + bias +
    #                       输出格式转换 + dtype cast）
    # ================================================================

    def compute_golden(self):
        out = torch.matmul(self._x1, self._x2)

        if self._bias_tensor is not None:
            out = out + self._bias_tensor

        out_np = out.numpy()

        return out_np.astype(self._out_dtype)


def mat_mul_v3_golden(x1, x2, bias=None, offset_w=None, *,
                      transpose_x1: bool = False,
                      transpose_x2: bool = False,
                      offset_x: int = 0, **kwargs):
    helper = MatMulV3GoldenHelper(
        x1, x2, bias, offset_w,
        transpose_x1=transpose_x1,
        transpose_x2=transpose_x2,
        offset_x=offset_x,
        **kwargs)
    helper.validate_inputs()
    helper.generate_inputs()
    return helper.compute_golden()