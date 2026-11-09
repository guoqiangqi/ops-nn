#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ---------------------------------------------------------------------------------------------

"""AscendAntiQuant TTK TestSpec（golden / third_party / tolerance）。

算子语义（per-tensor 反量化，scale/offset 为标量属性）：
    sqrt_mode == False : y = cast((x + offset) * scale)
    sqrt_mode == True  : y = cast((x + offset) * scale * scale)
    dtype = 0 -> float32, dtype = 1 -> float16

输入 x 支持 int8 / float8_e5m2 / float8_e4m3fn / hifloat8，统一解码到
float64 后按上式求真值，最后一次性 cast 到输出 dtype（不提前舍入）。

golden 仅依赖 numpy 与扩展 dtype 包（ml_dtypes / en_dtypes），不 import
tensorflow：golden.py 会被原样同步到 torch-only 的远端 GPU 端点执行，且
TTK worker 进程已加载 CANN/TBE，进程内 import tensorflow 会因符号冲突崩溃。
"""

import numpy as np

__spec__ = {
    "ascend_anti_quant": "AscendAntiQuantTestSpec",
    "AscendAntiQuant": "AscendAntiQuantTestSpec",
}


class AscendAntiQuantTestSpec:
    """AscendAntiQuant 的 golden / 三方实现 / 精度判据声明。"""

    @staticmethod
    def _decode_to_float64(x):
        """量化输入统一解码为 float64。

        int8 等原生 dtype 直接 astype；float8_e5m2 / float8_e4m3fn（ml_dtypes）
        与 hifloat8（en_dtypes）扩展 dtype 的 astype 即按位解码；无扩展 dtype
        包的 void 线格式兜底按 hifloat8 位解释。
        """
        arr = np.asarray(x)
        if arr.dtype.kind == "V":
            try:
                from en_dtypes import hifloat8
            except ImportError as exc:
                raise TypeError(
                    f"cannot decode void input dtype {arr.dtype} without en_dtypes"
                ) from exc
            return np.ascontiguousarray(arr).view(np.uint8).view(hifloat8).astype(np.float64)
        return arr.astype(np.float64)

    def golden(x, *, scale=1.0, offset=0.0, dtype=1, sqrt_mode=False, **kwargs):
        x_fp64 = AscendAntiQuantTestSpec._decode_to_float64(x)

        s = float(scale * scale if sqrt_mode else scale)
        off = float(offset)

        y = (x_fp64 + off) * s

        return [y.astype(np.float16 if dtype == 1 else np.float32)]

    class TorchImpl:
        """torch 三方竞品实现：(x + offset) * scale。

        按算子规格在 float32 上计算（模拟真实竞品 GPU 实现）：fp32 加法后
        逐次乘 scale；sqrt_mode 为两次独立的 fp32 乘法，而非先算
        s_eff=scale*scale 再乘——两种舍入路径在 fp32 下有 1-ulp 级差异。
        golden 保持 float64 真值作基准。
        """

        def __init__(self, *, scale=1.0, offset=0.0, dtype=1, sqrt_mode=False, **kwargs):
            self.scale = float(scale)
            self.offset = float(offset)
            self.dtype = int(dtype)
            self.sqrt_mode = bool(sqrt_mode)

        def __call__(self, x, **kwargs):
            import torch

            s = float(np.float32(self.scale))
            y = x.to(torch.float32) + self.offset
            y = y * s
            if self.sqrt_mode:
                y = y * s
            if self.dtype == 1:
                y = y.to(torch.float16)
            else:
                y = y.to(torch.float32)
            return [y]

    third_party = {
        "torch": TorchImpl,
    }

    tolerance = {
        "float32": {"standard": "cross_check"},
        "float16": {"standard": "cross_check"},
    }
