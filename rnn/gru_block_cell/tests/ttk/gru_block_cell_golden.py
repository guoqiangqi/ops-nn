#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You should not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""GruBlockCell TTK golden 插件（TestSpec）。

TF GRUBlockCell（reset_before 变体）单步 cell 的独立 fp64 golden：
  ru_bar = [x, h_prev] @ w_ru + b_ru;  r = sigmoid(ru_bar[:, :H]); u = sigmoid(ru_bar[:, H:])
  c      = tanh([x, h_prev*r] @ w_c + b_c)          # r 先乘 h_prev 再进候选 GEMM
  h      = u * (h_prev - c) + c
输出序 (r, u, c, h)，与算子 OpDef 输出序一致。
golden 纯 numpy fp64 计算（Kernel/GEIR 模式传入 numpy.ndarray），不依赖被测 kernel。
"""

import numpy

__spec__ = {"gru_block_cell": "GruBlockCellTestSpec"}


class GruBlockCellTestSpec:
    def golden(x, hPrev, wRu, wC, bRu, bC, **kwargs):
        x = numpy.asarray(x, dtype=numpy.float64)
        h = numpy.asarray(hPrev, dtype=numpy.float64)
        w_ru = numpy.asarray(wRu, dtype=numpy.float64)
        w_c = numpy.asarray(wC, dtype=numpy.float64)
        b_ru = numpy.asarray(bRu, dtype=numpy.float64)
        b_c = numpy.asarray(bC, dtype=numpy.float64)

        hidden = h.shape[1]
        xh = numpy.concatenate([x, h], axis=1)
        ru_bar = xh @ w_ru + b_ru[numpy.newaxis, :]
        r = 1.0 / (1.0 + numpy.exp(-ru_bar[:, :hidden]))
        u = 1.0 / (1.0 + numpy.exp(-ru_bar[:, hidden:]))
        c_bar = numpy.concatenate([x, h * r], axis=1) @ w_c + b_c[numpy.newaxis, :]
        c = numpy.tanh(c_bar)
        h_new = u * (h - c) + c
        return [
            r.astype(numpy.float32),
            u.astype(numpy.float32),
            c.astype(numpy.float32),
            h_new.astype(numpy.float32),
        ]

    # 计算类浮点输出；cross_check 需远程 XPU（本环境无），按生态开源默认 mix_tolerance
    tolerance = {"float32": {"standard": "mix_tolerance"}}
