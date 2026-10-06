# -----------------------------------------------------------------------------------------------------------
# coding=utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from typing import Tuple

import torch
from torch.library import impl

from cann_ops_nn.op_builder import OpBuilder, get_as_library

# Situ激活gate/up拆分因子：x最后一维为2*EPR，激活输出最后一维为EPR
SPLIT_FACTOR = 2
# MX量化块大小：每32个元素共享一个scale
MX_BLOCK_SIZE = 32
# mxscale最后一维交错因子：相邻两组的E8M0字节打包进同一对字节
SCALE_ALIGN_NUM = 2
# 整行kernel闭合域约束：EPR为256的倍数且不超过3072（UB整行缓冲不越界）
EPR_MULTIPLE = 256
EPR_MAX = 3072


class GroupedSituMxQuantOpBuilder(OpBuilder):
    """
    GroupedSituMxQuant 算子的构建器

    基于 aclnnGroupedSituMxQuant API 实现，融合稀疏 SiTU 激活（expert_tokens 决定
    有效行数）与 MXFP8(E4M3FN, group_size=32) 尾轴动态量化，输出 y(FP8_E4M3FN)
    与 mxscale(E8M0，交错布局)。
    """

    def __init__(self):
        super().__init__("grouped_situ_mx_quant")

    def sources(self):
        return [self.resolve_source("grouped_situ_mx_quant.cpp")]

    def schema(self):
        return (
            "grouped_situ_mx_quant("
            "Tensor x, "
            "Tensor expert_tokens, "
            "*, "
            "float beta=1.0, "
            "float alpha=1.0, "
            "bool high_precision=False"
            ") -> (Tensor y, Tensor mxscale)"
        )

    def register_meta(self):
        @impl(get_as_library(), self.name, "Meta")
        def grouped_situ_mx_quant_meta(
            x: torch.Tensor,
            expert_tokens: torch.Tensor,
            *,
            beta: float = 1.0,
            alpha: float = 1.0,
            high_precision: bool = False,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            torch._check(
                x.dim() >= 1,
                lambda: f"x must be at least 1-dimensional, but got {x.dim()}-d",
            )
            torch._check(
                x.dtype in (torch.float16, torch.bfloat16),
                lambda: f"x dtype must be float16 or bfloat16, but got {x.dtype}",
            )
            torch._check(
                expert_tokens.dtype == torch.int64,
                lambda: f"expert_tokens dtype must be int64, but got {expert_tokens.dtype}",
            )
            torch._check(
                x.shape[-1] % SPLIT_FACTOR == 0 and x.shape[-1] > 0,
                lambda: f"x last dim must be positive and even, but got {x.shape[-1]}",
            )
            epr = x.shape[-1] // SPLIT_FACTOR
            torch._check(
                epr % EPR_MULTIPLE == 0 and epr <= EPR_MAX,
                lambda: (
                    f"EPR (x last dim / 2 = {epr}) must be a multiple of {EPR_MULTIPLE} "
                    f"and not exceed {EPR_MAX}"
                ),
            )
            torch._check(
                beta > 0.0 and alpha > 0.0,
                lambda: f"beta and alpha must be greater than 0, but got beta={beta}, alpha={alpha}",
            )

            # 输出y：x最后一维减半（gate/up拆分后SiTU激活+MX量化）
            y_shape = list(x.shape)
            y_shape[-1] = epr

            # 输出mxscale：[.., ceil(ceil(EPR/32)/2), 2]（相邻两组交错打包）
            group_count = (epr + MX_BLOCK_SIZE - 1) // MX_BLOCK_SIZE
            scale_num = (group_count + SCALE_ALIGN_NUM - 1) // SCALE_ALIGN_NUM
            mxscale_shape = y_shape[:-1] + [scale_num, SCALE_ALIGN_NUM]

            y = torch.empty(y_shape, dtype=torch.float8_e4m3fn, device="meta")
            mxscale = torch.empty(
                mxscale_shape, dtype=torch.float8_e8m0fnu, device="meta"
            )
            return y, mxscale


builder = GroupedSituMxQuantOpBuilder()
builder._ensure_initialized()


@impl(get_as_library(), builder.name, "PrivateUse1")
def grouped_situ_mx_quant(
    x: torch.Tensor,
    expert_tokens: torch.Tensor,
    *,
    beta: float = 1.0,
    alpha: float = 1.0,
    high_precision: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    NPU 上的 GroupedSituMxQuant —— 稀疏 SiTU 激活 + MXFP8 尾轴动态量化融合

    对输入 x 的每行前半（gate）与后半（up）做稀疏 SiTU 激活（仅
    sum(expert_tokens) 钳位到总行数之前的有效行参与计算），再按 32 元素组
    做 MXFP8(e4m3fn) 动态量化。与两小算子链
    npu_situ_and_mul_sparse -> npu_dynamic_mx_quant(e4m3fn) 字节级一致。

    Args:
        x (torch.Tensor): 必选，输入Tensor。数据类型为 float16/bfloat16，
            shape 为 (..., 2*EPR)，最后一维为 gate/up 拼接（须为偶数）；
            要求 EPR=x.shape[-1]//2 为 256 的倍数且不超过 3072；
            必须是NPU上的Tensor，数据格式ND（不支持空Tensor）。
        expert_tokens (torch.Tensor): 必选，各expert的token数，dtype=int64，
            shape为[E]。
        beta (float, optional): SiTU激活gate分支的beta参数，必须大于0。默认1.0。
        alpha (float, optional): SiTU激活up分支的alpha参数，必须大于0。默认1.0。
        high_precision (bool, optional): 为False（默认）时激活结果按输入dtype
            round-to-input回写（与两小算子链位一致）；为True时保留fp32精度
            直至最终量化。默认False。

    Returns:
        Tuple[torch.Tensor, torch.Tensor]:
            - y (torch.Tensor): 量化结果，shape 为 x.shape[:-1]+[EPR]，
              dtype 为 float8_e4m3fn。
            - mxscale (torch.Tensor): MX量化的scale，dtype 为 float8_e8m0fnu，
              shape 为 x.shape[:-1]+[ceil(ceil(EPR/32)/2), 2]（交错布局）。
    """
    op_module = builder.load()
    return op_module.grouped_situ_mx_quant(
        x, expert_tokens, beta, alpha, high_precision
    )
