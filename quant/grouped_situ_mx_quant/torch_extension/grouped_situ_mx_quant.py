# -----------------------------------------------------------------------------------------------------------
# coding=utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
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

# Situ激活gate/up拆分因子：x最后一维为2H，激活输出最后一维为H（gate=前半，recipes 固定方向）
SPLIT_FACTOR = 2
# MX量化块大小：每32个元素共享一个scale
MX_BLOCK_SIZE = 32
# mxscale最后一维对齐数：每(align_num * block_size)=64个元素共享一组scale
SCALE_ALIGN_NUM = 2
# 整行chunk上限（EPR），与 tiling/aclnn 的 fail-fast 约束一致
MAX_EPR = 3072


class GroupedSituMxQuantOpBuilder(OpBuilder):
    """
    GroupedSituMxQuant 算子的构建器

    基于 aclnnGroupedSituMxQuant API 实现（独立移植自 cann-recipes-infer
    GroupedSituMxQuant，非合并版）。稀疏 SiTU 门控激活 + MXFP8(e4m3fn,
    group_size=32) 尾轴动态量化融合，面向 MoE 分组场景：
    expert_tokens 逐元素累加得到有效行数 validRows，仅处理前 validRows 行，
    padding 行不写出。与 npu_situ_and_mul_sparse -> npu_dynamic_mx_quant
    (dst=e4m3fn) 串联逐位一致（有效行内）。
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
                x.shape[-1] > 0 and x.shape[-1] % SPLIT_FACTOR == 0,
                lambda: f"x last dim must be positive and even, but got {x.shape[-1]}",
            )
            epr = x.shape[-1] // SPLIT_FACTOR
            torch._check(
                epr <= MAX_EPR,
                lambda: f"EPR (x last dim / 2) must not exceed {MAX_EPR}, but got {epr}",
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
                expert_tokens.numel() > 0,
                lambda: "expert_tokens must be non-empty",
            )
            torch._check(
                beta > 0.0,
                lambda: f"beta must be greater than 0, but got {beta}",
            )
            torch._check(
                alpha > 0.0,
                lambda: f"alpha must be greater than 0, but got {alpha}",
            )

            y_shape = list(x.shape)
            y_shape[-1] = epr
            scale_group_size = SCALE_ALIGN_NUM * MX_BLOCK_SIZE
            scale_num = (epr + scale_group_size - 1) // scale_group_size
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
    NPU 上的 GroupedSituMxQuant —— 稀疏 SiTU 激活 + MXFP8 量化融合算子
    （独立移植自 cann-recipes-infer，非合并版）

    对输入 x 先做 SiTU 激活（gate=前半、up=后半；gate 支路
    beta*tanh(g/beta)*sigmoid(g)，up 支路 alpha*tanh(u/alpha)），
    再按 MX 算法做 FP8(E4M3FN, group=32) 动态量化，返回量化结果 y 与
    E8M0 格式的 scale 张量 mxscale。仅处理 sum(expert_tokens) 覆盖的
    有效行（超出部分为 padding，不写出）。

    Args:
        x (torch.Tensor): 必选，输入Tensor。数据类型为 float16/bfloat16，
            shape 为 (..., 2H)，最后一维必须为正偶数，EPR=H 不可超过 3072；
            必须是NPU上的Tensor，数据格式ND（空Tensor输出为空）。
        expert_tokens (torch.Tensor): 必选，int64 Tensor，非空，第 i 个元素为
            专家 i 分到的 token 行数；kernel 逐元素累加得到有效行数，并按
            min(sum, totalRows) 钳制。
        beta (float, optional): SiTU 激活 gate 支路的 beta 参数，必须大于0。默认1.0。
        alpha (float, optional): SiTU 激活 up 支路参数（up = alpha*tanh(up/alpha)），
            必须大于0。默认1.0。
        high_precision (bool, optional): 激活 round-trip 高精度开关：
            False 时激活两支路先舍入到输入 dtype 再相乘（与
            npu_situ_and_mul_sparse 一致）；True 时保留 fp32 中间结果。默认False。

    Returns:
        Tuple[torch.Tensor, torch.Tensor]:
            - y (torch.Tensor): 量化结果，shape 为 x.shape[:-1]+[H]，dtype 为 FLOAT8_E4M3FN。
            - mxscale (torch.Tensor): MX量化的scale，dtype 为 FLOAT8_E8M0，
              shape 为 x.shape[:-1]+[ceil(ceil(H/32)/2), 2]。
    """
    op_module = builder.load()
    return op_module.grouped_situ_mx_quant(
        x, expert_tokens, beta, alpha, high_precision
    )
