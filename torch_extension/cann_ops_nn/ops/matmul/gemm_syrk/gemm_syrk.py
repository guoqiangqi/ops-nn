# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


import torch
from torch.library import impl

from cann_ops_nn.op_builder import OpBuilder, get_as_library


class GemmSyrkOpBuilder(OpBuilder):
    """
    GemmSyrk 算子构建器

    基于 aclnnGemmSyrk API 实现对称秩k更新：C = alpha * (A @ A^T) + beta * C，
    原地更新对称矩阵 C（返回的 tensor 即输入 c 本身）。transpose_x 为 True 时
    a 以转置的 (k, m) 布局存储，计算 C = alpha * (A^T @ A) + beta * C。
    """

    def __init__(self):
        super().__init__("gemm_syrk")

    def sources(self) -> list:
        return [self.resolve_source("gemm_syrk.cpp")]

    def schema(self) -> str:
        return (
            "gemm_syrk("
            "Tensor a, "
            "Tensor c, "
            "Scalar? alpha=None, "
            "Scalar? beta=None, "
            "bool transpose_x=False, "
            'str fill_mode="full"'
            ") -> Tensor"
        )

    def register_meta(self):
        @impl(get_as_library(), self.name, "Meta")
        def gemm_syrk_meta(
            a: torch.Tensor,
            c: torch.Tensor,
            alpha=None,
            beta=None,
            transpose_x: bool = False,
            fill_mode: str = "full",
        ) -> torch.Tensor:
            torch._check(
                a.dim() >= 2 and a.dim() <= 3,
                lambda: f"a must be 2-3 dimensional, but got {a.dim()}-d",
            )
            torch._check(
                a.dim() == c.dim(),
                lambda: f"a and c must have the same number of dimensions, "
                f"but got {a.dim()}-d vs {c.dim()}-d",
            )
            torch._check(
                a.dtype in (torch.float16, torch.bfloat16),
                lambda: f"a dtype must be float16 or bfloat16, but got {a.dtype}",
            )
            torch._check(
                c.dtype == a.dtype,
                lambda: f"c dtype must match a dtype, but got {c.dtype} vs {a.dtype}",
            )
            m = a.shape[-1] if transpose_x else a.shape[-2]
            torch._check(
                c.shape[-1] == m and c.shape[-2] == m,
                lambda: f"c must be the square matrix [..., {m}, {m}], but got {tuple(c.shape)}",
            )
            for i in range(a.dim() - 2):
                torch._check(
                    a.shape[i] == c.shape[i],
                    lambda: f"the batch-axis of a and c must be the same, "
                    f"but got {tuple(a.shape)} vs {tuple(c.shape)}",
                )
            torch._check(
                fill_mode == "full",
                lambda: f'fill_mode only supports "full" currently, but got "{fill_mode}"',
            )
            # The computation is in-place on c: the output is c itself
            # (same shape, same dtype).
            return c


gemm_syrk_builder = GemmSyrkOpBuilder()
gemm_syrk_builder._ensure_initialized()


@impl(get_as_library(), gemm_syrk_builder.name, "PrivateUse1")
def gemm_syrk(
    a: torch.Tensor,
    c: torch.Tensor,
    alpha=None,
    beta=None,
    transpose_x: bool = False,
    fill_mode: str = "full",
) -> torch.Tensor:
    """
    NPU GemmSyrk — 对称秩k更新（原地）

    C = alpha * (A @ A^T) + beta * C，结果原地写回 c 并返回 c 本身。
    transpose_x=True 时 a 为转置的 (k, m) 存储，计算
    C = alpha * (A^T @ A) + beta * C。k 轴为 0 时接口自动路由为
    逐元素 C = beta * C。fill_mode 当前仅支持 "full"。
    """
    op_module = gemm_syrk_builder.load()
    return op_module.gemm_syrk(a, c, alpha, beta, transpose_x, fill_mode)
