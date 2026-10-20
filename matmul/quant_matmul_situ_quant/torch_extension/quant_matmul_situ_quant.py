# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from typing import Optional, Tuple, List
import torch
from torch.library import impl
from cann_ops_nn.op_builder import OpBuilder, get_as_library

DTYPE_FLOAT4_E2M1 = 296
DTYPE_FLOAT8_E5M2 = 291
DTYPE_FLOAT8_E4M3FN = 292
FP4_IN_INT8 = 2

ALIGN_NUM = 2
MX_BLOCK_SIZE = 32
SITU_TYPE = "situ"
QUANT_MODE = "mx"
ROUND_MODE = "rint"
DEFAULT_BETA = 1.0
DEFAULT_LINEAR_BETA = 0.0
DEFAULT_SCALE_ALG = 0
DEFAULT_DST_TYPE_MAX = 0.0


# FP4 is physically packed in uint8, so Meta must account for which logical
# axis is packed when it computes the output shape.  FP8 transpose handling is
# intentionally left to ACLNN, which reads the input strides.
def _is_transpose_last_two_dims(tensor: torch.Tensor) -> bool:
    if tensor.dim() < 2 or tensor.dim() > 6:
        return False
    dim1 = tensor.dim() - 1
    dim2 = tensor.dim() - 2
    strides = tensor.stride()
    sizes = tensor.size()
    if strides[dim2] == 1 and strides[dim1] == sizes[dim2]:
        tmp_nxd = sizes[dim1] * sizes[dim2]
        for batch_dim in range(tensor.dim() - 3, -1, -1):
            if strides[batch_dim] != tmp_nxd:
                return False
            tmp_nxd *= sizes[batch_dim]
        if sizes[dim1] == 1 and sizes[dim2] == 1:
            return False
        return True
    return False

def _get_output_mn(x1: torch.Tensor, x2: torch.Tensor, is_mx_fp4: bool) -> Tuple[int, int]:
    """与 infershape 保持一致：M 取自 x1 倒数第二维，x2 逻辑内维为全宽 2N，输出逻辑 N 取其一半。

    x1/x2 均为 FLOAT4_E2M1 时输入按打包字节存储（两元素/字节），传入 aclnn 的 TensorWrapper
    会对尾维 ×FP4_IN_INT8 还原逻辑维。故这里同样先做物理→逻辑还原再融合折算：
      - M（x1 倒数第二维，非打包维）phys == logical，无需折算；
      - x2 尾维为打包维，fp4 时 phys = logical/2，需 ×FP4_IN_INT8 还原逻辑融合宽度。
    fp4 下逻辑融合宽度需为 4 的倍数（保证逻辑 N 为偶数，供输出再打包）；fp8 保持原 %2 校验。
    """
    x1_dim_num = x1.dim()
    x2_dim_num = x2.dim()
    x1_a = x1.size(x1_dim_num - 2)
    x2_b = x2.size(x2_dim_num - 1)

    if is_mx_fp4:
        trans_x1 = _is_transpose_last_two_dims(x1)
        trans_x2 = _is_transpose_last_two_dims(x2)
        m = x1_a if not trans_x1 else x1_a * FP4_IN_INT8
        n = x2_b if trans_x2 else x2_b * FP4_IN_INT8
        if trans_x2:
            torch._check(
                n % 2 == 0,
                lambda: "fused x2 logical inner dim must be divisible by 2 when "
                f"inputs are FLOAT4_E2M1, but got {n}",
            )
        else:
            torch._check(
                n % 4 == 0,
                lambda: "fused x2 logical inner dim must be divisible by 4 when "
                f"inputs are FLOAT4_E2M1, but got {n}",
            )
    else:
        m = x1_a
        n = x2_b
        torch._check(
            n % 2 == 0,
            lambda: f"fused x2 inner dim must be even, but got {n}",
        )
    return m, n // 2


class QuantMatmulSituQuantOpBuilder(OpBuilder):
    """
    QuantMatmulSituQuant 算子的构建器
    基于 aclnnQuantMatmulSituQuant API 实现，融合量化矩阵乘法、SiTU 激活与输出量化。
    x2 为融合权重 [k, 2n]，左半 gate / 右半 up（由 activate_left 决定左右顺序），
    输出为单支路 [m, n]，n = x2 内维的一半。
    """

    def __init__(self):
        super().__init__("quant_matmul_situ_quant")

    def sources(self) -> list:
        return [self.resolve_source("quant_matmul_situ_quant.cpp")]

    def schema(self) -> str:
        return (
            "quant_matmul_situ_quant("
            "Tensor x1, Tensor x2, Tensor x2_scale, *, Tensor? x1_scale=None, Tensor? bias=None, "
            "int? output_dtype=None, int? x1_dtype=None, int? x2_dtype=None, "
            "int? x1scale_dtype=None, int? x2scale_dtype=None, "
            'int[]? group_sizes=None, str situ_type="situ", bool activate_left=True, '
            'float beta=1.0, float linear_beta=0.0, str quant_mode="mx", str round_mode="rint", '
            "int? scale_alg=0, float dst_type_max=0.0)"
            " -> (Tensor, Tensor)"
        )

    def register_meta(self):
        @impl(get_as_library(), self.name, "Meta")
        def quant_matmul_situ_quant_meta(
            x1: torch.Tensor,
            x2: torch.Tensor,
            x2_scale: torch.Tensor,
            *,
            x1_scale: Optional[torch.Tensor] = None,
            bias: Optional[torch.Tensor] = None,
            output_dtype: Optional[int] = None,
            x1_dtype: Optional[int] = None,
            x2_dtype: Optional[int] = None,
            x1scale_dtype: Optional[int] = None,
            x2scale_dtype: Optional[int] = None,
            group_sizes: Optional[List[int]] = None,
            situ_type: str = SITU_TYPE,
            activate_left: bool = True,
            beta: float = DEFAULT_BETA,
            linear_beta: float = DEFAULT_LINEAR_BETA,
            quant_mode: str = QUANT_MODE,
            round_mode: str = ROUND_MODE,
            scale_alg: Optional[int] = DEFAULT_SCALE_ALG,
            dst_type_max: float = DEFAULT_DST_TYPE_MAX,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            x1_dtype_val = x1_dtype if x1_dtype is not None else 0
            x2_dtype_val = x2_dtype if x2_dtype is not None else 0
            is_mx_fp4 = (
                x1_dtype_val == DTYPE_FLOAT4_E2M1 and x2_dtype_val == DTYPE_FLOAT4_E2M1
            )
            m, n = _get_output_mn(x1, x2, is_mx_fp4)

            # batch 维广播
            x1_batch = list(x1.shape[:-2])
            x2_batch = list(x2.shape[:-2])
            batch_size = list(torch.broadcast_shapes(x1_batch, x2_batch))
            output_size = batch_size + [m, n]

            # scale 形状：最后一维按 MX block 32 切分后再按 2 对齐，尾部补 ALIGN_NUM
            scale_size = list(output_size)
            axis_change = len(output_size) - 1
            dim_size = (scale_size[axis_change] + MX_BLOCK_SIZE - 1) // MX_BLOCK_SIZE
            dim_size = (dim_size + ALIGN_NUM - 1) // ALIGN_NUM
            scale_size[axis_change] = dim_size
            scale_size.append(ALIGN_NUM)

            # 输出 dtype：缺省跟随 x1；fp4 输出按 uint8 打包（两元素/字节），逻辑尾维再 /2
            y_dtype = x1.dtype
            if output_dtype is not None:
                if output_dtype == DTYPE_FLOAT8_E5M2:
                    y_dtype = torch.float8_e5m2
                elif output_dtype == DTYPE_FLOAT8_E4M3FN:
                    y_dtype = torch.float8_e4m3fn
                elif output_dtype == DTYPE_FLOAT4_E2M1:
                    # scale_size 已按逻辑 N 计算，此处仅调整 y 的物理存储
                    torch._check(
                        output_size[-1] % 2 == 0,
                        lambda: "The last dim output shape must be divisible by 2 if "
                        "output dtype is FLOAT4_E2M1",
                    )
                    output_size[-1] = output_size[-1] // 2
                    y_dtype = torch.uint8
                else:
                    torch._check(
                        False,
                        lambda: "unsupport output_dtype, only support output_dtype "
                        "FLOAT8_E5M2, FLOAT8_E4M3FN or FLOAT4_E2M1",
                    )
            y = torch.empty(output_size, dtype=y_dtype, device="meta")

            scale = torch.empty(scale_size, dtype=torch.float8_e8m0fnu, device="meta")

            return y, scale


# 实例化 Builder 并加载 C++ 扩展模块
quant_matmul_situ_quant_builder = QuantMatmulSituQuantOpBuilder()
quant_matmul_situ_quant_builder._ensure_initialized()


# 注册 NPU (PrivateUse1) 后端的具体实现
@impl(get_as_library(), quant_matmul_situ_quant_builder.name, "PrivateUse1")
def quant_matmul_situ_quant(
    x1: torch.Tensor,
    x2: torch.Tensor,
    x2_scale: torch.Tensor,
    *,
    x1_scale: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    output_dtype: Optional[int] = None,
    x1_dtype: Optional[int] = None,
    x2_dtype: Optional[int] = None,
    x1scale_dtype: Optional[int] = None,
    x2scale_dtype: Optional[int] = None,
    group_sizes: Optional[List[int]] = None,
    situ_type: str = SITU_TYPE,
    activate_left: bool = True,
    beta: float = DEFAULT_BETA,
    linear_beta: float = DEFAULT_LINEAR_BETA,
    quant_mode: str = QUANT_MODE,
    round_mode: str = ROUND_MODE,
    scale_alg: Optional[int] = DEFAULT_SCALE_ALG,
    dst_type_max: float = DEFAULT_DST_TYPE_MAX,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    NPU 上的 QuantMatmulSituQuant — 融合量化矩阵乘法、SiTU 激活与输出量化
    """
    op_module_matmul = quant_matmul_situ_quant_builder.load()
    return op_module_matmul.quant_matmul_situ_quant(
        x1,
        x2,
        x2_scale,
        x1_scale,
        bias,
        output_dtype,
        x1_dtype,
        x2_dtype,
        x1scale_dtype,
        x2scale_dtype,
        group_sizes,
        situ_type,
        activate_left,
        beta,
        linear_beta,
        quant_mode,
        round_mode,
        scale_alg,
        dst_type_max,
    )
