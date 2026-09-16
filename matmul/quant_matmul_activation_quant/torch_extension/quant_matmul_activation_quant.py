# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

from typing import Optional, Tuple, List
import torch
from torch.library import impl
from cann_ops_nn.op_builder import OpBuilder, get_as_library

DTYPE_FLOAT4_E2M1 = 296
DTYPE_FLOAT8_E5M2 = 291
DTYPE_FLOAT8_E4M3FN = 292
DTYPE_FLOAT8_E8M0 = 293
FP4_IN_INT8 = 2
SWIGLU_N_ALIGN = 64


def _normalize_dtype(value):
    # ScalarType values accepted by GetAclDataType in aclnn_common.h.
    return {23: DTYPE_FLOAT8_E5M2, 24: DTYPE_FLOAT8_E4M3FN, 44: DTYPE_FLOAT8_E8M0}.get(
        value, value
    )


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


def _is_transpose_mx_scale(tensor: torch.Tensor) -> bool:
    # The final axis stores the two E8M0 scales; the matrix axes are -3 and -2.
    sizes = tensor.shape
    strides = tensor.stride()
    if sizes[-3] == 1 and sizes[-2] == 1:
        return False
    if strides[-1] != 1 or strides[-3] != 2 or strides[-2] != 2 * sizes[-3]:
        return False
    batch_stride = 2 * sizes[-3] * sizes[-2]
    for batch_dim in range(tensor.dim() - 4, -1, -1):
        if strides[batch_dim] != batch_stride:
            return False
        batch_stride *= sizes[batch_dim]
    return True


def _validate_inputs(
    x1,
    x2,
    x1_scale,
    x2_scale,
    bias,
    output_dtype,
    x1_dtype,
    x2_dtype,
    x1scale_dtype,
    x2scale_dtype,
    group_sizes,
    activation_type,
    quant_mode,
    round_mode,
    scale_alg,
    dst_type_max,
):
    torch._check(
        2 <= x1.dim() <= 6 and 2 <= x2.dim() <= 6,
        lambda: "x1 and x2 must have between 2 and 6 dimensions",
    )
    torch._check(
        x1_scale is not None, lambda: "x1_scale is required for MX quantization"
    )
    torch._check(
        activation_type in ("gelu_tanh", "gelu_erf", "swiglu"),
        lambda: "unsupported activation_type",
    )
    torch._check(quant_mode == "mx", lambda: "quant_mode must be mx")
    torch._check(
        group_sizes is None or list(group_sizes) in ([], [0, 0, 0], [1, 1, 32]),
        lambda: "group_sizes must be [1, 1, 32] or the default",
    )
    dtype_map = {
        DTYPE_FLOAT8_E4M3FN: torch.float8_e4m3fn,
        DTYPE_FLOAT8_E5M2: torch.float8_e5m2,
        DTYPE_FLOAT4_E2M1: torch.uint8,
    }
    dtype1 = (
        dtype_map.get(x1_dtype, x1.dtype)
        if x1_dtype is None or x1_dtype in dtype_map
        else None
    )
    dtype2 = (
        dtype_map.get(x2_dtype, x2.dtype)
        if x2_dtype is None or x2_dtype in dtype_map
        else None
    )
    is_fp4 = x1_dtype == DTYPE_FLOAT4_E2M1 and x2_dtype == DTYPE_FLOAT4_E2M1
    fp8_types = (torch.float8_e4m3fn, torch.float8_e5m2)
    torch._check(
        is_fp4 or (dtype1 in fp8_types and dtype2 in fp8_types),
        lambda: "x1 and x2 must both be FP8 or both FLOAT4_E2M1",
    )
    if activation_type == "swiglu":
        torch._check(not is_fp4, lambda: "swiglu only supports MXFP8")
        torch._check(
            not _is_transpose_last_two_dims(x1),
            lambda: "swiglu requires a non-transposed x1",
        )
    effective_output_dtype = output_dtype if output_dtype is not None else x1_dtype
    output_type = (
        dtype_map.get(effective_output_dtype, dtype1)
        if effective_output_dtype is None
        else dtype_map.get(effective_output_dtype)
    )
    torch._check(
        output_type == torch.uint8 if is_fp4 else output_type in fp8_types,
        lambda: "output_dtype must match the input FP8 or FP4 family",
    )
    torch._check(
        output_type == dtype1,
        lambda: "output_dtype must match the logical dtype of x1",
    )
    torch._check(
        round_mode in ("rint", "floor", "round") if is_fp4 else round_mode == "rint",
        lambda: "FP8 requires round_mode=rint; FP4 supports rint/floor/round",
    )
    algorithm = 0 if scale_alg is None else scale_alg
    torch._check(
        algorithm in ((0, 2) if is_fp4 else (0, 1)), lambda: "unsupported scale_alg"
    )
    if algorithm == 2:
        torch._check(
            dst_type_max == 0 or 6 <= dst_type_max <= 12,
            lambda: "dst_type_max must be 0 or in [6, 12] for scale_alg=2",
        )
    torch._check(
        x1scale_dtype in (None, DTYPE_FLOAT8_E8M0)
        and x2scale_dtype in (None, DTYPE_FLOAT8_E8M0),
        lambda: "MX scales must use FLOAT8_E8M0",
    )
    torch._check(
        (x1scale_dtype is not None or x1_scale.dtype == torch.float8_e8m0fnu)
        and (x2scale_dtype is not None or x2_scale.dtype == torch.float8_e8m0fnu),
        lambda: "MX scales must use FLOAT8_E8M0",
    )
    for tensor in (x1, x2):
        elements = FP4_IN_INT8 if is_fp4 else 1
        for dim in tensor.shape:
            torch._check(dim > 0, lambda: "zero-sized dimensions are unsupported")
            torch._check(
                dim <= 0xFFFFFFFF,
                lambda: "input dimensions must fit uint32 tiling fields",
            )
            elements *= dim
        torch._check(
            elements <= 0x7FFFFFFFFFFFFFFF,
            lambda: "input element count exceeds the address range",
        )
    m, k1 = x1.shape[-2:]
    k2, n = x2.shape[-2:]
    if is_fp4:
        if _is_transpose_last_two_dims(x1):
            m *= FP4_IN_INT8
        else:
            k1 *= FP4_IN_INT8
        if _is_transpose_last_two_dims(x2):
            k2 *= FP4_IN_INT8
        else:
            n *= FP4_IN_INT8
    torch._check(k1 == k2, lambda: "the K dimensions of x1 and x2 must match")
    for dim in (m, k1, n):
        torch._check(
            dim <= 0xFFFFFFFF,
            lambda: "logical matrix dimensions must fit uint32 tiling fields",
        )
    expected_scales = (
        list(x1.shape[:-2]) + [m, (k1 + 63) // 64, 2],
        list(x2.shape[:-2]) + [(k2 + 63) // 64, n, 2],
    )
    for scale, expected in zip((x1_scale, x2_scale), expected_scales):
        torch._check(
            scale.dim() == len(expected),
            lambda: "MX scale rank must equal its input rank plus one",
        )
        for actual_dim, expected_dim in zip(scale.shape, expected):
            torch._check(
                actual_dim == expected_dim,
                lambda: "MX scale shape does not match its input",
            )
    for name, matrix, scale in (
        ("x1", x1, x1_scale),
        ("x2", x2, x2_scale),
    ):
        if scale.shape[-3] != 1 or scale.shape[-2] != 1:
            torch._check(
                _is_transpose_last_two_dims(matrix) == _is_transpose_mx_scale(scale),
                lambda name=name: f"{name} and {name}_scale must have the same transpose layout",
            )
    batch = list(torch.broadcast_shapes(x1.shape[:-2], x2.shape[:-2]))
    batch_count = 1
    for dim in batch:
        batch_count *= dim
    torch._check(
        batch_count <= 0xFFFFFFFF,
        lambda: "broadcast batch count exceeds the uint32 tiling range",
    )
    torch._check(
        batch_count * m * n <= 0x7FFFFFFFFFFFFFFF // 4,
        lambda: "matmul output size exceeds the address range",
    )
    if activation_type == "swiglu":
        torch._check(n > 0, lambda: "swiglu requires positive pre-activation N")
        torch._check(
            n % SWIGLU_N_ALIGN == 0,
            lambda: "swiglu requires pre-activation N divisible by 64",
        )
    if bias is not None:
        torch._check(bias.dtype == torch.float32, lambda: "bias must be FP32")
        torch._check(
            bias.dim() == 1 or (len(batch) == 1 and bias.dim() == 3),
            lambda: "bias must be [N], or [B, 1, N] for a 3D output",
        )
        torch._check(
            bias.shape[-1] == n, lambda: "bias width must equal pre-activation N"
        )
        if bias.dim() == 3:
            torch._check(
                bias.shape[0] == batch[0] and bias.shape[1] == 1,
                lambda: "bias must match the output batch and have one row",
            )


class QuantMatmulActivationQuantOpBuilder(OpBuilder):
    """
    QuantMatmulActivationQuant 算子的构建器
    基于 aclnnQuantMatmulActivationQuant API 实现，融合量化矩阵乘法、激活函数与输出量化。
    """

    def __init__(self):
        super().__init__("quant_matmul_activation_quant")

    def sources(self) -> list:
        return [self.resolve_source("quant_matmul_activation_quant.cpp")]

    def schema(self) -> str:
        return (
            "quant_matmul_activation_quant("
            "Tensor x1, Tensor x2, Tensor x2_scale, *, Tensor? x1_scale=None, Tensor? bias=None, "
            "int? output_dtype=None, int? x1_dtype=None, int? x2_dtype=None, int? x1scale_dtype=None, int? x2scale_dtype=None, "
            'int[]? group_sizes=None, str activation_type="gelu_tanh", str quant_mode="mx", '
            'str round_mode="rint", int? scale_alg=0, float dst_type_max=0.0)'
            " -> (Tensor, Tensor)"
        )

    def register_meta(self):
        @impl(get_as_library(), self.name, "Meta")
        def quant_matmul_activation_quant_meta(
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
            activation_type: str = "gelu_tanh",
            quant_mode: str = "mx",
            round_mode: str = "rint",
            scale_alg: Optional[int] = 0,
            dst_type_max: float = 0.0,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            output_dtype, x1_dtype, x2_dtype, x1scale_dtype, x2scale_dtype = map(
                _normalize_dtype,
                (output_dtype, x1_dtype, x2_dtype, x1scale_dtype, x2scale_dtype),
            )
            _validate_inputs(
                x1,
                x2,
                x1_scale,
                x2_scale,
                bias,
                output_dtype,
                x1_dtype,
                x2_dtype,
                x1scale_dtype,
                x2scale_dtype,
                group_sizes,
                activation_type,
                quant_mode,
                round_mode,
                scale_alg,
                dst_type_max,
            )
            x1_dim_num = x1.dim()
            x2_dim_num = x2.dim()

            x1_a = x1.size(x1_dim_num - 2)
            x2_b = x2.size(x2_dim_num - 1)

            x1_dtype_val = x1_dtype if x1_dtype is not None else 0
            x2_dtype_val = x2_dtype if x2_dtype is not None else 0
            isMXFP4 = (
                x1_dtype_val == DTYPE_FLOAT4_E2M1 and x2_dtype_val == DTYPE_FLOAT4_E2M1
            )

            if isMXFP4:
                trans_x1 = _is_transpose_last_two_dims(x1)
                trans_x2 = _is_transpose_last_two_dims(x2)
                m = x1_a if not trans_x1 else x1_a * FP4_IN_INT8
                n = x2_b if trans_x2 else x2_b * FP4_IN_INT8
            else:
                m = x1_a
                n = x2_b

            # 计算 output_size (广播 batch dims + M + N)
            x1_batch = list(x1.shape[:-2])
            x2_batch = list(x2.shape[:-2])
            batch_size = list(torch.broadcast_shapes(x1_batch, x2_batch))
            if activation_type == "swiglu":
                torch._check(n > 0, lambda: "swiglu requires positive pre-activation N")
                torch._check(
                    n % SWIGLU_N_ALIGN == 0,
                    lambda: "swiglu requires pre-activation N divisible by 64",
                )
                n //= 2
            output_size = batch_size + [m, n]

            # 3. 计算 scale_size (包含分块与对齐逻辑)
            scale_size = list(output_size)
            axis_change = len(output_size) - 1

            ALIGN_NUM = 2
            BLOCK_SIZE = 32

            # 等价于 C++ 的 op_infer::CeilDiv(a, b) -> (a + b - 1) // b
            dim_size = (scale_size[axis_change] + BLOCK_SIZE - 1) // BLOCK_SIZE
            dim_size = (dim_size + ALIGN_NUM - 1) // ALIGN_NUM

            scale_size[axis_change] = dim_size
            scale_size.append(ALIGN_NUM)

            # 4. 判断特殊输出类型 (FLOAT4)
            output_dtype_val = output_dtype if output_dtype is not None else x1_dtype
            special_output_type = output_dtype_val == DTYPE_FLOAT4_E2M1

            # 5. 分配 output tensor
            if special_output_type:
                last_dim_val = output_size[-1]
                torch._check(
                    last_dim_val % 2 == 0,
                    lambda: "The last dim output shape must be divisible by 2 if "
                    "output dtype is FLOAT4_E2M1",
                )
                output_size[-1] = last_dim_val // 2
                y = torch.empty(output_size, dtype=torch.uint8, device="meta")
            elif output_dtype_val is not None:
                if output_dtype_val == DTYPE_FLOAT8_E5M2:
                    y = torch.empty(output_size, dtype=torch.float8_e5m2, device="meta")
                elif output_dtype_val == DTYPE_FLOAT8_E4M3FN:
                    y = torch.empty(
                        output_size, dtype=torch.float8_e4m3fn, device="meta"
                    )
                else:
                    torch._check(
                        False,
                        lambda: "unsupport output_dtype, only support output_dtype "
                        "FLOAT8_E5M2, FLOAT8_E4M3FN or FLOAT4_E2M1",
                    )
                    y = torch.empty(output_size, dtype=x1.dtype, device="meta")
            else:
                y = torch.empty(output_size, dtype=x1.dtype, device="meta")

            # 6. 分配 scale tensor
            scale = torch.empty(scale_size, dtype=torch.float8_e8m0fnu, device="meta")

            return y, scale


# 实例化 Builder 并加载 C++ 扩展模块
quant_matmul_activation_quant_builder = QuantMatmulActivationQuantOpBuilder()
quant_matmul_activation_quant_builder._ensure_initialized()


# 注册 NPU (PrivateUse1) 后端的具体实现
@impl(get_as_library(), quant_matmul_activation_quant_builder.name, "PrivateUse1")
def quant_matmul_activation_quant(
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
    activation_type: str = "gelu_tanh",
    quant_mode: str = "mx",
    round_mode: str = "rint",
    scale_alg: Optional[int] = 0,
    dst_type_max: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    NPU 上的 QuantMatmulActivationQuant — 融合量化矩阵乘法、激活函数与输出量化
    """
    output_dtype, x1_dtype, x2_dtype, x1scale_dtype, x2scale_dtype = map(
        _normalize_dtype,
        (output_dtype, x1_dtype, x2_dtype, x1scale_dtype, x2scale_dtype),
    )
    _validate_inputs(
        x1,
        x2,
        x1_scale,
        x2_scale,
        bias,
        output_dtype,
        x1_dtype,
        x2_dtype,
        x1scale_dtype,
        x2scale_dtype,
        group_sizes,
        activation_type,
        quant_mode,
        round_mode,
        scale_alg,
        dst_type_max,
    )
    op_module_matmul = quant_matmul_activation_quant_builder.load()
    return op_module_matmul.quant_matmul_activation_quant(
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
        activation_type,
        quant_mode,
        round_mode,
        scale_alg,
        dst_type_max,
    )
