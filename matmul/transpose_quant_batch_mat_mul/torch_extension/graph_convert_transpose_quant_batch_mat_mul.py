# -*- coding: utf-8 -*-
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# GE Converter for TransposeQuantBatchMatMul (TorchAir 图模式)
#
# 三种量化模式共用同一个 GE 算子：
# - MX（MXFP8 / MXFP4）：x1/x2 为 float8_e4m3fn，或 uint8 存储并分别通过 x1_dtype/x2_dtype
#   指定为 torch_npu.float4_e2m1fn_x2；x1_scale/x2_scale 为 float8_e8m0fnu；
# - FP8（K-C）：x1/x2 为 float8_e4m3fn / float8_e5m2（可任意组合），x1_scale/x2_scale 为 float32；
# - HIFP8：x1/x2 为 uint8 存储并通过 x1_dtype/x2_dtype 指定为 torch_npu.hifloat8，
#   x2_scale 为 uint64（int64 按位重解释）。
# 模式在转换时按输入/scale 的数据类型分派，因此 MXFP8 与 MXFP4 可以在同一个图里同时使用。

try:
    from typing import List, Optional

    import torch
    from torchair._ge_concrete_graph import ge_apis as ge
    from torchair._ge_concrete_graph.compat_ir import IrDef, ge_op
    from torchair._ge_concrete_graph.fx2ge_converter import (
        register_fx_node_ge_converter,
    )
    from torchair.ge import attr
    from torchair.ge._ge_graph import (
        DataType,
        Tensor,
        TensorSpec,
        _ge_dtype_to_ge_proto_dtype,
        torch_dtype_value_to_ge_type,
    )

    _TORCHAIR_AVAILABLE = True
except ImportError:
    _TORCHAIR_AVAILABLE = False


if _TORCHAIR_AVAILABLE:
    _GROUP_DIM = 3
    _GROUP_VALUE_MAX = 65535
    _GROUP_M_SHIFT = 32
    _GROUP_N_SHIFT = 16
    _GROUP_K_SHIFT = 0
    _MX_GROUP_K = 32

    # attr dtype (raw ACL code) -> GE output dtype
    _OUTPUT_DTYPE_MAP = {
        1: DataType.DT_FLOAT16,
        27: DataType.DT_BF16,
        34: DataType.DT_HIFLOAT8,
    }
    _HIFLOAT8_OUTPUT = 34
    # HIFLOAT8 在 torch 侧以 uint8 承载
    _HIFLOAT8_STORAGE_DTYPE = DataType.DT_UINT8

    _INPUT_DTYPE_SET = {
        DataType.DT_FLOAT8_E4M3FN,
        DataType.DT_FLOAT8_E5M2,
        DataType.DT_FLOAT4_E2M1,
        DataType.DT_HIFLOAT8,
    }

    _TQBMM_IR = (
        IrDef("TransposeQuantBatchMatMul")
        .input("x1", "DT_FLOAT8_E4M3FN, DT_FLOAT8_E5M2, DT_FLOAT4_E2M1, DT_HIFLOAT8")
        .input("x2", "DT_FLOAT8_E4M3FN, DT_FLOAT8_E5M2, DT_FLOAT4_E2M1, DT_HIFLOAT8")
        .optional_input("bias", "DT_FLOAT, DT_FLOAT16, DT_BF16")
        .optional_input("x1_scale", "DT_FLOAT, DT_FLOAT8_E8M0, DT_UINT64")
        .optional_input("x2_scale", "DT_FLOAT, DT_FLOAT8_E8M0, DT_UINT64")
        .required_attr("dtype", attr.Int)
        .attr("group_size", attr.Int(0))
        .attr("perm_x1", attr.ListInt([1, 0, 2]))
        .attr("perm_x2", attr.ListInt([0, 1, 2]))
        .attr("perm_y", attr.ListInt([1, 0, 2]))
        .attr("batch_split_factor", attr.Int(1))
        .output("y", "DT_FLOAT16, DT_BF16, DT_HIFLOAT8")
    )

    def _check_and_get_group_size(group_sizes):
        if len(group_sizes) != _GROUP_DIM:
            raise RuntimeError(
                "group_sizes must be a list with 3 elements, actual: %s"
                % str(group_sizes)
            )
        group_m, group_n, group_k = (int(value) for value in group_sizes)
        for value in (group_m, group_n, group_k):
            if value < 0 or value > _GROUP_VALUE_MAX:
                raise RuntimeError(
                    "group_sizes value must be in range [0, 65535], actual: %s"
                    % str(group_sizes)
                )
        return (
            (group_m << _GROUP_M_SHIFT)
            + (group_n << _GROUP_N_SHIFT)
            + (group_k << _GROUP_K_SHIFT)
        )

    def _normalize_dtype_value(dtype_value):
        """兼容传入原始ACL dtype编码（<256）的场景，与单算子模式保持一致。"""
        if isinstance(dtype_value, int) and dtype_value < 256:
            return dtype_value + 256
        return dtype_value

    def _resolve_dtype(tensor, dtype_override):
        if dtype_override is not None:
            try:
                return torch_dtype_value_to_ge_type(dtype_override)
            except RuntimeError:
                try:
                    return torch_dtype_value_to_ge_type(_normalize_dtype_value(dtype_override))
                except RuntimeError:
                    pass
        return None if tensor is None else tensor.dtype

    def _bitcast_to(tensor, ge_dtype):
        """按位重解释为 ge_dtype（4bit 目标会显式将物理最后一维翻倍为逻辑长度）。"""
        if tensor is None or ge_dtype is None or tensor.dtype == ge_dtype:
            return tensor
        if ge_dtype == DataType.DT_FLOAT4_E2M1:
            # 与 MxToBlockMxQuant 等既有实现保持一致：显式按 2 倍逻辑长度 reshape，
            # 不依赖 GE Bitcast 对 4bit 类型的 shape 推导行为。
            bit_shape = [1] * (tensor.rank - 1) + [2]
            shape_logical = ge.Mul(ge.Shape(tensor), ge.Const(bit_shape, dtype=DataType.DT_INT32))
            out = ge.Reshape(ge.Bitcast(tensor, type=ge_dtype), shape_logical)
        else:
            out = ge.Bitcast(tensor, type=ge_dtype)
        try:
            out.desc.dtype = _ge_dtype_to_ge_proto_dtype(ge_dtype)
        except ValueError:
            # 个别类型（如 DT_UINT64）没有 proto 映射，由 GE 按算子原型推导
            pass
        return out

    def _is_mx_mode(x1_scale, x2_scale, x1_scale_dtype, x2_scale_dtype, group_size):
        for scale, override in (
            (x1_scale, x1_scale_dtype),
            (x2_scale, x2_scale_dtype),
        ):
            if scale is None:
                continue
            scale_dtype = _resolve_dtype(scale, override)
            if scale_dtype == DataType.DT_FLOAT8_E8M0:
                return True
            # e8m0 以 uint8/int8 承载且无 dtype override 时，按 MX 的 group_k=32 辅助判定；
            # 该分支只用于 dtype 模糊场景，避免 FP8（group_k=32 且 float scale）被误判为 MX。
            if (
                scale_dtype in (DataType.DT_UINT8, DataType.DT_INT8)
                and (group_size & _GROUP_VALUE_MAX) == _MX_GROUP_K
            ):
                return True
        return False

    @register_fx_node_ge_converter(
        torch.ops.cann_ops_nn.transpose_quant_batch_mat_mul.default
    )
    def convert_transpose_quant_batch_mat_mul(
        x1: Tensor,
        x2: Tensor,
        *,
        dtype: int,
        bias: Optional[Tensor] = None,
        x1_scale: Optional[Tensor] = None,
        x2_scale: Optional[Tensor] = None,
        group_sizes: Optional[List[int]] = None,
        perm_x1: Optional[List[int]] = None,
        perm_x2: Optional[List[int]] = None,
        perm_y: Optional[List[int]] = None,
        batch_split_factor: Optional[int] = None,
        x1_dtype: Optional[int] = None,
        x2_dtype: Optional[int] = None,
        x1_scale_dtype: Optional[int] = None,
        x2_scale_dtype: Optional[int] = None,
        meta_outputs: TensorSpec = None,
    ):
        output_ge_dtype = _OUTPUT_DTYPE_MAP.get(dtype)
        if output_ge_dtype is None:
            raise RuntimeError(
                "dtype only supports float16(1), bfloat16(27) and hifloat8(34), but got %s"
                % dtype
            )

        group_size = 0
        if group_sizes is not None:
            group_size = _check_and_get_group_size(group_sizes)
        batch_split = 1 if batch_split_factor is None else int(batch_split_factor)
        if batch_split != 1:
            raise RuntimeError(
                "batch_split_factor only supports 1, but got %s" % batch_split
            )
        perm_x1 = [1, 0, 2] if perm_x1 is None else [int(v) for v in perm_x1]
        perm_x2 = [0, 1, 2] if perm_x2 is None else [int(v) for v in perm_x2]
        perm_y = [1, 0, 2] if perm_y is None else [int(v) for v in perm_y]

        # MXFP4/HIFP8 的 Tensor 以 uint8 承载，必须通过 x1_dtype/x2_dtype 指定逻辑类型，
        # 这里按 override 做按位重解释；FP8 与 MXFP8 的输入 dtype 已与算子一致，保持原样。
        x1_ge_dtype = _resolve_dtype(x1, x1_dtype)
        x2_ge_dtype = _resolve_dtype(x2, x2_dtype)
        if x1_ge_dtype not in _INPUT_DTYPE_SET:
            raise RuntimeError(
                "unsupported x1 dtype %s, please pass x1_dtype to specify the logical dtype "
                "(float4_e2m1fn_x2 / hifloat8) for packed inputs" % str(x1_ge_dtype)
            )
        if x2_ge_dtype not in _INPUT_DTYPE_SET:
            raise RuntimeError(
                "unsupported x2 dtype %s, please pass x2_dtype to specify the logical dtype "
                "(float4_e2m1fn_x2 / hifloat8) for packed inputs" % str(x2_ge_dtype)
            )
        x1 = _bitcast_to(x1, x1_ge_dtype)
        x2 = _bitcast_to(x2, x2_ge_dtype)

        is_hifp8 = (
            x1_ge_dtype == DataType.DT_HIFLOAT8 or x2_ge_dtype == DataType.DT_HIFLOAT8
        )
        if is_hifp8:
            # HIFP8: x2_scale 为 uint64 位模式，int64 传入时按位重解释
            for name, scale, override in (
                ("x1_scale", x1_scale, x1_scale_dtype),
                ("x2_scale", x2_scale, x2_scale_dtype),
            ):
                if scale is None:
                    continue
                scale_dtype = _resolve_dtype(scale, override)
                if scale_dtype not in (DataType.DT_UINT64, DataType.DT_INT64):
                    raise RuntimeError(
                        "%s must carry the uint64 bit pattern for HIFP8, got dtype %s"
                        % (name, str(scale_dtype))
                    )
                if scale_dtype == DataType.DT_INT64:
                    scale_dtype = DataType.DT_UINT64
                scale = _bitcast_to(scale, scale_dtype)
                if name == "x1_scale":
                    x1_scale = scale
                else:
                    x2_scale = scale
        else:
            is_mx = _is_mx_mode(
                x1_scale, x2_scale, x1_scale_dtype, x2_scale_dtype, group_size
            )
            for name, scale, override in (
                ("x1_scale", x1_scale, x1_scale_dtype),
                ("x2_scale", x2_scale, x2_scale_dtype),
            ):
                if scale is None:
                    continue
                scale_dtype = _resolve_dtype(scale, override)
                if is_mx:
                    # MX：scale 为 float8_e8m0fnu；兼容以 uint8/int8 承载 e8m0 的场景
                    if scale_dtype not in (
                        DataType.DT_FLOAT8_E8M0,
                        DataType.DT_UINT8,
                        DataType.DT_INT8,
                    ):
                        raise RuntimeError(
                            "%s must be float8_e8m0fnu for MX input, got dtype %s"
                            % (name, str(scale_dtype))
                        )
                    scale = _bitcast_to(scale, DataType.DT_FLOAT8_E8M0)
                else:
                    # FP8（K-C）：scale 为 float32
                    if scale_dtype != DataType.DT_FLOAT:
                        raise RuntimeError(
                            "%s must be float32 for FP8 input, got dtype %s"
                            % (name, str(scale_dtype))
                        )
                if name == "x1_scale":
                    x1_scale = scale
                else:
                    x2_scale = scale

        inputs = {"x1": x1, "x2": x2}
        if bias is not None:
            inputs["bias"] = bias
        if x1_scale is not None:
            inputs["x1_scale"] = x1_scale
        if x2_scale is not None:
            inputs["x2_scale"] = x2_scale

        y = ge_op(
            op_type="TransposeQuantBatchMatMul",
            inputs=inputs,
            attrs={
                "dtype": attr.Int(dtype),
                "group_size": attr.Int(group_size),
                "perm_x1": attr.ListInt(perm_x1),
                "perm_x2": attr.ListInt(perm_x2),
                "perm_y": attr.ListInt(perm_y),
                "batch_split_factor": attr.Int(batch_split),
            },
            outputs=["y"],
            ir=_TQBMM_IR,
        )

        if dtype == _HIFLOAT8_OUTPUT:
            # HIFLOAT8 输出在 torch 侧以 uint8 承载
            y = ge.Bitcast(y, type=_HIFLOAT8_STORAGE_DTYPE)
            y.desc.dtype = _ge_dtype_to_ge_proto_dtype(_HIFLOAT8_STORAGE_DTYPE)
        else:
            y.desc.dtype = _ge_dtype_to_ge_proto_dtype(output_ge_dtype)
        return y

else:

    def convert_transpose_quant_batch_mat_mul(*args, **kwargs):
        raise RuntimeError(
            "TransposeQuantBatchMatMul graph converter: torchair is not available."
        )
