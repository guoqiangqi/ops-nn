# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# You may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.openhuawei.com
#
# Unless required by applicable law or agreed to in writing, software distributed under the License is
# distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and limitations under the License.
# -----------------------------------------------------------------------------------------------------------

from typing import Optional, Tuple

import torch
from torch.library import impl

from cann_ops_nn.op_builder import OpBuilder, get_as_library


def prepack_int8_nz_weight(
    weight: torch.Tensor, weight_dims: Optional[Tuple[int, int, int]] = None
) -> torch.Tensor:
    """Create persistent INT8 C0=32 NZ weight during model initialization.

    ``weight`` can be logical ``(E,K,N)`` int8 values in [-8,7], or the existing
    packed INT4 carrier ``(E,ceil(N/64),ceil(K/16),16,8)`` stored as int32.
    Run this once while loading the model and retain the returned tensor. For
    unaligned packed weights, pass the original logical ``weight_dims``.
    """
    if weight.dim() == 3 and weight.dtype == torch.int8:
        if weight_dims is not None and tuple(weight.shape) != tuple(weight_dims):
            raise ValueError(
                f"logical weight shape {tuple(weight.shape)} does not match weight_dims {weight_dims}"
            )
        min_value, max_value = torch.aminmax(weight)
        if int(min_value.item()) < -8 or int(max_value.item()) > 7:
            raise ValueError("weight values must be in the signed int4 range [-8, 7]")
        e, k, n = weight.shape
        k2 = (k + 15) // 16
        n1 = (n + 31) // 32
        padded = torch.zeros((e, k2 * 16, n1 * 32), dtype=torch.int8, device=weight.device)
        padded[:, :k, :n] = weight
        return padded.view(e, k2, 16, n1, 32).permute(0, 3, 1, 2, 4).contiguous()

    if weight.dim() != 5 or weight.dtype != torch.int32 or weight.shape[3:] != (16, 8):
        raise ValueError(
            "weight must be logical int8 (E,K,N) or packed int32 "
            f"(E,ceil(N/64),ceil(K/16),16,8), got dtype={weight.dtype}, shape={tuple(weight.shape)}"
        )
    e, n64_blocks, k2, _, _ = weight.shape
    if weight_dims is None:
        k, n = k2 * 16, n64_blocks * 64
    else:
        logical_e, k, n = weight_dims
        if logical_e <= 0 or k <= 0 or n <= 0:
            raise ValueError(f"weight_dims must be positive, got {weight_dims}")
        if logical_e != e or (n + 63) // 64 != n64_blocks or (k + 15) // 16 != k2:
            raise ValueError(
                f"packed carrier shape {tuple(weight.shape)} does not match weight_dims {weight_dims}"
            )

    # Reinterpret each int32 as four bytes, then split every byte's low/high
    # signed nibbles. This is a model-load operation, not part of the timed path.
    packed_bytes = weight.contiguous().view(torch.uint8)
    low = (packed_bytes & 0xF).to(torch.int8)
    high = ((packed_bytes >> 4) & 0xF).to(torch.int8)
    unpacked = torch.stack((low, high), dim=-1).reshape(e, n64_blocks, k2, 16, 64)
    unpacked = unpacked - (unpacked >= 8).to(torch.int8) * 16
    n32_blocks = (n + 31) // 32
    return (
        unpacked.view(e, n64_blocks, k2, 16, 2, 32)
        .permute(0, 1, 4, 2, 3, 5)
        .reshape(e, n64_blocks * 2, k2, 16, 32)[:, :n32_blocks]
        .contiguous()
    )


def _weight_logical_dims(
    weight_carrier: torch.Tensor, weight_dims: Optional[Tuple[int, int, int]]
) -> Tuple[int, int, int]:
    """Resolve logical dimensions of integer NZ or MXFP4 ZN weight storage."""
    is_mxfp4 = weight_carrier.dtype == torch.uint8 or "float4_e2m1" in str(weight_carrier.dtype)
    if is_mxfp4:
        if weight_dims is None:
            raise ValueError("MXFP4 weight requires weight_dims=(E,K,N)")
        e, k, n = weight_dims
        if e <= 0 or k <= 0 or n <= 0 or k % 64 or n % 64:
            raise ValueError(
                f"MXFP8xMXFP4 minimal path requires positive E and K/N multiples of 64, got {weight_dims}"
            )
        actual_bytes = weight_carrier.numel() * weight_carrier.element_size()
        expected_bytes = e * k * n // 2
        if actual_bytes != expected_bytes:
            raise ValueError(
                f"MXFP4 carrier has {actual_bytes} bytes; expected E*K*N/2={expected_bytes}"
            )
        return e, k, n

    if weight_carrier.dim() != 5:
        raise ValueError(
            f"weight_carrier must be a 5D NZ carrier, "
            f"got rank {weight_carrier.dim()}"
        )
    if weight_carrier.dtype == torch.int32:
        inner_n, trailing_n = 64, 8
    elif weight_carrier.dtype == torch.int8:
        inner_n, trailing_n = 32, 32
    else:
        raise ValueError(
            f"weight_carrier must be packed int32/INT4 or pre-expanded int8, got {weight_carrier.dtype}"
        )
    if weight_dims is not None:
        e, k, n = weight_dims
        n1 = (n + inner_n - 1) // inner_n
        k2 = (k + 15) // 16
        expected = (e, n1, k2, 16, trailing_n)
        if tuple(weight_carrier.shape) != expected:
            raise ValueError(
                f"weight_carrier shape {tuple(weight_carrier.shape)} does not match "
                f"weight_dims (E={e}, K={k}, N={n}): expected {expected}"
            )
        return e, k, n
    # Exact when K and N are aligned to the selected carrier's C0.
    e = weight_carrier.shape[0]
    n = weight_carrier.shape[1] * inner_n
    k = weight_carrier.shape[2] * 16
    if weight_carrier.shape[3:] != (16, trailing_n):
        raise ValueError(
            f"weight_carrier trailing dims must be (16, {trailing_n}), got {weight_carrier.shape[3:]}"
        )
    return e, k, n


class GroupedMatmulSituQuantOpBuilder(OpBuilder):
    """grouped_matmul_situ_quant 构建器（aclnnGroupedMatmulSituQuant）。

    MoE W4A8 Grouped Matmul + Situ 激活 + 逐行动态 INT8 量化（ascend950 / arch35）。
    weight 可以 legacy C0=64 KN-NZ int4 载体（int32 5D）传入，也可以模型加载时
    预展开的 C0=32 INT8 NZ 载体（int8 5D）传入；后者跳过每次调用的权重预处理。deq_scale 以
    950 FixPipe uint64 编码（fp32 低 32 位 + bit46）传入 int64 载体。
    """

    def __init__(self):
        super().__init__("grouped_matmul_situ_quant")

    def sources(self) -> list:
        return [self.resolve_source("grouped_matmul_situ_quant.cpp")]

    def schema(self) -> str:
        return (
            "grouped_matmul_situ_quant("
            "Tensor x, Tensor weight_carrier, Tensor deq_scale, Tensor per_token_scale, Tensor group_list, "
            "*, float beta=4.0, float linear_beta=25.0, bool activate_left=True, int group_list_type=1, "
            "int[3]? weight_dims=None"
            ") -> (Tensor, Tensor)"
        )

    def register_meta(self):
        @impl(get_as_library(), self.name, "Meta")
        def grouped_matmul_situ_quant_meta(
            x: torch.Tensor,
            weight_carrier: torch.Tensor,
            deq_scale: torch.Tensor,
            per_token_scale: torch.Tensor,
            group_list: torch.Tensor,
            *,
            beta: float = 4.0,
            linear_beta: float = 25.0,
            activate_left: bool = True,
            group_list_type: int = 1,
            weight_dims: Optional[Tuple[int, int, int]] = None,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            e, k, n = _weight_logical_dims(weight_carrier, weight_dims)
            is_mxfp4 = weight_carrier.dtype == torch.uint8 or "float4_e2m1" in str(weight_carrier.dtype)
            torch._check(n % 2 == 0, lambda: f"weight N ({n}) must be even for the Situ gate/up split")
            torch._check(x.dim() == 2, lambda: f"x must be 2D (totalM, K), got rank {x.dim()}")
            torch._check(x.size(1) == k, lambda: f"x K ({x.size(1)}) must equal weight K ({k})")
            total_m = x.size(0)
            if is_mxfp4:
                scale_k = k // 32
                torch._check(
                    x.dtype in (torch.float8_e4m3fn, torch.uint8),
                    lambda: f"MX x must be float8_e4m3fn or uint8 raw codes, got {x.dtype}",
                )
                torch._check(
                    deq_scale.dtype == torch.uint8 or "float8_e8m0" in str(deq_scale.dtype),
                    lambda: f"MX scaleB must be float8_e8m0 or uint8 raw codes, got {deq_scale.dtype}",
                )
                torch._check(
                    per_token_scale.dtype == torch.uint8 or "float8_e8m0" in str(per_token_scale.dtype),
                    lambda: f"MX scaleA must be float8_e8m0 or uint8 raw codes, got {per_token_scale.dtype}",
                )
                torch._check(
                    deq_scale.numel() == e * n * scale_k,
                    lambda: "MX scaleB numel must equal E*N*(K/32)",
                )
                torch._check(
                    per_token_scale.numel() == total_m * scale_k,
                    lambda: "MX scaleA numel must equal M*(K/32)",
                )
            else:
                torch._check(x.dtype == torch.int8, lambda: f"integer x must be int8, got {x.dtype}")
                torch._check(
                    deq_scale.numel() == e * n,
                    lambda: f"deq_scale numel ({deq_scale.numel()}) must equal E*N ({e * n})",
                )
                torch._check(
                    per_token_scale.numel() == total_m,
                    lambda: f"per_token_scale numel must equal totalM ({total_m})",
                )
            torch._check(group_list.numel() == e, lambda: f"group_list numel must equal E ({e})")
            y = torch.empty((total_m, n // 2), dtype=torch.int8, device="meta")
            y_scale = torch.empty((total_m,), dtype=torch.float32, device="meta")
            return y, y_scale


grouped_matmul_situ_quant_builder = GroupedMatmulSituQuantOpBuilder()
grouped_matmul_situ_quant_builder._ensure_initialized()


@impl(get_as_library(), grouped_matmul_situ_quant_builder.name, "PrivateUse1")
def grouped_matmul_situ_quant(
    x: torch.Tensor,
    weight_carrier: torch.Tensor,
    deq_scale: torch.Tensor,
    per_token_scale: torch.Tensor,
    group_list: torch.Tensor,
    *,
    beta: float = 4.0,
    linear_beta: float = 25.0,
    activate_left: bool = True,
    group_list_type: int = 1,
    weight_dims: Optional[Tuple[int, int, int]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """NPU fused GMM + Situ + INT8 output quantization.

    MX mode is selected by an MXFP4 (or opaque uint8) weight carrier. It
    requires FP8-E4M3 ``x``, E8M0 ``deq_scale``/scaleB and E8M0
    ``per_token_scale``/scaleA, plus explicit ``weight_dims=(E,K,N)``. For
    torch_npu releases where an MX dtype symbol is exposed as an integer enum
    rather than a real ``torch.dtype``, x/scaleA/scaleB may stay as uint8 raw
    code carriers; the C++ wrapper assigns the ACL MX dtype without copying.
    """
    op_module = grouped_matmul_situ_quant_builder.load()
    return op_module.grouped_matmul_situ_quant(
        x,
        weight_carrier,
        deq_scale,
        per_token_scale,
        group_list,
        beta,
        linear_beta,
        activate_left,
        group_list_type,
        weight_dims,
    )
