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


def _weight_logical_dims(
    weight_carrier: torch.Tensor, weight_dims: Optional[Tuple[int, int, int]]
) -> Tuple[int, int, int]:
    """Validate MXFP4 ZN storage and return its logical dimensions."""
    is_mxfp4 = weight_carrier.dtype == torch.uint8 or "float4_e2m1" in str(weight_carrier.dtype)
    if not is_mxfp4:
        raise ValueError(f"weight_carrier must be MXFP4 or uint8 raw codes, got {weight_carrier.dtype}")
    if weight_dims is None:
        raise ValueError("MXFP4 weight requires weight_dims=(E,K,N)")
    e, k, n = weight_dims
    if e <= 0 or k <= 0 or n <= 0 or k % 64 or n % 64:
        raise ValueError(f"MXFP8xMXFP4 requires positive E and K/N multiples of 64, got {weight_dims}")
    actual_bytes = weight_carrier.numel() * weight_carrier.element_size()
    expected_bytes = e * k * n // 2
    if actual_bytes != expected_bytes:
        raise ValueError(f"MXFP4 carrier has {actual_bytes} bytes; expected E*K*N/2={expected_bytes}")
    return e, k, n


class GroupedMatmulSituQuantOpBuilder(OpBuilder):
    """MXFP8 x MXFP4 Grouped Matmul + SituMxQuant（ascend950）。"""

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
            torch._check(n % 2 == 0, lambda: f"weight N ({n}) must be even for the Situ gate/up split")
            torch._check(x.dim() == 2, lambda: f"x must be 2D (totalM, K), got rank {x.dim()}")
            torch._check(x.size(1) == k, lambda: f"x K ({x.size(1)}) must equal weight K ({k})")
            total_m = x.size(0)
            scale_k = k // 32
            torch._check(x.dtype in (torch.float8_e4m3fn, torch.uint8),
                         lambda: f"x must be float8_e4m3fn or uint8 raw codes, got {x.dtype}")
            torch._check(deq_scale.dtype == torch.uint8 or "float8_e8m0" in str(deq_scale.dtype),
                         lambda: f"scaleB must be float8_e8m0 or uint8 raw codes, got {deq_scale.dtype}")
            torch._check(per_token_scale.dtype == torch.uint8 or "float8_e8m0" in str(per_token_scale.dtype),
                         lambda: f"scaleA must be float8_e8m0 or uint8 raw codes, got {per_token_scale.dtype}")
            torch._check(deq_scale.dim() == 4, lambda: "scaleB must be rank 4")
            torch._check(deq_scale.size(0) == e, lambda: "scaleB dim0 must equal E")
            torch._check(deq_scale.size(1) == n, lambda: "scaleB dim1 must equal N")
            torch._check(deq_scale.size(2) == k // 64, lambda: "scaleB dim2 must equal K/64")
            torch._check(deq_scale.size(3) == 2, lambda: "scaleB dim3 must equal 2")
            torch._check(per_token_scale.dim() == 3, lambda: "scaleA must be rank 3")
            torch._check(per_token_scale.size(0) == total_m, lambda: "scaleA dim0 must equal M")
            torch._check(per_token_scale.size(1) == k // 64, lambda: "scaleA dim1 must equal K/64")
            torch._check(per_token_scale.size(2) == 2, lambda: "scaleA dim2 must equal 2")
            torch._check(deq_scale.numel() == e * n * scale_k,
                         lambda: "scaleB numel must equal E*N*(K/32)")
            torch._check(per_token_scale.numel() == total_m * scale_k,
                         lambda: "scaleA numel must equal M*(K/32)")
            torch._check(group_list.numel() == e, lambda: f"group_list numel must equal E ({e})")
            output_width = n // 2
            # Raw carriers; the C++ wrapper assigns ACL_FLOAT8_E4M3FN and
            # ACL_FLOAT8_E8M0 descriptors without a copy.
            y = torch.empty((total_m, output_width), dtype=torch.uint8, device="meta")
            y_scale = torch.empty((total_m, (output_width + 63) // 64, 2),
                                  dtype=torch.uint8, device="meta")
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
    """NPU fused GMM + Situ + MXFP8 output quantization.

    Requires FP8-E4M3 ``x``, E8M0 ``deq_scale``/scaleB and E8M0
    ``per_token_scale``/scaleA, plus explicit ``weight_dims=(E,K,N)``. For
    torch_npu releases where an MX dtype symbol is exposed as an integer enum
    rather than a real ``torch.dtype``, x/scaleA/scaleB may stay as uint8 raw
    code carriers; the C++ wrapper assigns the ACL MX dtype without copying.
    Outputs are uint8 raw carriers for FP8-E4M3 and E8M0 respectively.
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
