# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms of
# the CANN Open Software License Agreement Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.openhuawei.com
#
# Unless required by applicable law or agreed to in writing, software distributed under the License is
# distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and limitations under the License.
# ============================================================================

# matmul/grouped_matmul_situ_quant: fused MoE W4A8 grouped matmul + Situ activation +
# per-row dynamic INT8 quantization (ascend950/arch35).
#
# Wiring copied from quant_matmul_activation_quant: add_all_modules_sources collects
# op_api/op_host/op_graph/tests automatically; add_kernel_sources registers the arch35
# mixed-core entry. Blaze headers (ops-tensor) are injected globally by cmake/gen_ops_info.cmake
# (common_copy target), so no extra include configuration is needed here.

add_all_modules_sources(
    ACLNNTYPE aclnn_exclude
)

add_kernel_sources(
    KERNEL_SRC arch35/grouped_matmul_situ_quant.cpp
    COMPUTE_UNITS ascend950
    AUTO_SYNC false
)
