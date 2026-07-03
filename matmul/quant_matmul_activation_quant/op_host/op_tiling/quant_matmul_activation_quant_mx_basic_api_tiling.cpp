/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file quant_matmul_activation_quant_mx_basic_api_tiling.cpp
 * \brief
 */
#include <vector>
#include "quant_matmul_activation_quant_mx_basic_api_tiling.h"
#include "op_host/tiling_templates_registry.h"
#include "../../op_kernel/arch35/quant_matmul_activation_quant_tiling_key.h"

using namespace QuantMatmulActivationQuantArch35TilingKey;

namespace {
constexpr int32_t MX_BASIC_API_TILING_PRIORITY = 0;
const std::vector<int32_t> supportedNpuArch = {static_cast<int32_t>(NpuArch::DAV_3510)};
} // namespace

namespace optiling {

QuantMatmulActivationQuantMXBasicAPITiling::QuantMatmulActivationQuantMXBasicAPITiling(
    gert::TilingContext* context)
    : QuantMatmulActivationQuantHelper<QuantAdaptiveSlidingWindowMXBasicAPITiling>(context), tilingData_(tilingDataSelf_)
{
    Reset();
}

void QuantMatmulActivationQuantMXBasicAPITiling::Reset()
{
    ResetActivationQuantTilingData(tilingData_);
}

// 判断当前输入是否符合MX量化模式
bool QuantMatmulActivationQuantMXBasicAPITiling::IsCapable()
{
    return IsMxQuant() && QuantAdaptiveSlidingWindowMXBasicAPITiling::IsCapable();
}

const void* QuantMatmulActivationQuantMXBasicAPITiling::GetTilingData() const
{
    return &tilingData_;
}

void QuantMatmulActivationQuantMXBasicAPITiling::SetTilingData()
{
    QuantAdaptiveSlidingWindowMXBasicAPITiling::SetTilingData();
    CopyV3BasicApiTilingData(QuantAdaptiveSlidingWindowMXBasicAPITiling::tilingData_, tilingData_);
}

ge::graphStatus QuantMatmulActivationQuantMXBasicAPITiling::DoLibApiTiling()
{
    // 调用QBMM的Tiling
    auto ret = QuantAdaptiveSlidingWindowMXBasicAPITiling::DoLibApiTiling();
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }

    // 复制Tiling结果到本算子的tilingData
    CopyV3BasicApiTilingData(QuantAdaptiveSlidingWindowMXBasicAPITiling::tilingData_, tilingData_);
    return ge::GRAPH_SUCCESS;
}

uint64_t QuantMatmulActivationQuantMXBasicAPITiling::GetKernelType() const
{
    return QuantAdaptiveSlidingWindowTiling::GetKernelType();
}

uint64_t QuantMatmulActivationQuantMXBasicAPITiling::GetTilingKey() const
{
    return GET_TPL_TILING_KEY(
        static_cast<uint64_t>(inputParams_.transA), static_cast<uint64_t>(inputParams_.transB), GetKernelType());
}

// 为算子QuantMatmulActivationQuant注册Tiling类QuantMatmulActivationQuantMXBasicAPITiling，唯一Tiling实现
REGISTER_TILING_TEMPLATE_WITH_ARCH(
    QuantMatmulActivationQuant, QuantMatmulActivationQuantMXBasicAPITiling, supportedNpuArch,
    MX_BASIC_API_TILING_PRIORITY);

} // namespace optiling
