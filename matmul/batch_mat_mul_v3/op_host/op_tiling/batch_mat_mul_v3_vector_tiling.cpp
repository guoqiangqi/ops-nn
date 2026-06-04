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
 * \file batch_mat_mul_v3_vector_tiling.cpp
 * \brief
 */
#include "batch_mat_mul_v3_vector_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"
#include "tiling/platform/platform_ascendc.h"

using namespace optiling::batch_mat_mul_v3;
using namespace optiling::matmul_v3;
using Ops::NN::Optiling::TilingRegistry;
using Ops::NN::TilingPrepareForOpCache;

namespace optiling {

const uint32_t BLOCK_DIM = 8;
const uint32_t TILE_NUM = 8;
const uint32_t DIM_THRESHOLD = 3;
const uint32_t ALIGN_NUM = 64;

static int32_t GetCeilInt(int32_t value1, int32_t value2)
{
    if (value2 == 0) {
        return value1;
    }
    return static_cast<int32_t>((value1 + value2 - 1) / value2);
}

// Vector计算模式的tiling函数
static ge::graphStatus VectorTilingFunc(gert::TilingContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    BatchMatmulV3VectorTilingData tiling;
    auto platformInfoptr = context->GetPlatformInfo();
    if (platformInfoptr == nullptr) {
        return ge::GRAPH_FAILED;
    }

    auto ascendplatformInfo = platform_ascendc::PlatformAscendC(platformInfoptr);
    const auto coreNumber = ascendplatformInfo.GetCoreNumAiv();

    CHECK_NULLPTR(context->GetInputTensor(0));
    const uint32_t totalResult = context->GetInputTensor(0)->GetShapeSize();
    const auto projectionMatShape = context->GetInputTensor(0)->GetStorageShape();
    
    const auto dimNum = projectionMatShape.GetDimNum();
    if (dimNum < DIM_THRESHOLD) {
        return ge::GRAPH_FAILED;
    }

    // 获取最后两个维度大小
    const auto dimSizeSecondLast = projectionMatShape.GetDim(dimNum - 2);
    const auto dimSizeLast = projectionMatShape.GetDim(dimNum - 1);
    
    const uint32_t ptsTotal = context->GetInputTensor(1)->GetShapeSize();
    if (dimSizeLast == 0) {
        return ge::GRAPH_FAILED;
    }

    const auto batchSize = totalResult / dimSizeLast;
    
    int32_t coreData = GetCeilInt(batchSize, coreNumber);
    coreData = GetCeilInt(coreData, ALIGN_NUM) * ALIGN_NUM;
    
    const int32_t coreUsed = GetCeilInt(batchSize, coreData);
    int32_t coreLast = coreData;
    if (coreData == 0) {
        return ge::GRAPH_FAILED;
    }
    if (batchSize % coreData != 0) {
        coreLast = batchSize % coreData;
    }

    uint64_t availableUbSize;
    ascendplatformInfo.GetCoreMemSize(platform_ascendc::CoreMemType::UB, availableUbSize);
    
    // UB空间分配考虑buffer复用因子
    constexpr int32_t bufferMultiplier = 24 * 4;  // 原代码中的24 * 4
    availableUbSize = availableUbSize / bufferMultiplier;
    availableUbSize = GetCeilInt(availableUbSize, ALIGN_NUM) * ALIGN_NUM;

    context->SetBlockDim(coreUsed);
    
    // 设置平铺参数
    tiling.set_coreData(coreData);
    tiling.set_coreUsed(coreUsed);
    tiling.set_copyLoop(coreData / availableUbSize);
    tiling.set_copyTail(coreData % availableUbSize);
    tiling.set_lastCopyLoop(coreLast / availableUbSize);
    tiling.set_lastCopyTail(coreLast % availableUbSize);
    tiling.set_availableUbSize(availableUbSize);
    tiling.set_totalResult(totalResult);
    tiling.set_ptsTotal(ptsTotal);
    tiling.set_dimSizeSecondLast(dimSizeSecondLast);
    tiling.set_dimSizeLast(dimSizeLast);

    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    if (currentWorkspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    currentWorkspace[0] = 1;
    
    return ge::GRAPH_SUCCESS;
}

} // namespace optiling