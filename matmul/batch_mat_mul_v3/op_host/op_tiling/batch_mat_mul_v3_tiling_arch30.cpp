/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file batch_mat_mul_v3_tiling_arch30.cpp
 * \brief
 */

#include <vector>
#include "log/log.h"
#include "error_util.h"
#include "batch_mat_mul_v3_tiling_arch30.h"
#include "batch_mat_mul_v3_base_tiling.h"
#include "batch_mat_mul_v3/op_kernel/batch_mat_mul_v3_tiling_key.h"

namespace optiling {
namespace batch_mat_mul_v3 {

constexpr uint32_t CONST_128 = 128;
constexpr uint32_t CONST_256 = 256;

inline uint32_t CeilDiv(uint32_t a, uint32_t b)
{
    if (b == 0) {
        return a;
    }
    return (a + b - 1) / b;
}

bool IsSocVersionArch30(gert::TilingContext* context){
    OP_TILING_CHECK(context == nullptr, OP_LOGE("BatchMatMulArch30", "context is nullptr"), return false);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    auto npuArch = ascendcPlatform.GetCurNpuArch();
    if (npuArch == NpuArch::DAV_3002) {
        return true;
    }
    return false;
}

ge::graphStatus BatchMatmulV3TilingArch30::PostTiling()
{
    size_t tilingDataSize = sizeof(BatchMatmulTilingDataArch30);
    errno_t ret = memcpy_s(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity(), reinterpret_cast<void *>(&bmmTilingDataArch30_), tilingDataSize);
    if (ret != EOK){
        OP_LOGE(context_->GetNodeName(), "memcpy_s failed, ret=%d", ret);
        return ge::GRAPH_FAILED;
    }
    context_->GetRawTilingData()->SetDataSize(tilingDataSize);
    context_->SetTilingKey(tilingKey_);
    context_->SetBlockDim(1);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus BatchMatmulV3TilingArch30::DoTiling()
{   
    auto aShape = context_->GetInputShape(0)->GetOriginShape();
    auto bShape = context_->GetInputShape(1)->GetOriginShape();
    auto cShape = context_->GetOutputShape(0)->GetOriginShape();
    size_t aDims = aShape.GetDimNum();
    size_t bDims = bShape.GetDimNum();
    if(context_->GetInputDesc(2) != nullptr && context_->GetInputDesc(3) == nullptr){
        bmmTilingDataArch30_.withBias = true;
    }

    std::vector<std::vector<int64_t>> oriShapeTable;
    if (bDims > 2 && aDims > 2) { // Input dimsize greater than 2
        oriShapeTable = {
            {aShape[aDims - 3], aShape[aDims - 2], aShape[aDims - 1], bShape[bDims - 1]}, // NN
            {aShape[aDims - 3], aShape[aDims - 2], aShape[aDims - 1], bShape[bDims - 2]}, // NT
            {aShape[aDims - 3], aShape[aDims - 1], aShape[aDims - 2], bShape[bDims - 1]}, // TN
            {aShape[aDims - 3], aShape[aDims - 1], aShape[aDims - 2], bShape[bDims - 2]}  // TT
        };
    } else {
        oriShapeTable = {
            {1, aShape[aDims - 2], aShape[aDims - 1], bShape[bDims - 1]}, // NN
            {1, aShape[aDims - 2], aShape[aDims - 1], bShape[bDims - 2]}, // NT
            {1, aShape[aDims - 1], aShape[aDims - 2], bShape[bDims - 1]}, // TN
            {1, aShape[aDims - 1], aShape[aDims - 2], bShape[bDims - 2]}  // TT
        };
    }
    
    bool transA = *((context_->GetAttrs())->GetAttrPointer<bool>(0));
    bool transB = *((context_->GetAttrs())->GetAttrPointer<bool>(1));
    uint32_t oriShapeIdx = (static_cast<uint32_t>(transA) << 1) + static_cast<uint32_t>(transB);
    bmmTilingDataArch30_.batchSize =  oriShapeTable.at(oriShapeIdx).at(0);
    bmmTilingDataArch30_.m = oriShapeTable.at(oriShapeIdx).at(1);
    bmmTilingDataArch30_.k = oriShapeTable.at(oriShapeIdx).at(2);
    bmmTilingDataArch30_.n = oriShapeTable.at(oriShapeIdx).at(3);
    bmmTilingDataArch30_.m0 = CONST_256;
    bmmTilingDataArch30_.k0 = CONST_256;
    bmmTilingDataArch30_.n0 = CONST_128;
    bmmTilingDataArch30_.mLoop = CeilDiv(bmmTilingDataArch30_.m, bmmTilingDataArch30_.m0);
    bmmTilingDataArch30_.nLoop = CeilDiv(bmmTilingDataArch30_.n, bmmTilingDataArch30_.n0);
    bmmTilingDataArch30_.kLoop = CeilDiv(bmmTilingDataArch30_.k, bmmTilingDataArch30_.k0);
    bmmTilingDataArch30_.coreLoop = bmmTilingDataArch30_.batchSize * bmmTilingDataArch30_.mLoop * bmmTilingDataArch30_.nLoop;
    bmmTilingDataArch30_.transA = transA;
    bmmTilingDataArch30_.transB = transB;
    tilingKey_ = GET_TPL_TILING_KEY(
        static_cast<uint64_t>(TilingEnableMultiBatchL1FullLoad::IS_FALSE),
        static_cast<uint64_t>(TilingEnableMultiBatch::IS_FALSE),
        static_cast<uint64_t>(TilingEnableLoadMode::BASE), 
        static_cast<uint64_t>(TilingEnableMultiBatchOut::IS_FALSE),
        static_cast<uint64_t>(TilingEnableMixNd2Nz::IS_FALSE),
    );
    OP_LOGD(context_->GetNodeName(), "b = %ld, m = %ld, k = %ld, n = %ld, Tiling Key is 0x%x", 
            bmmTilingDataArch30_.batchSize, bmmTilingDataArch30_.m, bmmTilingDataArch30_.k, bmmTilingDataArch30_.n, tilingKey_);
    ge::graphStatus ret = PostTiling();
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }
    return ge::GRAPH_SUCCESS;
}

} // namespace batch_mat_mul_v3
} // namespace optiling
