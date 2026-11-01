/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file hinge_embedding_loss_v2_tiling.cpp
 * \brief hinge_embedding_loss_v2 tiling
 */
#include <cstdint>
#include "hinge_embedding_loss_v2_tiling.h"
#include <vector>
#include <iostream>
#include "register/tilingdata_base.h"
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "op_host/tiling_base.h"
#include "op_host/tiling_templates_registry.h"
#include "op_host/tiling_util.h"

namespace optiling {

static constexpr int32_t UB_SIZE = 184 * 1024;
static constexpr int32_t CALC_BUF_NUM = 8;
static constexpr int32_t ONE_BLOCK_SIZE = 32;

class HingeEmbeddingLossV2Tiling {
public:
    explicit HingeEmbeddingLossV2Tiling(gert::TilingContext* context) : tilingContext(context) {};
    ge::graphStatus RunBigKernelTiling();

private:
    ge::graphStatus ShapeCheck();

    gert::TilingContext* tilingContext = nullptr;
    HingeEmbeddingLossV2TilingData tilingData;
    int32_t totalNum = 0;
    int32_t PPMaxCalNum = 0;
    float param = 0.0f;
};

ge::graphStatus HingeEmbeddingLossV2Tiling::ShapeCheck()
{
    OP_CHECK_IF((totalNum <= 0), OP_LOGE(tilingContext->GetNodeName(), "Total element count must be positive."),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus HingeEmbeddingLossV2Tiling::RunBigKernelTiling()
{
    auto srcTensor = tilingContext->GetInputTensor(0);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, srcTensor);

    auto srcShape = tilingContext->GetInputShape(0);
    auto originShape = srcShape->GetOriginShape();
    totalNum = static_cast<int32_t>(originShape.GetShapeSize());
    OP_CHECK_IF((originShape.GetShapeSize() > static_cast<int64_t>(INT32_MAX)),
                OP_LOGE(tilingContext->GetNodeName(), "Element count exceeds int32 range."), return ge::GRAPH_FAILED);
    OP_CHECK_IF((totalNum == 0), OP_LOGE(tilingContext->GetNodeName(), "Input elements can not be zero."),
                return ge::GRAPH_FAILED);
    auto attrs = tilingContext->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, attrs);
    const float* paramPtr = attrs->GetAttrPointer<float>(0);
    OP_CHECK_IF(paramPtr == nullptr, OP_LOGE(tilingContext->GetNodeName(), "GetAttr param failed"),
                return ge::GRAPH_FAILED);
    param = *paramPtr;

    PPMaxCalNum = UB_SIZE / CALC_BUF_NUM / static_cast<int32_t>(sizeof(float));

    auto platformInfo = platform_ascendc::PlatformAscendC(tilingContext->GetPlatformInfo());
    int32_t coreNumPlatform = platformInfo.GetCoreNumAiv();
    int32_t perCore = (totalNum + coreNumPlatform - 1) / coreNumPlatform;
    int32_t blk = ONE_BLOCK_SIZE / static_cast<int32_t>(sizeof(float));
    perCore = (perCore + blk - 1) / blk * blk;
    int32_t needCoreNum = (totalNum + perCore - 1) / perCore;
    if (needCoreNum == 0) {
        needCoreNum = 1;
    }
    int32_t tileNum = perCore / PPMaxCalNum;
    int32_t tileTail = perCore % PPMaxCalNum;

    size_t* currentWorkspace = tilingContext->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0;

    OP_CHECK_IF((ShapeCheck() == ge::GRAPH_FAILED), OP_LOGE(tilingContext->GetNodeName(), "ShapeCheck failed!"),
                return ge::GRAPH_FAILED);

    tilingData.set_totalNum(totalNum);
    tilingData.set_tileNum(tileNum);
    tilingData.set_tileTail(tileTail);
    tilingData.set_PPMaxCalNum(PPMaxCalNum);
    tilingData.set_needCoreNum(needCoreNum);
    tilingData.set_param(param);

    tilingData.SaveToBuffer(tilingContext->GetRawTilingData()->GetData(),
                            tilingContext->GetRawTilingData()->GetCapacity());
    tilingContext->GetRawTilingData()->SetDataSize(tilingData.GetDataSize());

    tilingContext->SetBlockDim(needCoreNum);
    tilingContext->SetTilingKey(0);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPrepare4hinge_embedding_loss_v2([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus Tiling4hinge_embedding_loss_v2(gert::TilingContext* context)
{
    HingeEmbeddingLossV2Tiling tilingObject(context);
    return tilingObject.RunBigKernelTiling();
}

IMPL_OP_OPTILING(HingeEmbeddingLossV2)
    .Tiling(Tiling4hinge_embedding_loss_v2)
    .TilingParse<HingeEmbeddingLossV2CompileInfo>(TilingPrepare4hinge_embedding_loss_v2);
} // namespace optiling
