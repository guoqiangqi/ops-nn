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
 * \file mlp_embedding_grad_tiling.cpp
 * \brief MlpEmbeddingGrad tiling 实现（迁移自 mt_ops_all/training/mlp_embedding_grad）
 */
#include "mlp_embedding_grad_tiling.h"
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"

// tiling keys
constexpr uint64_t TILING_KEY_BF16 = 0;
constexpr uint64_t TILING_KEY_FP16 = 1;

// index
constexpr int NUM_WEIGHTS_ATTR_INDEX = 0;
constexpr int OPT_ZERO_ATTR_INDEX = 1;

// some constants
constexpr int MAX_UB = 184 * 1024;
constexpr uint32_t SYS_WORKSPACE_SIZE = 16 * 1024 * 1024;
constexpr int ROWS_RESIDENT_IN_UB = 6;
constexpr int CHUNK_SIZE = 8192;
constexpr int BUFFER_NUM = 2;

namespace optiling {
template <typename T1, typename T2>
static T1 CeilDiv(T1 num1, T2 num2)
{
    if (num2 == 0) {
        return 0;
    }
    return (num1 + num2 - 1) / num2;
}

static ge::graphStatus Tiling4MlpEmbeddingGrad(gert::TilingContext* context)
{
    MlpEmbeddingGradTilingData tiling;

    const gert::Shape& sortedIndexShape = context->GetInputShape(0)->GetStorageShape();
    const gert::Shape& gradInShape = context->GetInputShape(2)->GetStorageShape();

    // check dim
    if (sortedIndexShape.GetDimNum() != 1) {
        OP_LOGE(context->GetNodeName(), "Dim of sorted index not right");
        return ge::GRAPH_FAILED;
    }
    if (gradInShape.GetDimNum() != 2) {
        OP_LOGE(context->GetNodeName(), "Dim of gradIn not right");
        return ge::GRAPH_FAILED;
    }
    auto indiceRows = sortedIndexShape.GetDim(0);
    if (gradInShape.GetDim(0) != indiceRows) {
        OP_LOGE(context->GetNodeName(), "Dim0 of gradIn != sortedIndex.");
        return ge::GRAPH_FAILED;
    }

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t coreNum = ascendcPlatform.GetCoreNumAiv();
    int64_t numWeights = *(context->GetAttrs()->GetAttrPointer<int64_t>(NUM_WEIGHTS_ATTR_INDEX));
    int64_t optZero = *(context->GetAttrs()->GetAttrPointer<int64_t>(OPT_ZERO_ATTR_INDEX));
    /*
    kernel分chunk处理，每个chunk处理8192个token。
    为什么系数是3？因为当前方案，ub需要：
    1. 全载sortedIndex
    2. 全载uniqueIdUB（当所有id都不重复时，大小等于sortedIndex）
    3. 全载uniqueIdNumCumSumUB（当所有id都不重复时，大小等于sortedIndex）
    一共三份空间
    */
    const int REMAIN_UB = MAX_UB - CHUNK_SIZE * sizeof(float) * 3;
    auto gradInType = context->GetInputDesc(2)->GetDataType();
    // 所有ub，目前只用于容纳6行gradIn
    const int GRADIN_ITEM_SIZE = (gradInType == ge::DT_BF16 || gradInType == ge::DT_FLOAT16) ? 2 : 4;
    const int MAX_COLS = REMAIN_UB / GRADIN_ITEM_SIZE / ROWS_RESIDENT_IN_UB;
    (void)MAX_COLS;
    int64_t cols = gradInShape.GetDim(1);

    tiling.set_cols(static_cast<uint32_t>(cols));
    tiling.set_numWeights(static_cast<uint32_t>(numWeights));
    tiling.set_optZero(static_cast<uint32_t>(optZero));
    tiling.set_indiceRows(static_cast<uint32_t>(indiceRows));

    tiling.set_outRowSplit(CeilDiv(numWeights, (int64_t)coreNum));
    tiling.set_outTailRowSplit(tiling.get_outRowSplit() - 1);
    tiling.set_outRemainCoreNum(tiling.get_outRowSplit() * coreNum - numWeights);
    tiling.set_outFormerCoreNum(coreNum - tiling.get_outRemainCoreNum());

    tiling.set_usedCoreNum(coreNum);

    // pure vector op, will launch the same size of vector cores as SetBlockDim does.
    context->SetBlockDim(coreNum);
    context->SetScheduleMode(1); // 1: batchmode模式

    // set workspace
    size_t* workspaces = context->GetWorkspaceSizes(1);
    auto byteOneRow = cols * sizeof(float);                      // workspace保存float类型的累加结果
    auto byteOneRowAligned = (byteOneRow + 512 - 1) / 512 * 512; // 对齐到512Byte
    workspaces[0] = SYS_WORKSPACE_SIZE + coreNum * byteOneRowAligned + BUFFER_NUM * byteOneRowAligned;

    // // tiling key
    if (gradInType == ge::DT_BF16) {
        context->SetTilingKey(TILING_KEY_BF16);
    } else if (gradInType == ge::DT_FLOAT16) {
        context->SetTilingKey(TILING_KEY_FP16);
    } else {
        OP_LOGE(context->GetNodeName(), "Dtype of input is not in bf16/fp16.");
        return ge::GRAPH_FAILED;
    }

    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(MlpEmbeddingGrad).Tiling(Tiling4MlpEmbeddingGrad);
} // namespace optiling
