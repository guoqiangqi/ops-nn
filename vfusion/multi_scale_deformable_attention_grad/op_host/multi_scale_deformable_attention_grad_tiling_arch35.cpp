/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file multi_scale_deformable_attention_grad_tiling_arch35.cpp
 * \brief 950 (regbase/SIMT) tiling implementation for MultiScaleDeformableAttentionGrad
 */
#include "log/log.h"
#include "platform/platform_infos_def.h"
#include "platform/platform_info.h"
#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "util/math_util.h"
#include "multi_scale_deformable_attention_grad_tiling.h"

namespace optiling {

namespace {
constexpr uint32_t WORKSPACE_16MBYTE_SIZE = 16 * 1024 * 1024;
constexpr uint64_t RESERVE_SPACE = 1024;
constexpr int64_t NUM_LEVEL_BUFFER = 3;
constexpr int64_t NUM_EMEBDDIM_BUFFER = 8;
constexpr int64_t NUM_QUERIE_BUFFER = 15;
constexpr int64_t NUM_CHANNEL_BUFFER = 13;
constexpr uint32_t VF_MAX_THREAD_NUM = 1024;
constexpr uint32_t VF_MAX_THREAD_NUM_DET = 256;
constexpr uint32_t BILINEAR_CORNERS = 4;
constexpr uint32_t TILING_KEY_FP32 = 0;
constexpr uint32_t TILING_KEY_FP16 = 1;
constexpr uint32_t TILING_KEY_FP32_DET = 2;
constexpr uint32_t TILING_KEY_FP16_DET = 3;
} // namespace

class MultiScaleDeformableAttentionGradRegbaseTiling {
public:
    explicit MultiScaleDeformableAttentionGradRegbaseTiling(gert::TilingContext* context) : tilingContext(context) {}

    ge::graphStatus DoTiling()
    {
        OP_LOGD(tilingContext, "Regbase tiling start.");
        auto compileInfo =
            reinterpret_cast<const MultiScaleDeformableAttentionGradCompileInfo*>(tilingContext->GetCompileInfo());
        uint64_t totalUbSize = compileInfo->ub_size_platform;
        ubSize = totalUbSize - RESERVE_SPACE;
        uint64_t coreNum = compileInfo->total_core_num;

        deterministicFlag = tilingContext->GetDeterministic() == 1 ? 1 : 0;
        OP_LOGD(tilingContext, "deterministicFlag is %lu.", deterministicFlag);
        if (deterministicFlag == 1) {
            coreNum = 1;
        }
        OP_LOGD(tilingContext, "core_num is %lu.", coreNum);

        auto valueShape = tilingContext->GetInputShape(0)->GetStorageShape();
        auto samplingLocShape = tilingContext->GetInputShape(3)->GetStorageShape();

        batchSize = valueShape.GetDim(0);
        spatialSize = valueShape.GetDim(1);
        numHeads = valueShape.GetDim(2);
        channels = valueShape.GetDim(3);
        numLevels = samplingLocShape.GetDim(2);
        numPoints = samplingLocShape.GetDim(3);
        numQueries = samplingLocShape.GetDim(5);

        OP_LOGD(tilingContext, "batch=%lu, spatial=%lu, heads=%lu, channels=%lu, levels=%lu, points=%lu, queries=%lu.",
                batchSize, spatialSize, numHeads, channels, numLevels, numPoints, numQueries);

        auto dtypeStr = tilingContext->GetInputDesc(0)->GetDataType();
        if (dtypeStr == ge::DT_FLOAT) {
            dtypeSize = 4;
            tilingKey = deterministicFlag ? TILING_KEY_FP32_DET : TILING_KEY_FP32;
        } else {
            dtypeSize = 2;
            tilingKey = deterministicFlag ? TILING_KEY_FP16_DET : TILING_KEY_FP16;
        }

        uint64_t dataAlign = BLOCK_BYTES / dtypeSize;
        uint64_t numLevelsAlign = (numLevels + dataAlign - 1) / dataAlign * dataAlign;
        maxUbNum = (ubSize / dtypeSize - NUM_LEVEL_BUFFER * numLevelsAlign - NUM_EMEBDDIM_BUFFER * channels) /
                   (NUM_QUERIE_BUFFER + NUM_CHANNEL_BUFFER * channels);
        maxUbNum = maxUbNum / dataAlign * dataAlign;
        if (maxUbNum == 0) {
            OP_LOGE(tilingContext, "UB size is not enough.");
            return ge::GRAPH_FAILED;
        }

        uint64_t taskNum =
            ((numQueries + maxUbNum - 1) / maxUbNum) * batchSize * numHeads * numLevels * numPoints;
        coreUsed = std::min(coreNum, taskNum);

        tilingContext->SetTilingKey(tilingKey);
        tilingContext->SetBlockDim(coreUsed);
        tilingContext->SetScheduleMode(1);

        tilingData.set_batchSize(batchSize);
        tilingData.set_numKeys(spatialSize);
        tilingData.set_numHeads(numHeads);
        tilingData.set_embedDims(channels);
        tilingData.set_numLevels(numLevels);
        tilingData.set_numQueries(numQueries);
        tilingData.set_numPoints(numPoints);
        tilingData.set_maxUbNum(maxUbNum);
        tilingData.set_coreNum(coreUsed);
        tilingData.set_isDeterministic(deterministicFlag);
        tilingData.set_tilingKey(tilingKey);
        tilingData.set_blockNum(coreUsed);

        size_t sysWorkspaceSize = WORKSPACE_16MBYTE_SIZE;
        if (deterministicFlag == 1) {
            uint32_t maxThreads = VF_MAX_THREAD_NUM_DET;
            sysWorkspaceSize += static_cast<size_t>(maxThreads) * sizeof(uint32_t) * BILINEAR_CORNERS * coreUsed +
                                static_cast<size_t>(maxThreads) * dtypeSize * BILINEAR_CORNERS * coreUsed;
        }
        size_t* currentWorkspace = tilingContext->GetWorkspaceSizes(1);
        currentWorkspace[0] = sysWorkspaceSize;

        tilingData.SaveToBuffer(tilingContext->GetRawTilingData()->GetData(),
                                tilingContext->GetRawTilingData()->GetCapacity());
        tilingContext->GetRawTilingData()->SetDataSize(tilingData.GetDataSize());

        PrintTilingData();
        OP_LOGD(tilingContext, "Regbase tiling end.");
        return ge::GRAPH_SUCCESS;
    }

private:
    void PrintTilingData()
    {
        OP_LOGD(tilingContext, "batch_size:     %lu.", batchSize);
        OP_LOGD(tilingContext, "spatial_size:   %lu.", spatialSize);
        OP_LOGD(tilingContext, "num_heads:      %lu.", numHeads);
        OP_LOGD(tilingContext, "channels:       %lu.", channels);
        OP_LOGD(tilingContext, "num_levels:     %lu.", numLevels);
        OP_LOGD(tilingContext, "num_query:      %lu.", numQueries);
        OP_LOGD(tilingContext, "num_point:      %lu.", numPoints);
        OP_LOGD(tilingContext, "max_ub_num:     %lu.", maxUbNum);
        OP_LOGD(tilingContext, "core_used:      %lu.", coreUsed);
        OP_LOGD(tilingContext, "tiling_key:     %u.", tilingKey);
        OP_LOGD(tilingContext, "deterministic:  %lu.", deterministicFlag);
    }

    static constexpr uint64_t BLOCK_BYTES = 32;

    gert::TilingContext* tilingContext = nullptr;
    MultiScaleDeformableAttentionGradRegbaseTilingData tilingData;

    uint64_t batchSize = 1;
    uint64_t spatialSize = 100;
    uint64_t numHeads = 8;
    uint64_t channels = 32;
    uint64_t numLevels = 1;
    uint64_t numQueries = 4;
    uint64_t numPoints = 8;
    uint64_t coreUsed = 48;
    uint64_t maxUbNum = 0;
    uint64_t ubSize = 192 * 1024;
    uint64_t dtypeSize = 4;
    uint64_t deterministicFlag = 0;
    uint32_t tilingKey = 0;
};

ge::graphStatus Tiling4MultiScaleDeformableAttentionGradRegbase(gert::TilingContext* context)
{
    MultiScaleDeformableAttentionGradRegbaseTiling regbaseTiling(context);
    return regbaseTiling.DoTiling();
}

} // namespace optiling
