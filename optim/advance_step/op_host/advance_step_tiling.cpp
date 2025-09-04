/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
/*!
 * \file advance_step_tiling.cpp
 * \brief
 */
#include <vector>
#include <iostream>
#include "register/op_impl_registry.h"
#include "util/math_util.h"
#include "log/log.h"
#include "tiling/platform/platform_ascendc.h"
#include "platform/platform_infos_def.h"
#include "advance_step_tiling.h"

namespace optiling {

static constexpr uint16_t SOC_VERSION_310 = 200;
static constexpr uint16_t SOC_VERSION_910 = 220;
static constexpr int32_t RESERVED_WORKSPACE_SIZE = 32 * 1024 * 1024;
static constexpr int32_t SEQS_IDX = 0;
static constexpr int32_t QUERIES_IDX = 1;
static constexpr int32_t BLOCK_SIZE_IDX = 2;

static ge::graphStatus Tiling4AdvanceStep(gert::TilingContext* context)
{
    auto platformInfo = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    int64_t maxCoreNum = platformInfo.GetCoreNumAiv();

    AdvanceStepTilingData tiling;
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    const int64_t numSeqs = *(attrs->GetInt(SEQS_IDX));
    const int64_t numQueries = *(attrs->GetInt(QUERIES_IDX));
    const int64_t blockSize = *(attrs->GetInt(BLOCK_SIZE_IDX));
    OP_CHECK_IF(
        numSeqs <= 0, OP_LOGE("CheckAdvTiling", "numSeqs %ld should not be smaller or equal to 0 ", numSeqs),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        numQueries <= 0, OP_LOGE("CheckAdvTiling", "numQueries %ld should not be smaller or equal to 0 ", numQueries),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        blockSize <= 0, OP_LOGE("CheckAdvTiling", "blockSize %ld should not be smaller or equal to 0 ", blockSize),
        return ge::GRAPH_FAILED);
    tiling.set_numSeqs(numSeqs);
    tiling.set_numQueries(numQueries);
    tiling.set_blockSize(blockSize);
    auto input0_storage_shape = context->GetInputShape(0)->GetStorageShape();
    auto input1_storage_shape = context->GetInputShape(1)->GetStorageShape();
    auto input2_storage_shape = context->GetInputShape(2)->GetStorageShape();
    auto input3_storage_shape = context->GetInputShape(3)->GetStorageShape();
    auto input4_storage_shape = context->GetInputShape(4)->GetStorageShape();
    auto input5_storage_shape = context->GetInputShape(5)->GetStorageShape();
    OP_CHECK_IF(
        numSeqs <= numQueries,
        OP_LOGE("CheckAdvTiling", "numSeqs %ld should not be smaller or equal to numQueries %ld ", numSeqs, numQueries),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        input0_storage_shape.GetDim(0) != numSeqs,
        OP_LOGE(
            "CheckAdvTiling", "numSeqs %ld should equal to inputTokens's dim %ld ", numSeqs,
            input0_storage_shape.GetDim(0)),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        input2_storage_shape.GetDim(0) != numSeqs,
        OP_LOGE(
            "CheckAdvTiling", "numSeqs %ld should equal to inputPositions's dim %ld ", numSeqs,
            input2_storage_shape.GetDim(0)),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        input3_storage_shape.GetDim(0) != numSeqs,
        OP_LOGE(
            "CheckAdvTiling", "numSeqs %ld should equal to seqLens's dim %ld ", numSeqs,
            input3_storage_shape.GetDim(0)),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        input4_storage_shape.GetDim(0) != numSeqs,
        OP_LOGE(
            "CheckAdvTiling", "numSeqs %ld should equal to slotMapping's dim %ld ", numSeqs,
            input4_storage_shape.GetDim(0)),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        input5_storage_shape.GetDim(0) != numSeqs,
        OP_LOGE(
            "CheckAdvTiling", "numSeqs %ld should equal to blockTables's first dim %ld ", numSeqs,
            input5_storage_shape.GetDim(0)),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        input1_storage_shape.GetDim(0) != numQueries,
        OP_LOGE(
            "CheckAdvTiling", "numQueries %ld should equal to sampledTokenIds's first dim %ld ", numSeqs,
            input1_storage_shape.GetDim(0)),
        return ge::GRAPH_FAILED);
    auto stride_num = input5_storage_shape.GetShapeSize() / input5_storage_shape.GetDim(0);

    tiling.set_blockTablesStride(stride_num);
    context->SetBlockDim(1);
    context->SetTilingKey(1);
    tiling.set_needCoreNum(maxCoreNum);
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = static_cast<size_t>(RESERVED_WORKSPACE_SIZE);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPrepare4AdvanceStep([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(AdvanceStep).Tiling(Tiling4AdvanceStep).TilingParse<AdvanceStepCompileInfo>(TilingPrepare4AdvanceStep);
} // namespace optiling
