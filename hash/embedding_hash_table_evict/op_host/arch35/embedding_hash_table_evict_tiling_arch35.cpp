/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file embedding_hash_table_evict_tiling_arch35.cpp
 * \brief embedding_hash_table_evict tiling
 */

#include <algorithm>
#include "embedding_hash_table_evict_tiling_arch35.h"
#include "log/log.h"
#include "util/math_util.h"
#include "util/platform_util.h"

namespace optiling {
using namespace Ops::Base;

constexpr uint32_t MAX_THREAD_NUM = 1024;
constexpr uint32_t ASCENDC_TOOLS_WORKSPACE = 16 * 1024 * 1024;

constexpr int64_t INIT_MODE_CONST = 0;
constexpr int64_t INIT_MODE_RANDOM = 1;

constexpr uint32_t INPUT_TABLE_HANDLE_IDX = 0;
enum class INPUT_INDEX : uint32_t {
    TABLE_HANDLE = 0,
    KEYS = 1,
    SAMPLED_VALUES = 2,
};

enum class ATTR_INDEX : uint32_t {
    TABLE_CAP = 0,
    EMBEDDING_DIM = 1,
    INIT_MODE = 2,
    CONST_VAL = 3,
};

static ge::graphStatus FillTilingAttrs(gert::TilingContext *context, EmbeddingHashTableEvictTilingData &tiling)
{
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);

    auto tableCap = attrs->GetAttrPointer<int64_t>(static_cast<uint32_t>(ATTR_INDEX::TABLE_CAP));
    OP_CHECK_NULL_WITH_CONTEXT(context, tableCap);
    tiling.set_tableCap(static_cast<int64_t>(*tableCap));

    auto embeddingDim = attrs->GetAttrPointer<int64_t>(static_cast<uint32_t>(ATTR_INDEX::EMBEDDING_DIM));
    OP_CHECK_NULL_WITH_CONTEXT(context, embeddingDim);
    tiling.set_embeddingDim(static_cast<int64_t>(*embeddingDim));

    auto constVal = attrs->GetAttrPointer<float>(static_cast<uint32_t>(ATTR_INDEX::CONST_VAL));
    tiling.set_constVal(constVal == nullptr ? 0.0f : static_cast<float>(*constVal));

    auto initMode = attrs->GetAttrPointer<char>(static_cast<uint32_t>(ATTR_INDEX::INIT_MODE));
    tiling.set_initMode(initMode == nullptr ? INIT_MODE_CONST : ((std::strcmp(initMode, "constant") == 0) ? INIT_MODE_CONST : INIT_MODE_RANDOM));

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus FillKeyInfo(gert::TilingContext *context,
    const EmbeddingHashTableEvictCompileInfo *compile_info, EmbeddingHashTableEvictTilingData &tiling, int64_t &keyNum,
    int64_t &usedThreadNum)
{
    const auto keyTensorShape = context->GetInputShape(static_cast<uint32_t>(INPUT_INDEX::KEYS));
    OP_CHECK_NULL_WITH_CONTEXT(context, keyTensorShape);
    keyNum = keyTensorShape->GetStorageShape().GetShapeSize();
    tiling.set_keyNum(keyNum);

    usedThreadNum = std::min(compile_info->maxThreadNum, MAX_THREAD_NUM);
    tiling.set_usedThreadNum(usedThreadNum);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckInputTypes(gert::TilingContext *context)
{
    auto keysDesc = context->GetInputDesc(static_cast<uint32_t>(INPUT_INDEX::KEYS));
    OP_CHECK_NULL_WITH_CONTEXT(context, keysDesc);
    auto keyDataType = keysDesc->GetDataType();
    if (keyDataType != ge::DT_INT64) {
        OP_LOGE(context->GetNodeName(), "Invalid data type of keys, only int64_t available.");
        return ge::GRAPH_FAILED;
    }

    auto sampledValuesDesc = context->GetOptionalInputDesc(static_cast<uint32_t>(INPUT_INDEX::SAMPLED_VALUES));
    if (sampledValuesDesc != nullptr) {
        auto sampledValuesDataType = sampledValuesDesc->GetDataType();
        if (sampledValuesDataType != ge::DT_FLOAT) {
            OP_LOGE(context->GetNodeName(), "Invalid data type of sampled values, only float available.");
            return ge::GRAPH_FAILED;
        }
    }

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus FinalizeTiling(gert::TilingContext *context, EmbeddingHashTableEvictTilingData &tiling,
    int64_t keyNum, int64_t usedThreadNum, uint32_t coreNum)
{
    context->SetTilingKey(0);
    context->SetBlockDim(std::min(static_cast<uint32_t>(CeilDiv(keyNum, usedThreadNum)), coreNum));
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    size_t *workspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspace);
    workspace[0] = ASCENDC_TOOLS_WORKSPACE;

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingForEmbeddingHashTableEvict(gert::TilingContext *context)
{
    const auto *compile_info = reinterpret_cast<const EmbeddingHashTableEvictCompileInfo*>(context->GetCompileInfo());
    OP_CHECK_NULL_WITH_CONTEXT(context, compile_info);

    EmbeddingHashTableEvictTilingData tiling;

    if (FillTilingAttrs(context, tiling) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    int64_t keyNum = 0;
    int64_t usedThreadNum = 0;
    if (FillKeyInfo(context, compile_info, tiling, keyNum, usedThreadNum) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (CheckInputTypes(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (FinalizeTiling(context, tiling, keyNum, usedThreadNum, compile_info->coreNum) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPrepareForEmbeddingHashTableEvict(gert::TilingParseContext *context)
{
    auto compileInfo = context->GetCompiledInfo<EmbeddingHashTableEvictCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);

    compileInfo->maxThreadNum = GetSimtMaxThreadNum(context);
    OP_CHECK_IF((compileInfo->maxThreadNum <= 0),
        OP_LOGE(context->GetNodeName(), "Failed to get thread num."),
        return ge::GRAPH_FAILED);

    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF((compileInfo->coreNum <= 0),
        OP_LOGE(context->GetNodeName(), "Failed to get core num."),
        return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(EmbeddingHashTableEvict)
    .Tiling(TilingForEmbeddingHashTableEvict)
    .TilingParse<EmbeddingHashTableEvictCompileInfo>(TilingPrepareForEmbeddingHashTableEvict);
} // namespace optiling
