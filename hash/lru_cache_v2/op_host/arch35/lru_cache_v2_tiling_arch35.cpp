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
 * \file lru_cache_v2_tiling_arch35.cpp
 * \brief
 */

#include "lru_cache_v2_tiling_arch35.h"

#include <cstdint>
#include <string>

#include "log/log.h"
#include "util/math_util.h"
#include "util/platform_util.h"

namespace {
constexpr int64_t WAY_NUMBER = 64;
constexpr int64_t ATTR_PRE_ROUTE_COUNT_IDX = 0;
constexpr uint32_t ASCENDC_TOOLS_WORKSPACE = 16 * 1024 * 1024;
constexpr int64_t WS_ALIGN = 512;

bool IsPowerOfTwo(int64_t value)
{
    return value > 0 && (value & (value - 1)) == 0;
}

int64_t Log2(int64_t value)
{
    int64_t shift = 0;
    while ((static_cast<int64_t>(1) << shift) < value) {
        ++shift;
    }
    return shift;
}

int64_t DtypeBytes(ge::DataType dtype)
{
    switch (dtype) {
        case ge::DT_FLOAT16:
        case ge::DT_BF16:
        case ge::DT_INT16:
        case ge::DT_UINT16:
            return 2;
        case ge::DT_FLOAT:
        case ge::DT_INT32:
        case ge::DT_UINT32:
            return 4;
        case ge::DT_INT64:
        case ge::DT_UINT64:
        case ge::DT_DOUBLE:
            return 8;
        default:
            return 0;
    }
}

int64_t AlignUp(int64_t value, int64_t align)
{
    return (value + align - 1) / align * align;
}
} // namespace

namespace optiling {
ge::graphStatus TilingForLRUCacheV2(gert::TilingContext* context)
{
    const auto* compileInfo = context->GetCompileInfo<LRUCacheV2CompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);

    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    auto preRouteCount = attrs->GetAttrPointer<int64_t>(ATTR_PRE_ROUTE_COUNT_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, preRouteCount);

    const gert::StorageShape* indexListShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, indexListShape);
    const gert::StorageShape* dataShape = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, dataShape);
    const gert::StorageShape* cacheShape = context->GetInputShape(2);
    OP_CHECK_NULL_WITH_CONTEXT(context, cacheShape);
    const gert::StorageShape* tagShape = context->GetInputShape(3);
    OP_CHECK_NULL_WITH_CONTEXT(context, tagShape);

    auto indexDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, indexDesc);
    auto dataDesc = context->GetInputDesc(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, dataDesc);

    if (*preRouteCount <= 0 || !IsPowerOfTwo(*preRouteCount)) {
        OP_LOGE(context->GetNodeName(), "pre_route_count[%ld] should be power of 2.", *preRouteCount);
        return ge::GRAPH_FAILED;
    }

    if (dataShape->GetStorageShape().GetDimNum() != 2) {
        OP_LOGE(context->GetNodeName(), "data should be rank 2.");
        return ge::GRAPH_FAILED;
    }

    int64_t indexListLen = indexListShape->GetStorageShape().GetShapeSize();
    int64_t embeddingDim = dataShape->GetStorageShape().GetDim(1);
    int64_t tagSize = tagShape->GetStorageShape().GetShapeSize();
    int64_t cacheSize = cacheShape->GetStorageShape().GetShapeSize();

    if (embeddingDim <= 0 || tagSize <= 0) {
        OP_LOGE(context->GetNodeName(), "embedding_dim[%ld] or tag size[%ld] is invalid.", embeddingDim, tagSize);
        return ge::GRAPH_FAILED;
    }
    if (tagSize % WAY_NUMBER != 0) {
        OP_LOGE(context->GetNodeName(), "tag size[%ld] should be multiple of way_number[%ld].", tagSize, WAY_NUMBER);
        return ge::GRAPH_FAILED;
    }
    if (cacheSize != tagSize * embeddingDim) {
        OP_LOGE(context->GetNodeName(), "cache size[%ld] should equal tag size[%ld] * embedding_dim[%ld].",
                cacheSize, tagSize, embeddingDim);
        return ge::GRAPH_FAILED;
    }

    int64_t setNumber = tagSize / WAY_NUMBER;
    if (!IsPowerOfTwo(setNumber)) {
        OP_LOGE(context->GetNodeName(), "set_number[%ld] should be power of 2.", setNumber);
        return ge::GRAPH_FAILED;
    }

    int64_t dataBytes = DtypeBytes(dataDesc->GetDataType());
    if (dataBytes <= 0) {
        OP_LOGE(context->GetNodeName(), "data dtype[%d] is not supported.",
                static_cast<int32_t>(dataDesc->GetDataType()));
        return ge::GRAPH_FAILED;
    }
    int64_t indexBytes = DtypeBytes(indexDesc->GetDataType());
    if (indexBytes != 4 && indexBytes != 8) {
        OP_LOGE(context->GetNodeName(), "index_list dtype[%d] is not int32/int64.",
                static_cast<int32_t>(indexDesc->GetDataType()));
        return ge::GRAPH_FAILED;
    }

    LRUCacheV2TilingData tiling;
    tiling.set_setNumber(setNumber);
    tiling.set_wayNumber(WAY_NUMBER);
    tiling.set_embeddingDim(embeddingDim);
    tiling.set_embeddingBytes(embeddingDim * dataBytes);
    tiling.set_indexListLen(indexListLen);
    tiling.set_preRouteShift(Log2(*preRouteCount));
    tiling.set_indexInt64(indexBytes == 8 ? 1 : 0);

    context->SetTilingKey(0);
    context->SetBlockDim(1);

    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    int64_t tsBytes = AlignUp(setNumber * WAY_NUMBER * static_cast<int64_t>(sizeof(int64_t)) + sizeof(int64_t),
                             WS_ALIGN);
    size_t* workspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspace);
    workspace[0] = static_cast<size_t>(ASCENDC_TOOLS_WORKSPACE) + static_cast<size_t>(tsBytes);

    (void)compileInfo;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPrepareForLRUCacheV2(gert::TilingParseContext* context)
{
    auto* compileInfo = context->GetCompiledInfo<LRUCacheV2CompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);

    auto* platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    platform_ascendc::PlatformAscendC ascendcPlatform(platformInfo);
    compileInfo->coreNumAiv = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF((compileInfo->coreNumAiv == 0),
                OP_LOGE(context->GetNodeName(), "Failed to get valid coreNumAiv in TilingParse func."),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(LRUCacheV2).Tiling(TilingForLRUCacheV2).TilingParse<LRUCacheV2CompileInfo>(
    TilingPrepareForLRUCacheV2);
} // namespace optiling
