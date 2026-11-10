/**
 * Copyright (c) 2026 CANN Contributors.
 * This program is free software, you can redistribute it and/or modify it under
 * the terms and conditions of CANN Open Software License Agreement Version 2.0
 * (the "License"). Please refer to the License for details. You may not use
 * this file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON
 * AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS
 * FOR A PARTICULAR PURPOSE. See LICENSE in the root of the software repository
 * for the full text of the License.
 */
#ifndef CROSS_ENTROPY_LOSS_LSE_COMMON_H
#define CROSS_ENTROPY_LOSS_LSE_COMMON_H
#include "../op_kernel/arch35/cross_entropy_loss_tiling_data.h"
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "tiling/tiling_api.h"
#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>

namespace optiling::CeLossLse {
constexpr uint32_t IGNORE_ATTR = 1;
constexpr uint32_t RETURN_LOG_PROB_ATTR = 5;
constexpr uint32_t RETURN_LSE_ATTR = 6;
constexpr uint32_t INPUT_IS_LOG_PROB_ATTR = 4;
constexpr uint64_t TILE_LIMIT = 16384;
constexpr uint64_t UB_RESERVE = 4096;
constexpr uint64_t ALIGN_BYTES = 32;

inline bool GetBool(const gert::RuntimeAttrs* attrs, uint32_t index, bool defaultValue)
{
    const bool* value = attrs == nullptr || index >= attrs->GetAttrNum() ? nullptr : attrs->GetAttrPointer<bool>(index);
    return value == nullptr ? defaultValue : *value;
}

inline int64_t GetIgnore(const gert::RuntimeAttrs* attrs, uint32_t index)
{
    const int64_t* value = attrs == nullptr || index >= attrs->GetAttrNum() ? nullptr :
                                                                              attrs->GetAttrPointer<int64_t>(index);
    return value == nullptr ? -100 : *value;
}

inline bool ValidLogitsType(ge::DataType dtype)
{
    return dtype == ge::DT_FLOAT || dtype == ge::DT_BF16 || dtype == ge::DT_FLOAT16;
}

inline ge::graphStatus CheckMatrix(gert::TilingContext* context, uint32_t inputIndex, uint32_t targetIndex)
{
    const auto* input = context->GetInputShape(inputIndex);
    const auto* target = context->GetInputShape(targetIndex);
    const auto* inputDesc = context->GetInputDesc(inputIndex);
    const auto* targetDesc = context->GetInputDesc(targetIndex);
    OP_CHECK_NULL_WITH_CONTEXT(context, input);
    OP_CHECK_NULL_WITH_CONTEXT(context, target);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, targetDesc);
    const auto& shape = input->GetStorageShape();
    const auto& labels = target->GetStorageShape();
    OP_CHECK_IF(shape.GetDimNum() != 2 || labels.GetDimNum() != 1,
                OP_LOGE(context, "input must be [N,C], target must be [N]"), return ge::GRAPH_FAILED);
    const int64_t n = shape.GetDim(0);
    const int64_t c = shape.GetDim(1);
    OP_CHECK_IF(n < 0 || n > std::numeric_limits<int32_t>::max() || c < 0 || c > std::numeric_limits<int32_t>::max() ||
                    (n > 0 && c == 0) || labels.GetDim(0) != n,
                OP_LOGE(context, "invalid or mismatched input/target dimensions"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(!ValidLogitsType(inputDesc->GetDataType()) ||
                    (targetDesc->GetDataType() != ge::DT_INT32 && targetDesc->GetDataType() != ge::DT_INT64),
                OP_LOGE(context, "expected FP16/BF16/FP32 input and INT32/INT64 target"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

inline ge::graphStatus CheckVector(gert::TilingContext* context, uint32_t index, int64_t rows, bool output,
                                   bool optional = false)
{
    const auto* shape = output ? context->GetOutputShape(index) :
                                 (optional ? context->GetOptionalInputShape(index) : context->GetInputShape(index));
    const auto* desc = output ? context->GetOutputDesc(index) :
                                (optional ? context->GetOptionalInputDesc(index) : context->GetInputDesc(index));
    OP_CHECK_NULL_WITH_CONTEXT(context, shape);
    OP_CHECK_NULL_WITH_CONTEXT(context, desc);
    const auto& value = shape->GetStorageShape();
    OP_CHECK_IF(value.GetDimNum() != 1 || value.GetDim(0) != rows || desc->GetDataType() != ge::DT_FLOAT,
                OP_LOGE(context, "loss/LSE/upstream must be matching FP32 vectors"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

inline bool ForwardUsesLse(const gert::RuntimeAttrs* attrs)
{
    return !GetBool(attrs, RETURN_LOG_PROB_ATTR, true) || GetBool(attrs, RETURN_LSE_ATTR, false);
}

inline bool BackwardUsesLse(const gert::RuntimeAttrs* attrs) { return !GetBool(attrs, INPUT_IS_LOG_PROB_ATTR, true); }

inline ge::graphStatus CheckMode(const gert::RuntimeAttrs* attrs)
{
    if (attrs == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const char* reduction = attrs->GetAttrPointer<char>(0);
    const auto* smoothing = attrs->GetAttrPointer<float>(2);
    const auto* zscale = attrs->GetAttrPointer<float>(3);
    return reduction != nullptr && std::string(reduction) == "none" && smoothing != nullptr && *smoothing == 0.0f &&
                   zscale != nullptr && *zscale == 0.0f ?
               ge::GRAPH_SUCCESS :
               ge::GRAPH_FAILED;
}

inline ge::graphStatus CheckA5(gert::TilingContext* context)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, context->GetPlatformInfo());
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    OP_CHECK_IF(platform.GetSocVersion() != platform_ascendc::SocVersion::ASCEND950,
                OP_LOGE(context, "CE LSE mode supports Ascend950 only"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

inline ge::graphStatus FillTiling(gert::TilingContext* context, uint32_t inputIndex, uint32_t ignoreAttr)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, context->GetPlatformInfo());
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const int64_t cores = platform.GetCoreNumAiv();
    uint64_t ubSize = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(cores <= 0 || ubSize <= UB_RESERVE, OP_LOGE(context, "invalid vector-core count or UB size"),
                return ge::GRAPH_FAILED);
    auto* data = context->GetTilingData<CrossEntropyLossRegBaseTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, data);
    *data = {};
    const auto& shape = context->GetInputShape(inputIndex)->GetStorageShape();
    const int64_t n = shape.GetDim(0);
    const int64_t c = shape.GetDim(1);
    const uint64_t bytes = context->GetInputDesc(inputIndex)->GetDataType() == ge::DT_FLOAT ? 4 : 2;
    // Original BigC: two input tiles, one FP32 output tile and one FP32 temporary
    // tile.
    const uint64_t elementBytes = 2 * bytes + 8;
    const uint64_t alignment = ALIGN_BYTES / bytes;
    const uint64_t capacity = (ubSize - UB_RESERVE) / elementBytes / alignment * alignment;
    const uint64_t cap = bytes == 4 ? TILE_LIMIT / 2 : TILE_LIMIT;
    const uint64_t tile = std::min(cap, capacity);
    OP_CHECK_IF(tile < 128, OP_LOGE(context, "UB is too small for CE LSE"), return ge::GRAPH_FAILED);
    data->realCoreNum = std::max<int64_t>(1, std::min(n, cores));
    data->frontCoreNum = n % data->realCoreNum;
    data->frontCoreNSize = n / data->realCoreNum;
    const int64_t front = data->frontCoreNSize + 1;
    const int64_t tail = data->frontCoreNSize;
    data->onceNSize = std::min<int64_t>(64, front);
    data->onceNSizeT = std::max<int64_t>(1, std::min<int64_t>(64, tail));
    data->nLoopTimesB = (front + data->onceNSize - 1) / data->onceNSize;
    data->nLoopTimesT = (tail + data->onceNSizeT - 1) / data->onceNSizeT;
    data->nTailNumB = front % data->onceNSize;
    data->nTailNumT = tail % data->onceNSizeT;
    data->ignoreIndex = GetIgnore(context->GetAttrs(), ignoreAttr);
    data->C = c;
    data->cOnceNum = tile;
    data->cLoopTimes = (c + tile - 1) / tile;
    data->cOnceNumTail = c % tile;
    int64_t power = 1;
    while (power * 2 <= data->cLoopTimes) {
        power *= 2;
    }
    data->kTimes = power;
    data->kTimesTail = data->cLoopTimes - power;
    // Match the original pairwise-reduction cache indexing.
    uint64_t value = (static_cast<uint64_t>(power) - 1) ^ static_cast<uint64_t>(power);
    data->cacheStart = -1;
    while (value != 0) {
        data->cacheStart += value & 1;
        value >>= 1;
    }
    data->db = 2;
    data->labelSmooth1 = 1.0f;
    data->labelSmoothC = 0.0f;
    context->SetBlockDim(n == 0 ? 1 : data->realCoreNum);
    auto* workspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspace);
    workspace[0] = platform.GetLibApiWorkSpaceSize();
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling::CeLossLse
#endif
