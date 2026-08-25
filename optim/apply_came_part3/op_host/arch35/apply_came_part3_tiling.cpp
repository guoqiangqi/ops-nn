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
 * \file apply_came_part3_tiling.cpp
 * \brief ApplyCamePart3 arch35 tiling implementation.
 */
#include "apply_came_part3_tiling.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <numeric>
#include <securec.h>
#include <string>

#include "graph/utils/type_utils.h"
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "util/shape_util.h"
#include "../../op_kernel/arch35/apply_came_part3_tiling_data.h"

namespace optiling {
namespace {
constexpr size_t INPUT_U = 0;
constexpr size_t INPUT_M = 1;
constexpr size_t INPUT_EPS = 2;
constexpr size_t INPUT_BETA1 = 3;
constexpr size_t INPUT_CLIP_THRESHOLD = 4;
constexpr size_t INPUT_SUM_SQUARE_U = 5;
constexpr size_t INPUT_GLOBAL_SHAPE = 6;
constexpr size_t OUTPUT_M = 0;
constexpr size_t OUTPUT_R = 1;
constexpr size_t OUTPUT_C = 2;
constexpr size_t OUTPUT_RC = 3;
constexpr size_t ATTR_USE_FIRST_MOMENT = 0;
constexpr size_t MIN_REQUIRED_INPUTS = 6;
constexpr uint64_t UB_RESERVED_BYTES = 4UL * 1024UL;
constexpr size_t SYS_WORKSPACE_BYTES = 16UL * 1024UL * 1024UL;
constexpr int64_t VECTOR_ELEMENTS_FP32 = 64;
constexpr int64_t FP32_BLOCK_ELEMENTS = 8;

bool CheckedAddSize(size_t lhs, size_t rhs, size_t& out)
{
    if (lhs > std::numeric_limits<size_t>::max() - rhs) {
        return false;
    }
    out = lhs + rhs;
    return true;
}

bool CheckedMulSize(size_t lhs, size_t rhs, size_t& out)
{
    if (lhs != 0 && rhs > std::numeric_limits<size_t>::max() / lhs) {
        return false;
    }
    out = lhs * rhs;
    return true;
}

bool AlignUp(int64_t value, int64_t alignment, int64_t& out)
{
    if (value <= 0 || alignment <= 0) {
        return false;
    }
    const int64_t remainder = value % alignment;
    const int64_t increment = remainder == 0 ? 0 : alignment - remainder;
    if (value > std::numeric_limits<int64_t>::max() - increment) {
        return false;
    }
    out = value + increment;
    return true;
}

bool CeilDiv(int64_t value, int64_t divisor, int64_t& out)
{
    if (value <= 0 || divisor <= 0 || value > std::numeric_limits<int64_t>::max() - divisor + 1) {
        return false;
    }
    out = (value + divisor - 1) / divisor;
    return true;
}

bool IsMomentDtype(ge::DataType dtype)
{
    return dtype == ge::DT_FLOAT || dtype == ge::DT_FLOAT16 || dtype == ge::DT_BF16;
}

int64_t DtypeBytes(ge::DataType dtype)
{
    return dtype == ge::DT_FLOAT ? static_cast<int64_t>(sizeof(float)) : static_cast<int64_t>(sizeof(uint16_t));
}

ge::graphStatus CheckRankAndShape(gert::TilingContext* context, const gert::Shape& shape, const char* name, size_t rank,
                                  int64_t dim0 = -1, int64_t dim1 = -1)
{
    if (shape.GetDimNum() != rank) {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), name,
                                                 std::to_string(shape.GetDimNum()).c_str(),
                                                 (std::string(name) + " has an invalid rank").c_str());
        return ge::GRAPH_FAILED;
    }
    if ((rank > 0 && dim0 >= 0 && shape.GetDim(0) != dim0) || (rank > 1 && dim1 >= 0 && shape.GetDim(1) != dim1)) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context->GetNodeName(), name, Ops::Base::ToString(shape).c_str(),
                                              (std::string(name) + " has an invalid shape").c_str());
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CheckDtypes(gert::TilingContext* context, bool hasGlobalShape, ge::DataType& momentDtype)
{
    auto uDesc = context->GetInputDesc(INPUT_U);
    OP_CHECK_NULL_WITH_CONTEXT(context, uDesc);
    auto mDesc = context->GetInputDesc(INPUT_M);
    OP_CHECK_NULL_WITH_CONTEXT(context, mDesc);
    momentDtype = mDesc->GetDataType();
    if (uDesc->GetDataType() != ge::DT_FLOAT) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context->GetNodeName(), "u",
                                              ge::TypeUtils::DataTypeToSerialString(uDesc->GetDataType()).c_str(),
                                              "u should be float32");
        return ge::GRAPH_FAILED;
    }
    if (!IsMomentDtype(momentDtype)) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context->GetNodeName(), "m",
                                              ge::TypeUtils::DataTypeToSerialString(momentDtype).c_str(),
                                              "m should be float16, float32 or bfloat16");
        return ge::GRAPH_FAILED;
    }
    constexpr const char* kScalarNames[] = {"eps", "beta1", "clip_threshold", "sum_square_u"};
    for (size_t index = INPUT_EPS; index <= INPUT_SUM_SQUARE_U; ++index) {
        auto desc = context->GetInputDesc(index);
        OP_CHECK_NULL_WITH_CONTEXT(context, desc);
        if (desc->GetDataType() != ge::DT_FLOAT) {
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context->GetNodeName(), kScalarNames[index - INPUT_EPS],
                                                  ge::TypeUtils::DataTypeToSerialString(desc->GetDataType()).c_str(),
                                                  "dtype should be float32");
            return ge::GRAPH_FAILED;
        }
    }
    if (hasGlobalShape) {
        auto desc = context->GetInputDesc(INPUT_GLOBAL_SHAPE);
        OP_CHECK_NULL_WITH_CONTEXT(context, desc);
        if (desc->GetDataType() != ge::DT_INT64) {
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context->GetNodeName(), "global_shape",
                                                  ge::TypeUtils::DataTypeToSerialString(desc->GetDataType()).c_str(),
                                                  "dtype should be int64");
            return ge::GRAPH_FAILED;
        }
    }

    auto mOutDesc = context->GetOutputDesc(OUTPUT_M);
    OP_CHECK_NULL_WITH_CONTEXT(context, mOutDesc);
    if (mOutDesc->GetDataType() != momentDtype) {
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(context->GetNodeName(), "input m and output m",
                                               (ge::TypeUtils::DataTypeToSerialString(momentDtype) + " and " +
                                                ge::TypeUtils::DataTypeToSerialString(mOutDesc->GetDataType()))
                                                   .c_str(),
                                               "output m should have the same dtype as input m");
        return ge::GRAPH_FAILED;
    }
    constexpr const char* kOutputNames[] = {"sum_u_r", "sum_u_c", "sum_u_rc"};
    for (size_t index = OUTPUT_R; index <= OUTPUT_RC; ++index) {
        auto desc = context->GetOutputDesc(index);
        OP_CHECK_NULL_WITH_CONTEXT(context, desc);
        if (desc->GetDataType() != ge::DT_FLOAT) {
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context->GetNodeName(), kOutputNames[index - OUTPUT_R],
                                                  ge::TypeUtils::DataTypeToSerialString(desc->GetDataType()).c_str(),
                                                  "dtype should be float32");
            return ge::GRAPH_FAILED;
        }
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GetPlatform(gert::TilingContext* context, int64_t& coreNum, uint64_t& ubSize)
{
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto platform = platform_ascendc::PlatformAscendC(platformInfo);
    coreNum = static_cast<int64_t>(platform.GetCoreNumAiv());
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    if (coreNum <= 0 || ubSize <= UB_RESERVED_BYTES) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "platform", "invalid",
                                              "AIV core num and usable UB size should be positive");
        return ge::GRAPH_FAILED;
    }
    coreNum = std::min<int64_t>(coreNum, APPLY_CAME_PART3_MAX_CORE_NUM);
    return ge::GRAPH_SUCCESS;
}
} // namespace

static ge::graphStatus TilingForApplyCamePart3(gert::TilingContext* context)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, context);
    if (context->GetComputeNodeInputNum() < MIN_REQUIRED_INPUTS) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "input count", "less than 6",
                                              "ApplyCamePart3 requires six inputs and one optional input");
        return ge::GRAPH_FAILED;
    }

    auto uShapePtr = context->GetInputShape(INPUT_U);
    OP_CHECK_NULL_WITH_CONTEXT(context, uShapePtr);
    auto mShapePtr = context->GetInputShape(INPUT_M);
    OP_CHECK_NULL_WITH_CONTEXT(context, mShapePtr);
    const gert::Shape& uShape = uShapePtr->GetStorageShape();
    const gert::Shape& mShape = mShapePtr->GetStorageShape();
    if (CheckRankAndShape(context, uShape, "u", 2) != ge::GRAPH_SUCCESS ||
        CheckRankAndShape(context, mShape, "m", 2) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    const int64_t n = uShape.GetDim(0);
    const int64_t m = uShape.GetDim(1);
    if (n <= 0 || m <= 0 || mShape.GetDim(0) != n || mShape.GetDim(1) != m) {
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
            context->GetNodeName(), "u and m",
            (Ops::Base::ToString(uShape) + " and " + Ops::Base::ToString(mShape)).c_str(),
            "u and m should have the same non-empty rank-2 shape");
        return ge::GRAPH_FAILED;
    }

    constexpr const char* kScalarNames[] = {"eps", "beta1", "clip_threshold", "sum_square_u"};
    for (size_t index = INPUT_EPS; index <= INPUT_SUM_SQUARE_U; ++index) {
        auto shape = context->GetInputShape(index);
        OP_CHECK_NULL_WITH_CONTEXT(context, shape);
        if (CheckRankAndShape(context, shape->GetStorageShape(), kScalarNames[index - INPUT_EPS], 1, 1) !=
            ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
    }

    auto globalShapePtr = context->GetOptionalInputShape(INPUT_GLOBAL_SHAPE);
    const bool hasGlobalShape = globalShapePtr != nullptr;
    if (hasGlobalShape &&
        CheckRankAndShape(context, globalShapePtr->GetStorageShape(), "global_shape", 1, 2) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    auto mOutShape = context->GetOutputShape(OUTPUT_M);
    OP_CHECK_NULL_WITH_CONTEXT(context, mOutShape);
    auto rowOutShape = context->GetOutputShape(OUTPUT_R);
    OP_CHECK_NULL_WITH_CONTEXT(context, rowOutShape);
    auto colOutShape = context->GetOutputShape(OUTPUT_C);
    OP_CHECK_NULL_WITH_CONTEXT(context, colOutShape);
    auto totalOutShape = context->GetOutputShape(OUTPUT_RC);
    OP_CHECK_NULL_WITH_CONTEXT(context, totalOutShape);
    if (CheckRankAndShape(context, mOutShape->GetStorageShape(), "output m", 2, n, m) != ge::GRAPH_SUCCESS ||
        CheckRankAndShape(context, rowOutShape->GetStorageShape(), "sum_u_r", 1, n) != ge::GRAPH_SUCCESS ||
        CheckRankAndShape(context, colOutShape->GetStorageShape(), "sum_u_c", 1, m) != ge::GRAPH_SUCCESS ||
        CheckRankAndShape(context, totalOutShape->GetStorageShape(), "sum_u_rc", 1, 1) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    ge::DataType momentDtype = ge::DT_UNDEFINED;
    if (CheckDtypes(context, hasGlobalShape, momentDtype) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    int64_t coreNum = 0;
    uint64_t ubSize = 0;
    if (GetPlatform(context, coreNum, ubSize) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    const uint32_t splitMode = n >= m ? APPLY_CAME_PART3_SPLIT_ROW : APPLY_CAME_PART3_SPLIT_COL;
    const int64_t splitAxis = splitMode == APPLY_CAME_PART3_SPLIT_ROW ? n : m;
    const int64_t partialAxis = splitMode == APPLY_CAME_PART3_SPLIT_ROW ? m : n;
    const int64_t momentBlockElements = 32 / DtypeBytes(momentDtype);
    const int64_t splitAlignment = splitMode == APPLY_CAME_PART3_SPLIT_ROW ?
                                       momentBlockElements / std::gcd(m, momentBlockElements) :
                                       momentBlockElements;
    int64_t splitFactorRaw = 0;
    int64_t splitFactor = 0;
    if (!CeilDiv(splitAxis, coreNum, splitFactorRaw) || !AlignUp(splitFactorRaw, splitAlignment, splitFactor)) {
        OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(context->GetNodeName(), "u", "invalid shape size",
                                                  "failed to calculate aligned multi-core split");
        return ge::GRAPH_FAILED;
    }
    int64_t usedCoreNum = 0;
    if (!CeilDiv(splitAxis, splitFactor, usedCoreNum)) {
        OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(context->GetNodeName(), "u", "invalid shape size",
                                                  "failed to calculate used core num");
        return ge::GRAPH_FAILED;
    }

    size_t flatElementCount = 0;
    int64_t flatSplitRaw = 0;
    int64_t flatSplitFactor = 0;
    if (!CheckedMulSize(static_cast<size_t>(n), static_cast<size_t>(m), flatElementCount) ||
        flatElementCount > static_cast<size_t>(std::numeric_limits<int64_t>::max()) ||
        !CeilDiv(static_cast<int64_t>(flatElementCount), usedCoreNum, flatSplitRaw) ||
        !AlignUp(flatSplitRaw, momentBlockElements, flatSplitFactor)) {
        OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(context->GetNodeName(), "u", "invalid shape size",
                                                  "failed to calculate flattened reduction split");
        return ge::GRAPH_FAILED;
    }

    int64_t partialStride = 0;
    int64_t mergeFactorRaw = 0;
    int64_t mergeFactor = 0;
    if (!AlignUp(partialAxis, FP32_BLOCK_ELEMENTS, partialStride) ||
        !CeilDiv(partialAxis, usedCoreNum, mergeFactorRaw) ||
        !AlignUp(mergeFactorRaw, FP32_BLOCK_ELEMENTS, mergeFactor)) {
        OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(context->GetNodeName(), "reduction output", "invalid shape size",
                                                  "failed to calculate aligned reduction layout");
        return ge::GRAPH_FAILED;
    }

    const int64_t dtypeBytes = DtypeBytes(momentDtype);
    const int64_t bytesPerElement = 3 * static_cast<int64_t>(sizeof(float)) + 2 * dtypeBytes;
    const int64_t maxUbElements = static_cast<int64_t>(ubSize - UB_RESERVED_BYTES) / bytesPerElement;
    const int64_t ubFactor = (maxUbElements / VECTOR_ELEMENTS_FP32) * VECTOR_ELEMENTS_FP32;
    if (ubFactor < VECTOR_ELEMENTS_FP32) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "UB size", std::to_string(ubSize).c_str(),
                                              "UB is insufficient for one RegBase vector tile");
        return ge::GRAPH_FAILED;
    }

    size_t partialElements = 0;
    size_t globalElements = 0;
    size_t userElements = 0;
    size_t userBytes = 0;
    size_t workspaceBytes = 0;
    if (!CheckedMulSize(static_cast<size_t>(usedCoreNum), static_cast<size_t>(partialStride), partialElements) ||
        !CheckedMulSize(static_cast<size_t>(usedCoreNum), static_cast<size_t>(APPLY_CAME_PART3_WS_SLOT_ELEMENTS),
                        globalElements) ||
        !CheckedAddSize(partialElements, globalElements, userElements) ||
        !CheckedMulSize(userElements, sizeof(float), userBytes) ||
        !CheckedAddSize(SYS_WORKSPACE_BYTES, userBytes, workspaceBytes) ||
        partialElements > static_cast<size_t>(std::numeric_limits<int64_t>::max())) {
        OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(context->GetNodeName(), "workspace", "overflow",
                                                  "workspace size should fit size_t and int64");
        return ge::GRAPH_FAILED;
    }

    auto tiling = context->GetTilingData<ApplyCamePart3TilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    if (memset_s(tiling, sizeof(*tiling), 0, sizeof(*tiling)) != EOK) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "tiling", "memset_s failed",
                                              "failed to initialize tiling data");
        return ge::GRAPH_FAILED;
    }
    tiling->n = n;
    tiling->m = m;
    tiling->usedCoreNum = usedCoreNum;
    tiling->splitFactor = splitFactor;
    tiling->mergeFactor = mergeFactor;
    tiling->partialStride = partialStride;
    tiling->globalPartialOffset = static_cast<int64_t>(partialElements);
    tiling->ubFactor = ubFactor;
    tiling->flatSplitFactor = flatSplitFactor;
    tiling->splitMode = splitMode;
    tiling->hasGlobalShape = hasGlobalShape ? 1U : 0U;
    auto attrs = context->GetAttrs();
    const bool* useFirstMoment = attrs == nullptr ? nullptr : attrs->GetAttrPointer<bool>(ATTR_USE_FIRST_MOMENT);
    tiling->useFirstMoment = useFirstMoment != nullptr && *useFirstMoment ? 1U : 0U;

    auto workspaces = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspaces);
    workspaces[0] = workspaceBytes;
    context->SetBlockDim(static_cast<uint32_t>(usedCoreNum));
    context->SetScheduleMode(1);
    context->SetTilingKey(0);
    OP_LOGD(context->GetNodeName(),
            "ApplyCamePart3 tiling: shape=[%ld,%ld], mode=%u, cores=%ld, split=%ld, merge=%ld, partial=%ld, "
            "ub=%ld, flat_split=%ld, workspace=%zu, global=%u, moment=%u",
            n, m, splitMode, usedCoreNum, splitFactor, mergeFactor, partialStride, ubFactor, flatSplitFactor,
            workspaceBytes, tiling->hasGlobalShape, tiling->useFirstMoment);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPrepareForApplyCamePart3(gert::TilingParseContext* context)
{
    (void)context;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(ApplyCamePart3)
    .Tiling(TilingForApplyCamePart3)
    .TilingParse<ApplyCamePart3CompileInfo>(TilingPrepareForApplyCamePart3);
} // namespace optiling
