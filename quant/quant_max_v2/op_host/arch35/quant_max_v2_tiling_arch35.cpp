/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "quant_max_v2_tiling_arch35.h"
#include <algorithm>
#include <numeric>
#include <cmath>
#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../../op_kernel/arch35/quant_max_v2_tiling_data.h"
#include "../../op_kernel/arch35/quant_max_v2_struct.h"
#include "atvoss/broadcast/broadcast_tiling.h"

using namespace Ops::Base;
using namespace QuantMaxV2Op;
using namespace gert;

namespace optiling {
constexpr size_t INPUT_X_INDEX = 0;
constexpr size_t INPUT_SCALE_INDEX = 1;
constexpr size_t INPUT_GROUP_LIST_INDEX = 2;
constexpr size_t ATTR_ROUND_MODE_INDEX = 0;
constexpr size_t ATTR_DST_TYPE_INDEX = 1;
constexpr size_t ATTR_DST_TYPE_MAX_INDEX = 2;
constexpr size_t OUTPUT_Y_INDEX = 0;
constexpr size_t OUTPUT_AMAX_INDEX = 1;
constexpr size_t OUTPUT_Y_SCALE_INDEX = 2;
constexpr size_t BYTES_OF_INPUT_SCALE_TYPE = 4;
constexpr size_t BYTES_OF_INPUT_GROUP_LIST_TYPE = 8;
constexpr size_t BYTES_OF_TMP_AMAX_TYPE = 4;
constexpr int64_t ALIGN_BYTES = 32;
constexpr int64_t VREG_BYTES = 256;
constexpr int64_t FLOAT_ALIGN_ELEM = 8; // groupStride float alignment
constexpr int64_t MAX_GROUP_NUM = 384;
constexpr float DST_TYPE_MAX_LIMIT = 32768.0f;
constexpr size_t FIRST_DIM = 0;
constexpr int64_t DEFAULT_BASE_LEN = 128;
constexpr int64_t BUFF_NUM = 2;
constexpr size_t SYNC_RESERVE_BYTES = 1024 * 1024;
constexpr int64_t MERGE_SLAB_WORKSPACE_FLOATS = 8; // N-1: [8][groupStride] slab-max area
constexpr int64_t MIN_ELEMENTS_PER_VECTOR_CORE = 16384;

ge::graphStatus QuantMaxV2Regbase::DoTiling()
{
    // The callees are the first reporters (typed EZ codes via
    // OP_LOGE_FOR_INVALID_*); this wrapper only logs and passes the original
    // rc through, avoiding a duplicate generic report (ERR-3).
    int32_t ret = static_cast<int32_t>(GetPlatform());
    OP_CHECK_IF(ret != 0,
                OP_LOGE_WITHOUT_REPORT(context_->GetNodeName(), "DoQuantMaxV2Tiling GetPlatform Failed, rc:%d.", ret),
                return static_cast<ge::graphStatus>(ret));
    ret = static_cast<int32_t>(GetOpParam());
    OP_CHECK_IF(ret != 0,
                OP_LOGE_WITHOUT_REPORT(context_->GetNodeName(), "DoQuantMaxV2Tiling GetOpParam Failed, rc:%d.", ret),
                return static_cast<ge::graphStatus>(ret));

    ret = static_cast<int32_t>(CalcTiling());
    OP_CHECK_IF(ret != 0,
                OP_LOGE_WITHOUT_REPORT(context_->GetNodeName(), "DoQuantMaxV2Tiling CalcTiling Failed, rc:%d.", ret),
                return static_cast<ge::graphStatus>(ret));
    CalcTilingKey();
    return WriteTilingData();
}

ge::graphStatus QuantMaxV2Regbase::GetPlatform()
{
    OP_LOGD(context_->GetNodeName(), "Enter arch3510 QuantMaxV2Tiling");
    fe::PlatFormInfos* platformInfoPtr = context_->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context_, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);

    uint32_t coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF((static_cast<int32_t>(coreNum) <= 0), OP_LOGE(context_->GetNodeName(), "Failed to get core num."),
                return ge::GRAPH_FAILED);

    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF((static_cast<int64_t>(ubSize) <= 0), OP_LOGE(context_->GetNodeName(), "Failed to get ub size."),
                return ge::GRAPH_FAILED);

    coreNum_ = static_cast<int64_t>(coreNum);
    ubSize_ = ubSize;

    sysWorkspaceSize_ = ascendcPlatform.GetLibApiWorkSpaceSize();

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus QuantMaxV2Regbase::CheckDtype()
{
    auto xInputDesc = context_->GetInputDesc(INPUT_X_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, xInputDesc);
    xDtype_ = xInputDesc->GetDataType();
    OP_CHECK_IF(xDtype_ != ge::DT_FLOAT16 && xDtype_ != ge::DT_FLOAT && xDtype_ != ge::DT_BF16,
                OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                    context_->GetNodeName(), "x", ge::TypeUtils::DataTypeToSerialString(xDtype_).c_str(),
                    "The dtype of x must be within the range [DT_FLOAT16, DT_FLOAT, DT_BF16]"),
                return ge::GRAPH_FAILED);

    auto scaleInputDesc = context_->GetOptionalInputDesc(INPUT_SCALE_INDEX);
    hasScale_ = scaleInputDesc != nullptr;
    if (hasScale_) {
        scaleDtype_ = scaleInputDesc->GetDataType();
        OP_CHECK_IF(scaleDtype_ != ge::DT_FLOAT,
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context_->GetNodeName(), "scale",
                                                          Ops::Base::ToString(scaleDtype_).c_str(),
                                                          "The dtype of scale must be FLOAT"),
                    return ge::GRAPH_FAILED);
    }
    auto groupListInputDesc = context_->GetOptionalInputDesc(INPUT_GROUP_LIST_INDEX);
    hasGroupList_ = groupListInputDesc != nullptr;
    if (hasGroupList_) {
        groupListDtype_ = groupListInputDesc->GetDataType();
        OP_CHECK_IF(groupListDtype_ != ge::DT_INT64,
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context_->GetNodeName(), "group_list",
                                                          Ops::Base::ToString(groupListDtype_).c_str(),
                                                          "The dtype of group_list must be INT64"),
                    return ge::GRAPH_FAILED);
    }
    auto yOutputDesc = context_->GetOutputDesc(OUTPUT_Y_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, yOutputDesc);
    yDtype_ = yOutputDesc->GetDataType();
    OP_CHECK_IF(yDtype_ != ge::DT_HIFLOAT8 && yDtype_ != ge::DT_FLOAT8_E5M2 && yDtype_ != ge::DT_FLOAT8_E4M3FN,
                OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                    context_->GetNodeName(), "y", ge::TypeUtils::DataTypeToSerialString(yDtype_).c_str(),
                    "The dtype of y must be within the range [DT_HIFLOAT8, DT_FLOAT8_E5M2, DT_FLOAT8_E4M3FN]"),
                return ge::GRAPH_FAILED);

    auto amaxOutputDesc = context_->GetOutputDesc(OUTPUT_AMAX_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, amaxOutputDesc);
    amaxDtype_ = amaxOutputDesc->GetDataType();
    OP_CHECK_IF(
        amaxDtype_ != xDtype_,
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context_->GetNodeName(), "amax", Ops::Base::ToString(amaxDtype_).c_str(),
                                              "The dtype of amax must be the same as x"),
        return ge::GRAPH_FAILED);

    auto yScaleOutputDesc = context_->GetOutputDesc(OUTPUT_Y_SCALE_INDEX);
    // y_scale is optional: absent for static quantization, FLOAT when present.
    if (yScaleOutputDesc != nullptr) {
        OP_CHECK_IF(yScaleOutputDesc->GetDataType() != ge::DT_FLOAT,
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context_->GetNodeName(), "y_scale",
                                                          Ops::Base::ToString(yScaleOutputDesc->GetDataType()).c_str(),
                                                          "The dtype of y_scale must be FLOAT"),
                    return ge::GRAPH_FAILED);
    }

    dtypeSizeX_ = ge::GetSizeByDataType(xDtype_);
    dtypeSizeY_ = ge::GetSizeByDataType(yDtype_);

    return ge::GRAPH_SUCCESS;
}

RoundMode QuantMaxV2Regbase::GetRoundMode(const std::string& roundMode)
{
    if (dstType_ == ge::DT_FLOAT8_E5M2 || dstType_ == ge::DT_FLOAT8_E4M3FN) {
        if (roundMode == "rint") {
            return RoundMode::MODE_RINT;
        }
        errorMsg_ = "round_mode only supports 'rint' for float8_e5m2/float8_e4m3fn.";
        return RoundMode::MODE_UNDEFINED;
    }

    if (dstType_ == ge::DT_HIFLOAT8) {
        if (roundMode == "round") {
            return RoundMode::MODE_ROUND;
        } else if (roundMode == "hybrid") {
            return RoundMode::MODE_HYBRID;
        }
        errorMsg_ = "round_mode only supports 'round' and 'hybrid' for hifloat8.";
        return RoundMode::MODE_UNDEFINED;
    }
    return RoundMode::MODE_UNDEFINED;
}

ge::graphStatus QuantMaxV2Regbase::CheckAttrs()
{
    auto* attrs = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, attrs);
    const char* roundMode = attrs->GetAttrPointer<char>(ATTR_ROUND_MODE_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, roundMode);
    // Int attrs are 8-byte; reading through int32_t* would be a 4-byte
    // dereference of an 8-byte slot (TOPK-5). The member stays int64_t to
    // match def.cpp's .Int() and the infershape side.
    const int64_t* dstType = attrs->GetAttrPointer<int64_t>(ATTR_DST_TYPE_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, dstType);
    dstType_ = *dstType;

    if (dstType_ != ge::DT_HIFLOAT8 && dstType_ != ge::DT_FLOAT8_E5M2 && dstType_ != ge::DT_FLOAT8_E4M3FN) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            context_->GetNodeName(), "dstType", ToString(static_cast<ge::DataType>(dstType_)).c_str(),
            "dstType is invalid, must be DT_HIFLOAT8/DT_FLOAT8_E5M2/DT_FLOAT8_E4M3FN");
        return ge::GRAPH_FAILED;
    }
    if (dstType_ != yDtype_) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "dstType",
                                              ToString(static_cast<ge::DataType>(dstType_)).c_str(),
                                              "dstType must be equal to output y dtype");
        return ge::GRAPH_FAILED;
    }

    const float* dstTypeMax = attrs->GetAttrPointer<float>(ATTR_DST_TYPE_MAX_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, dstTypeMax);
    dstTypeMax_ = *dstTypeMax;
    OP_CHECK_IF(dstTypeMax_ < 0.0f || dstTypeMax_ > DST_TYPE_MAX_LIMIT || !std::isfinite(dstTypeMax_),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "dst_type_max",
                                                      std::to_string(dstTypeMax_).c_str(),
                                                      "dst_type_max must be finite and in [0.0, 32768.0]"),
                return ge::GRAPH_FAILED);
    // Authoritative-golden semantics (group_quant_golden.py, ReadMe pitfall 8):
    // the passed dst_type_max takes effect only for HiF8; for the FP8 types it
    // is ignored and the type's own maximum finite value is used — the spec
    // upper bound (32768) cannot even reach E5M2's max (57344), and callers
    // habitually pass the HiF8 default (15.0) for every dtype. The override is
    // unconditional here; in static mode dstTypeMax_ is not consumed by the
    // kernel (scale comes from xScale), matching the golden's dynamic-only
    // override exactly.
    if (dstType_ == ge::DT_FLOAT8_E5M2) {
        dstTypeMax_ = 57344.0f; // 1.75 * 2^15
    } else if (dstType_ == ge::DT_FLOAT8_E4M3FN) {
        dstTypeMax_ = 448.0f; // 1.75 * 2^8
    }
    std::string roundModeStr = roundMode;
    roundMode_ = GetRoundMode(roundModeStr);
    OP_CHECK_IF(
        (roundMode_ == RoundMode::MODE_UNDEFINED),
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "roundMode", roundMode, errorMsg_.c_str()),
        return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus QuantMaxV2Regbase::CheckShape(const gert::Shape& xShape, const gert::Shape* scaleShape,
                                              const gert::Shape* groupListShape, const gert::Shape& yShape,
                                              const gert::Shape& amaxShape, const gert::Shape* yScaleShape) const
{
    OP_CHECK_IF(xShape.GetDimNum() < 2 || xShape.GetDimNum() > 8,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context_->GetNodeName(), "x",
                                                         std::to_string(xShape.GetDimNum()).c_str(),
                                                         "The dim num of x must be in range [2, 8]"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        xShape != yShape,
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(context_->GetNodeName(), "y", Ops::Base::ToString(yShape).c_str(),
                                               "The shape of y must be the same as x"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(groupListShape != nullptr && groupListShape->GetDimNum() != 1,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context_->GetNodeName(), "group_list",
                                                         std::to_string(groupListShape->GetDimNum()).c_str(),
                                                         "group_list must be rank one"),
                return ge::GRAPH_FAILED);
    const int64_t groups = groupListShape == nullptr ? 1 : groupListShape->GetDim(0);
    OP_CHECK_IF(groups < 1 || groups > MAX_GROUP_NUM,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "groups", std::to_string(groups).c_str(),
                                                      "group count must be in [1, 384]"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(scaleShape != nullptr && scaleShape->GetDimNum() != 1,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context_->GetNodeName(), "scale",
                                                         std::to_string(scaleShape->GetDimNum()).c_str(),
                                                         "scale must be rank one [num_groups]"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(scaleShape != nullptr && scaleShape->GetDim(0) != groups,
                OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(context_->GetNodeName(), "scale",
                                                          std::to_string(scaleShape->GetDim(0)).c_str(),
                                                          "the size of scale must equal the group count"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(amaxShape.GetDimNum() != 1,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context_->GetNodeName(), "amax",
                                                         std::to_string(amaxShape.GetDimNum()).c_str(),
                                                         "amax must be rank one [num_groups]"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(amaxShape.GetDim(0) != groups,
                OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(context_->GetNodeName(), "amax",
                                                          std::to_string(amaxShape.GetDim(0)).c_str(),
                                                          "the size of amax must equal the group count"),
                return ge::GRAPH_FAILED);
    // y_scale is optional (absent for static quantization) but mandatory in
    // dynamic mode: reject a missing y_scale when no x scale is provided.
    OP_CHECK_IF(
        yScaleShape == nullptr ? !hasScale_ :
                                 (yScaleShape->GetDimNum() != 1 || yScaleShape->GetDim(0) != (hasScale_ ? 0 : groups)),
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "y_scale",
                                              yScaleShape == nullptr ? "nullptr" : "[wrong size]",
                                              "y_scale must be [num_groups] in dynamic mode and absent in static mode"),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

void QuantMaxV2Regbase::MergeInputShape(const gert::Shape& input)
{
    int64_t shape0 = 1;
    int64_t shape1 = 1;

    for (size_t idx = 1; idx < input.GetDimNum(); ++idx) {
        shape1 = shape1 * input.GetDim(idx);
    }

    dim1_ = shape1;

    for (size_t idx = 0; idx < input.GetDimNum(); ++idx) {
        shape0 = shape0 * input.GetDim(idx);
    }

    xInputShape_.SetDimNum(1);
    xInputShape_.SetDim(FIRST_DIM, shape0);
    OP_LOGI(context_->GetNodeName(), "merged shape:%ld", shape0);
}

ge::graphStatus QuantMaxV2Regbase::GetOpParam()
{
    auto xInput = context_->GetInputShape(INPUT_X_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, xInput);
    const gert::Shape& xInputShape = Ops::Base::EnsureNotScalar(xInput->GetStorageShape());

    auto scaleInput = context_->GetOptionalInputShape(INPUT_SCALE_INDEX);
    auto groupListInput = context_->GetOptionalInputShape(INPUT_GROUP_LIST_INDEX);
    const gert::Shape* scaleInputShape = scaleInput == nullptr ? nullptr : &scaleInput->GetStorageShape();
    const gert::Shape* groupListInputShape = groupListInput == nullptr ? nullptr : &groupListInput->GetStorageShape();

    auto yOutput = context_->GetOutputShape(OUTPUT_Y_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, yOutput);
    const gert::Shape& yOutputShape = Ops::Base::EnsureNotScalar(yOutput->GetStorageShape());

    auto amaxOutput = context_->GetOutputShape(OUTPUT_AMAX_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, amaxOutput);
    const gert::Shape& amaxOutputShape = Ops::Base::EnsureNotScalar(amaxOutput->GetStorageShape());
    auto yScaleOutput = context_->GetOutputShape(OUTPUT_Y_SCALE_INDEX);
    const gert::Shape* yScaleOutputShape = yScaleOutput == nullptr ?
                                               nullptr :
                                               &Ops::Base::EnsureNotScalar(yScaleOutput->GetStorageShape());

    int64_t xSizeNum = xInputShape.GetShapeSize();
    if (xSizeNum == 0ULL) {
        actualCoreNum_ = 0;
    }

    OP_CHECK_IF((CheckDtype() != ge::GRAPH_SUCCESS),
                OP_LOGE(context_->GetNodeName(), "check input/output dtype failed."), return ge::GRAPH_FAILED);

    OP_CHECK_IF((CheckAttrs() != ge::GRAPH_SUCCESS), OP_LOGE(context_->GetNodeName(), "op attrs is invalid."),
                return ge::GRAPH_FAILED);

    OP_CHECK_IF((CheckShape(xInputShape, scaleInputShape, groupListInputShape, yOutputShape, amaxOutputShape,
                            yScaleOutputShape) != ge::GRAPH_SUCCESS),
                OP_LOGE(context_->GetNodeName(), "input/output shape is invalid."), return ge::GRAPH_FAILED);

    MergeInputShape(xInputShape);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus QuantMaxV2Regbase::CalcUbFactor()
{
    int64_t availableUb = static_cast<int64_t>(ubSize_) - reserveUb_;
    // The optional-input shape pointer is independent of the descriptor
    // pointer behind hasGroupList_; guard it before dereferencing (RED-6).
    auto groupListShape = hasGroupList_ ? context_->GetOptionalInputShape(INPUT_GROUP_LIST_INDEX) : nullptr;
    OP_CHECK_IF(hasGroupList_ && groupListShape == nullptr,
                OP_LOGE(context_->GetNodeName(), "group_list shape is nullptr."), return ge::GRAPH_FAILED);
    int64_t numGroupsLocal = groupListShape != nullptr ? groupListShape->GetStorageShape().GetDim(0) : 1;
    numGroups_ = numGroupsLocal;

    int64_t scaleSize = ((numGroupsLocal * BYTES_OF_INPUT_SCALE_TYPE + ALIGN_BYTES - 1) / ALIGN_BYTES) * ALIGN_BYTES;
    int64_t groupListSize = ((numGroupsLocal * BYTES_OF_INPUT_GROUP_LIST_TYPE + ALIGN_BYTES - 1) / ALIGN_BYTES) *
                            ALIGN_BYTES;
    int64_t maxSize = ((numGroupsLocal * BYTES_OF_TMP_AMAX_TYPE + ALIGN_BYTES - 1) / ALIGN_BYTES) * ALIGN_BYTES;
    int64_t groupStride = ((numGroupsLocal + FLOAT_ALIGN_ELEM - 1) / FLOAT_ALIGN_ELEM) * FLOAT_ALIGN_ELEM;
    // S4-2: mirror the kernel's merge-queue sizing — only the STATIC group
    // base has the hierarchical merge (numGroups >= 64 on a multi-8-core
    // part, at most ceil(cores/8) rows copied); the dynamic bases still copy
    // the full [cores][groupStride] matrix in MergeScale, so they keep the
    // full budget. Total core count used conservatively.
    constexpr int64_t MERGE_SLAB_COUNT_HOST = 8;
    constexpr int64_t MERGE_SLAB_MIN_GROUPS_HOST = 64;
    const bool mergeHierarchicalHost = hasScale_ && numGroupsLocal >= MERGE_SLAB_MIN_GROUPS_HOST &&
                                       coreNum_ > MERGE_SLAB_COUNT_HOST;
    const int64_t mergeRows = mergeHierarchicalHost ? (coreNum_ + MERGE_SLAB_COUNT_HOST - 1) / MERGE_SLAB_COUNT_HOST :
                                                      coreNum_;
    int64_t groupMaxSize = mergeRows * groupStride * BYTES_OF_TMP_AMAX_TYPE + VREG_BYTES;
    int64_t amaxSize = ((numGroupsLocal * BYTES_OF_TMP_AMAX_TYPE + ALIGN_BYTES - 1) / ALIGN_BYTES) * ALIGN_BYTES;
    int64_t tmpBuffer = scaleSize + groupListSize + maxSize + groupMaxSize + amaxSize + (hasScale_ ? 0 : scaleSize);

    // Kernel-side reality (arch35 *_regbase.h): the dynamic bases run 4/3
    // buffers (BUFFER_NUM/OUTPUT_BUFFER_NUM), the static bases run X=4/Y=2
    // with a 1-tile delayed write. Budget per template so static shapes stop
    // paying for a third output buffer the kernel never allocates (X-A).
    const int64_t xBufferNum = 4;
    const int64_t yBufferNum = hasScale_ ? 2 : 3;
    const int64_t ubPerElement = xBufferNum * dtypeSizeX_ + yBufferNum * dtypeSizeY_;
    OP_CHECK_IF((tmpBuffer >= availableUb), OP_LOGE(context_->GetNodeName(), "UB allocation overflow."),
                return ge::GRAPH_FAILED);
    ubFactor_ = (availableUb - tmpBuffer) / ubPerElement;
    int64_t alignElemX = ALIGN_BYTES / dtypeSizeX_;
    int64_t alignElemY = ALIGN_BYTES / dtypeSizeY_;
    int64_t alignElem = std::lcm(alignElemX, alignElemY);
    ubFactor_ = (ubFactor_ / alignElem) * alignElem;

    bf16TileMaxBufferSize_ = 0;
    if (!hasScale_ && xDtype_ == ge::DT_BF16) {
        // Bound each MTE2 transfer so the four input buffers can hide copy latency.
        // One host formula covers both dynamic bases: maxGroupSegments degenerates
        // to +1 for the per-tensor base (G=1), matching its kernel-side
        // "ceil + 1 tail tile" scratch sizing exactly.
        constexpr int64_t BF16_DYNAMIC_TILE_CAP = 8192;
        ubFactor_ = std::min(ubFactor_, BF16_DYNAMIC_TILE_CAP);
        const int64_t b16VectorElements = VREG_BYTES / sizeof(uint16_t);
        for (int32_t iter = 0; iter < 32; ++iter) {
            // blockFactor_ is already the flattened element count assigned to one core.
            const int64_t maxCoreElements = blockFactor_;
            const int64_t maxGroupSegments = (numGroups_ < blockFactor_) ? numGroups_ : blockFactor_;
            const int64_t maxTileCount = (maxCoreElements + ubFactor_ - 1) / ubFactor_ + maxGroupSegments;
            int64_t tileCapacity = ((maxTileCount + b16VectorElements - 1) / b16VectorElements) * b16VectorElements;
            if (tileCapacity == 0) {
                tileCapacity = b16VectorElements;
            }
            const int64_t tileBufferSize = tileCapacity * sizeof(uint16_t);
            const int64_t nextUbFactor = std::min(
                ((availableUb - tmpBuffer - tileBufferSize) / ubPerElement / alignElem) * alignElem,
                BF16_DYNAMIC_TILE_CAP);
            OP_CHECK_IF((nextUbFactor <= 0),
                        OP_LOGE(context_->GetNodeName(),
                                "UB allocation overflow for BF16 scratch: ubSize=%lu availableUb=%ld "
                                "tmpBuffer=%ld ubPerElement=%ld ubFactor=%ld maxCoreElements=%ld "
                                "maxTileCount=%ld tileBufferSize=%ld nextUbFactor=%ld",
                                ubSize_, availableUb, tmpBuffer, ubPerElement, ubFactor_, maxCoreElements, maxTileCount,
                                tileBufferSize, nextUbFactor),
                        return ge::GRAPH_FAILED);
            if (nextUbFactor == ubFactor_) {
                bf16TileMaxBufferSize_ = tileBufferSize;
                break;
            }
            ubFactor_ = nextUbFactor;
        }
        OP_CHECK_IF((bf16TileMaxBufferSize_ == 0),
                    OP_LOGE(context_->GetNodeName(), "Failed to size BF16 tile max scratch."), return ge::GRAPH_FAILED);
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus QuantMaxV2Regbase::CalcTiling()
{
    int64_t shape = xInputShape_.GetDim(FIRST_DIM);
    // Small tensors amortize initialization and cross-core reduction over
    // fewer cores. Select before partitioning and UB/workspace calculation so
    // blockDim, totalCoreNum and every consumer share the same launch size.
    const int64_t workCores = shape / MIN_ELEMENTS_PER_VECTOR_CORE + (shape % MIN_ELEMENTS_PER_VECTOR_CORE != 0);
    coreNum_ = std::min(coreNum_, std::max<int64_t>(1, workCores));
    // Medium BF16 per-tensor workloads: measure launch/reduction overhead
    // against the extra work per core. Keep tiny and large/grouped paths intact.
    constexpr int64_t SHARED_MIN_ELEMENTS = 4 * 1024 * 1024;
    constexpr int64_t SHARED_MAX_ELEMENTS = 16 * 1024 * 1024;
    if (!hasGroupList_ && xDtype_ == ge::DT_BF16 && shape >= SHARED_MIN_ELEMENTS && shape <= SHARED_MAX_ELEMENTS) {
        coreNum_ = std::min<int64_t>(coreNum_, 48);
    }
    int64_t dtypeSize = ge::GetSizeByDataType(xDtype_);
    OP_CHECK_IF((dtypeSize <= 0), OP_LOGE(context_->GetNodeName(), "dtypeSize is invalid: %ld", dtypeSize),
                return ge::GRAPH_FAILED);
    if (shape == 0) {
        actualCoreNum_ = 0;
        blockFactor_ = 0;
        blockTailFactor_ = 0;
        blockTailCoreNum_ = 0;
        return CalcUbFactor();
    }
    actualCoreNum_ = std::min(shape, coreNum_);
    blockFactor_ = CeilDiv(shape, actualCoreNum_);
    blockTailCoreNum_ = (actualCoreNum_ * blockFactor_) - shape;
    if (blockTailCoreNum_ == 0) {
        blockTailFactor_ = blockFactor_;
    } else {
        blockTailFactor_ = blockFactor_ - 1;
    }

    OP_CHECK_IF((CalcUbFactor() != ge::GRAPH_SUCCESS), OP_LOGE(context_->GetNodeName(), "CalcUBFactor failed."),
                return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

void QuantMaxV2Regbase::CalcTilingKey()
{
    uint32_t roundModeKey = static_cast<uint32_t>(roundMode_);
    const uint32_t quantModeKey = hasScale_ ? TPL_QUANT_MODE_STATIC : TPL_QUANT_MODE_DYNAMIC;
    // Scene split: hasGroup selects the dedicated Tensor/Group kernel base so the
    // per-tensor path carries no group-loop bookkeeping at all.
    const uint32_t hasGroupKey = hasGroupList_ ? TPL_GROUP_MODE_GROUP : TPL_GROUP_MODE_TENSOR;
    tilingKey_ = GET_TPL_TILING_KEY(roundModeKey, quantModeKey, hasGroupKey);
    OP_LOGD(context_->GetNodeName(), "roundMode is %ld", roundMode_);
    context_->SetTilingKey(tilingKey_);
}

ge::graphStatus QuantMaxV2Regbase::WriteTilingData()
{
    OP_LOGD(context_->GetNodeName(), "coreNum:%ld, tilingKey:%lu", coreNum_, tilingKey_);
    context_->SetBlockDim(coreNum_);
    context_->SetScheduleMode(1);
    // amax is mandatory, so the cross-core merge workspace is always required.
    // The hierarchical static merge (N-1) appends a [8][groupStride] slab-max
    // area after the [core][group] matrix.
    context_->GetWorkspaceSizes(
        1)[0] = sysWorkspaceSize_ + SYNC_RESERVE_BYTES +
                coreNum_ * ((numGroups_ + FLOAT_ALIGN_ELEM - 1) / FLOAT_ALIGN_ELEM * FLOAT_ALIGN_ELEM) * sizeof(float) +
                MERGE_SLAB_WORKSPACE_FLOATS *
                    ((numGroups_ + FLOAT_ALIGN_ELEM - 1) / FLOAT_ALIGN_ELEM * FLOAT_ALIGN_ELEM) * sizeof(float);

    QuantMaxV2TilingData* tilingData_ = context_->GetTilingData<QuantMaxV2TilingData>();

    OP_LOGD(context_->GetNodeName(),
            "totalCoreNum:%ld, actualCoreNum:%ld, blockTailCoreNum_:%ld, blockFactor:%ld, blockTailFactor:%ld, "
            "ubFactor:%ld, dim1:%ld, numGroups:%ld",
            coreNum_, actualCoreNum_, blockTailCoreNum_, blockFactor_, blockTailFactor_, ubFactor_, dim1_, numGroups_);
    tilingData_->totalCoreNum = coreNum_;
    tilingData_->actualCoreNum = actualCoreNum_;
    tilingData_->blockTailCoreNum = blockTailCoreNum_;
    tilingData_->blockFactor = blockFactor_;
    tilingData_->blockTailFactor = blockTailFactor_;
    tilingData_->ubFactor = ubFactor_;
    tilingData_->dim1 = dim1_;
    tilingData_->numGroups = numGroups_;
    tilingData_->hasGroupList = hasGroupList_;
    tilingData_->dstTypeMax = dstTypeMax_;
    tilingData_->tensorBlockLoopNum = 0;
    tilingData_->tensorBlockLoopTail = 0;
    tilingData_->tensorBlockTileCount = 0;
    tilingData_->tensorTailLoopNum = 0;
    tilingData_->tensorTailLoopTail = 0;
    tilingData_->tensorTailTileCount = 0;
    tilingData_->tensorTailCoreStart = 0;
    tilingData_->tensorBf16TileMaxBufferSize = 0;
    if (!hasScale_ && !hasGroupList_) {
        OP_CHECK_IF((ubFactor_ <= 0), OP_LOGE(context_->GetNodeName(), "Invalid tensor tile size."),
                    return ge::GRAPH_FAILED);
        // Quotient/remainder form avoids ceil-add overflow and keeps large
        // logical shapes in 64 bits, as in the original kernel schedule.
        tilingData_->tensorBlockLoopNum = blockFactor_ / ubFactor_;
        tilingData_->tensorBlockLoopTail = blockFactor_ % ubFactor_;
        tilingData_->tensorBlockTileCount = tilingData_->tensorBlockLoopNum + (tilingData_->tensorBlockLoopTail != 0);
        tilingData_->tensorTailLoopNum = blockTailFactor_ / ubFactor_;
        tilingData_->tensorTailLoopTail = blockTailFactor_ % ubFactor_;
        tilingData_->tensorTailTileCount = tilingData_->tensorTailLoopNum + (tilingData_->tensorTailLoopTail != 0);
        tilingData_->tensorTailCoreStart = (actualCoreNum_ - blockTailCoreNum_) * blockFactor_;
        // CalcUbFactor already solved the BF16 scratch/tile-size fixed point.
        tilingData_->tensorBf16TileMaxBufferSize = bf16TileMaxBufferSize_;
    }

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingForQuantMaxV2(gert::TilingContext* context)
{
    OP_LOGD("QuantMaxV2Tiling", "Enter TilingForQuantMaxV2Tiling");

    OP_CHECK_IF(context == nullptr, OP_LOGE("QuantMaxV2Tiling", "Tiling context is null."), return ge::GRAPH_FAILED);

    QuantMaxV2Regbase tilingOp(context);
    return tilingOp.DoTiling();
}

static ge::graphStatus TilingPrepareForQuantMaxV2(gert::TilingParseContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE("QuantMaxV2Tiling", "Tiling context is null."), return ge::GRAPH_FAILED);

    auto compileInfoPtr = context->GetCompiledInfo<QuantMaxV2CompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfoPtr);

    // Platform parameters are read directly from the TilingContext in
    // QuantMaxV2Regbase::GetPlatform on every invocation; baking them
    // into CompileInfo here would freeze stale values across heterogeneous
    // deployments (HOST-4), so nothing is written.
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_OPTILING(QuantMaxV2).Tiling(TilingForQuantMaxV2).TilingParse<QuantMaxV2CompileInfo>(TilingPrepareForQuantMaxV2);
} // namespace optiling
