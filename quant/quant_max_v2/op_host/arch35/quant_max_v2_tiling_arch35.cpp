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
constexpr size_t FIRST_DIM = 0;
constexpr int64_t BUFF_NUM = 2;
constexpr size_t SYNC_RESERVE_BYTES = 1024 * 1024;

// Largest finite value each supported destination type can represent.
constexpr float DST_TYPE_MAX_HIFLOAT8 = 32768.0f;
constexpr float DST_TYPE_MAX_FP8_E5M2 = 57344.0f;
constexpr float DST_TYPE_MAX_FP8_E4M3FN = 448.0f;

ge::graphStatus QuantMaxV2Regbase::DoTiling()
{
    OP_CHECK_IF((GetPlatform() != ge::GRAPH_SUCCESS),
                OP_LOGE(context_->GetNodeName(), "DoQuantMaxV2Tiling GetPlatform Failed."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF((GetOpParam() != ge::GRAPH_SUCCESS),
                OP_LOGE(context_->GetNodeName(), "DoQuantMaxV2Tiling GetOpParam Failed."),
                return ge::GRAPH_FAILED);

    OP_CHECK_IF((CalcTiling() != ge::GRAPH_SUCCESS), OP_LOGE(context_->GetNodeName(), "CalcTiling Failed."),
                return ge::GRAPH_FAILED);
    CalcTilingKey();
    return WriteTilingData();
}

ge::graphStatus QuantMaxV2Regbase::GetPlatform()
{
    OP_LOGD("QuantMaxV2Tiling", "Enter arch3510 QuantMaxV2Tiling");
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
        OP_CHECK_IF(scaleDtype_ != ge::DT_FLOAT, OP_LOGE(context_->GetNodeName(), "scale must be FLOAT"),
                    return ge::GRAPH_FAILED);
    }
    auto groupListInputDesc = context_->GetOptionalInputDesc(INPUT_GROUP_LIST_INDEX);
    hasGroupList_ = groupListInputDesc != nullptr;
    if (hasGroupList_) {
        groupListDtype_ = groupListInputDesc->GetDataType();
        OP_CHECK_IF(groupListDtype_ != ge::DT_INT64, OP_LOGE(context_->GetNodeName(), "group_list must be INT64"),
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

    // amax is a mandatory output and must mirror the input dtype.
    auto amaxOutputDesc = context_->GetOutputDesc(OUTPUT_AMAX_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, amaxOutputDesc);
    amaxDtype_ = amaxOutputDesc->GetDataType();
    OP_CHECK_IF(
        amaxDtype_ != xDtype_,
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context_->GetNodeName(), "amax", Ops::Base::ToString(amaxDtype_).c_str(),
                                              "The dtype of amax must be the same as x"),
        return ge::GRAPH_FAILED);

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
    const int32_t* dstType = attrs->GetAttrPointer<int32_t>(ATTR_DST_TYPE_INDEX);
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

    // dst_type_max scales the dynamic quantization co-efficient. Typing it against the actual
    // destination range keeps a mismatched value from silently saturating every element of y.
    float rangeMax = DST_TYPE_MAX_HIFLOAT8;
    if (dstType_ == ge::DT_FLOAT8_E5M2) {
        rangeMax = DST_TYPE_MAX_FP8_E5M2;
    } else if (dstType_ == ge::DT_FLOAT8_E4M3FN) {
        rangeMax = DST_TYPE_MAX_FP8_E4M3FN;
    }
    OP_CHECK_IF(dstTypeMax_ <= 0.0f || dstTypeMax_ > rangeMax || !std::isfinite(dstTypeMax_),
                OP_LOGE(context_->GetNodeName(),
                        "dst_type_max %f is out of range (0, %f] for the requested dst_type.", dstTypeMax_, rangeMax),
                return ge::GRAPH_FAILED);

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
                                                     const gert::Shape& amaxShape,
                                                     const gert::Shape* yScaleShape) const
{
    OP_CHECK_IF(xShape.GetDimNum() < 2 || xShape.GetDimNum() > 8 || xShape != yShape,
                OP_LOGE(context_->GetNodeName(), "Invalid x/y shape."), return ge::GRAPH_FAILED);
    OP_CHECK_IF(groupListShape != nullptr && groupListShape->GetDimNum() != 1,
                OP_LOGE(context_->GetNodeName(), "group_list must be rank one"), return ge::GRAPH_FAILED);
    const int64_t groups = groupListShape == nullptr ? 1 : groupListShape->GetDim(0);
    // amax is always emitted with shape [numGroups]; y_scale only exists in dynamic mode, where it
    // also carries [numGroups]. Static mode may omit it or use an internal [0] placeholder.
    OP_CHECK_IF(groups < 1 || groups > 384 ||
                    (scaleShape != nullptr && (scaleShape->GetDimNum() != 1 || scaleShape->GetDim(0) != groups)) ||
                    amaxShape.GetDimNum() != 1 || amaxShape.GetDim(0) != groups,
                OP_LOGE(context_->GetNodeName(), "Invalid group/scale/amax/y_scale shape."), return ge::GRAPH_FAILED);
    OP_CHECK_IF(!hasScale_ && yScaleShape == nullptr,
                OP_LOGE(context_->GetNodeName(), "y_scale is required for dynamic quantization."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(yScaleShape != nullptr &&
                    (yScaleShape->GetDimNum() != 1 || yScaleShape->GetDim(0) != (hasScale_ ? 0 : groups)),
                OP_LOGE(context_->GetNodeName(), "Invalid y_scale shape."), return ge::GRAPH_FAILED);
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
    const gert::Shape* yScaleOutputShape = yScaleOutput == nullptr ? nullptr : &yScaleOutput->GetStorageShape();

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
    numGroups_ = hasGroupList_ ? context_->GetOptionalInputShape(INPUT_GROUP_LIST_INDEX)
                                     ->GetStorageShape()
                                     .GetDim(0) :
                                 1;
    // Single source of truth for the per-core stride of the cross-core amax matrix; the kernel
    // reads this from tiling data instead of deriving it independently.
    groupStride_ = (numGroups_ + 7) / 8 * 8;

    const int64_t scaleSize = ((numGroups_ * BYTES_OF_INPUT_SCALE_TYPE + ALIGN_BYTES - 1) / ALIGN_BYTES) * ALIGN_BYTES;
    const int64_t groupListSize = ((numGroups_ * BYTES_OF_INPUT_GROUP_LIST_TYPE + ALIGN_BYTES - 1) / ALIGN_BYTES) *
                                  ALIGN_BYTES;
    const int64_t maxSize = ((numGroups_ * BYTES_OF_TMP_AMAX_TYPE + ALIGN_BYTES - 1) / ALIGN_BYTES) * ALIGN_BYTES;
    // The kernel allocates its cross-core amax buffer for blockDim rows (== actualCoreNum_, or 1
    // when the tensor is empty), so size the reservation the same way.
    const int64_t blockDim = actualCoreNum_ > 0 ? actualCoreNum_ : 1;
    const int64_t groupMaxSize = blockDim * groupStride_ * BYTES_OF_TMP_AMAX_TYPE + VREG_BYTES;
    const int64_t amaxSize = ((numGroups_ * BYTES_OF_TMP_AMAX_TYPE + ALIGN_BYTES - 1) / ALIGN_BYTES) * ALIGN_BYTES;

    // Mirror the kernel's conditional allocations so the two sides cannot drift apart.
    int64_t tmpBuffer = maxSize + amaxSize + groupMaxSize; // maxBuf_, outQueueAmax_, inQueueGroupMax_
    if (hasScale_) {
        tmpBuffer += scaleSize;
    } else {
        // scaleBuf_ carries q in dynamic mode and yScaleBuf_ is allocated too.
        tmpBuffer += scaleSize + scaleSize;
    }
    if (hasGroupList_) {
        tmpBuffer += groupListSize;
    }

    const int64_t xBufferNum = (xDtype_ == ge::DT_BF16) ? 4 : BUFF_NUM;
    const int64_t yBufferNum = (!hasScale_ && xDtype_ == ge::DT_BF16) ? 3 : BUFF_NUM;
    const int64_t ubPerElement = xBufferNum * dtypeSizeX_ + yBufferNum * dtypeSizeY_;
    OP_CHECK_IF((tmpBuffer >= availableUb), OP_LOGE(context_->GetNodeName(), "UB allocation overflow."),
                return ge::GRAPH_FAILED);
    ubFactor_ = (availableUb - tmpBuffer) / ubPerElement;
    int64_t alignElemX = ALIGN_BYTES / dtypeSizeX_;
    int64_t alignElemY = ALIGN_BYTES / dtypeSizeY_;
    int64_t alignElem = std::lcm(alignElemX, alignElemY);
    ubFactor_ = (ubFactor_ / alignElem) * alignElem;
    OP_CHECK_IF((ubFactor_ <= 0),
                OP_LOGE(context_->GetNodeName(), "UB is too small for a single element tile (ubFactor=%ld).",
                        ubFactor_),
                return ge::GRAPH_FAILED);

    bf16TileMaxBufferSize_ = 0;
    if (!hasScale_ && xDtype_ == ge::DT_BF16) {
        // Bound each MTE2 transfer so the four input buffers can hide copy latency.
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
    tilingKey_ = GET_TPL_TILING_KEY(roundModeKey, quantModeKey);
    OP_LOGD(context_->GetNodeName(), "roundMode is %ld", roundMode_);
    context_->SetTilingKey(tilingKey_);
}

ge::graphStatus QuantMaxV2Regbase::WriteTilingData()
{
    OP_LOGD(context_->GetNodeName(), "coreNum:%ld, tilingKey:%lu", coreNum_, tilingKey_);
    // Launch only the cores that own a slice; idle cores would otherwise still join SyncAll.
    const int64_t blockDim = actualCoreNum_ > 0 ? actualCoreNum_ : 1;
    context_->SetBlockDim(blockDim);
    context_->SetScheduleMode(1);
    // amax is mandatory, so the cross-core reduction workspace is always required.
    context_->GetWorkspaceSizes(1)[0] = sysWorkspaceSize_ + SYNC_RESERVE_BYTES +
                                        static_cast<uint64_t>(blockDim) * groupStride_ * sizeof(float);

    QuantMaxV2TilingData* tilingData = context_->GetTilingData<QuantMaxV2TilingData>();
    tilingData->roundMode = static_cast<int64_t>(roundMode_);

    OP_LOGD(context_->GetNodeName(),
            "totalCoreNum:%ld, actualCoreNum:%ld, blockTailCoreNum_:%ld, blockFactor:%ld, blockTailFactor:%ld, "
            "ubFactor:%ld, dim1:%ld, numGroups:%ld, groupStride:%ld",
            coreNum_, actualCoreNum_, blockTailCoreNum_, blockFactor_, blockTailFactor_, ubFactor_, dim1_, numGroups_,
            groupStride_);
    tilingData->totalCoreNum = blockDim;
    tilingData->actualCoreNum = actualCoreNum_;
    tilingData->blockTailCoreNum = blockTailCoreNum_;
    tilingData->blockFactor = blockFactor_;
    tilingData->blockTailFactor = blockTailFactor_;
    tilingData->ubFactor = ubFactor_;
    tilingData->dim1 = dim1_;
    tilingData->numGroups = numGroups_;
    tilingData->groupStride = groupStride_;
    tilingData->isDynamic = !hasScale_;
    tilingData->hasGroupList = hasGroupList_;
    tilingData->dstTypeMax = dstTypeMax_;

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingForQuantMaxV2(gert::TilingContext* context)
{
    OP_LOGD("QuantMaxV2Tiling", "Enter TilingForQuantMaxV2Tiling");

    OP_CHECK_IF(context == nullptr, OP_LOGE("QuantMaxV2Tiling", "Tiling context is null."),
                return ge::GRAPH_FAILED);

    QuantMaxV2Regbase QuantMaxV2Tiling(context);
    return QuantMaxV2Tiling.DoTiling();
}

static ge::graphStatus TilingPrepareForQuantMaxV2(gert::TilingParseContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE("QuantMaxV2Tiling", "Tiling context is null."),
                return ge::GRAPH_FAILED);

    auto compileInfoPtr = context->GetCompiledInfo<QuantMaxV2CompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfoPtr);

    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    compileInfoPtr->vectorCoreNum = ascendcPlatform.GetCoreNumAiv();
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfoPtr->ubSize);
    OP_CHECK_IF(
        (compileInfoPtr->vectorCoreNum <= 0 || compileInfoPtr->ubSize <= 0),
        OP_LOGE(context->GetNodeName(), "QuantMaxV2 GetHardwareInfo Failed, vectorCoreNum:%d, ubSize:%lu.",
                compileInfoPtr->vectorCoreNum, compileInfoPtr->ubSize),
        return ge::GRAPH_FAILED);
    OP_LOGD(context->GetNodeName(), "GetCoreNum:%d, ubSize:%lu", compileInfoPtr->vectorCoreNum, compileInfoPtr->ubSize);
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_OPTILING(QuantMaxV2)
    .Tiling(TilingForQuantMaxV2)
    .TilingParse<QuantMaxV2CompileInfo>(TilingPrepareForQuantMaxV2);
} // namespace optiling
