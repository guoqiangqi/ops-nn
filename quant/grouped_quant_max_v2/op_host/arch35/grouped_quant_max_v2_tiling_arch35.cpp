/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "grouped_quant_max_v2_tiling_arch35.h"
#include <algorithm>
#include <numeric>
#include <cmath>
#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../../op_kernel/arch35/grouped_quant_max_v2_tiling_data.h"
#include "../../op_kernel/arch35/grouped_quant_max_v2_struct.h"
#include "atvoss/broadcast/broadcast_tiling.h"

using namespace Ops::Base;
using namespace GroupedQuantMaxV2Op;
using namespace gert;

namespace optiling {
constexpr size_t INPUT_X_INDEX = 0;
constexpr size_t INPUT_SCALE_INDEX = 1;
constexpr size_t INPUT_GROUP_LIST_INDEX = 2;
constexpr size_t ATTR_ROUND_MODE_INDEX = 0;
constexpr size_t ATTR_DST_TYPE_INDEX = 1;
constexpr size_t ATTR_OUTPUT_AMAX_INDEX = 2;
constexpr size_t ATTR_DST_TYPE_MAX_INDEX = 3;
constexpr size_t OUTPUT_Y_INDEX = 0;
constexpr size_t OUTPUT_AMAX_INDEX = 1;
constexpr size_t OUTPUT_Y_SCALE_INDEX = 2;
constexpr size_t BYTES_OF_INPUT_SCALE_TYPE = 4;
constexpr size_t BYTES_OF_INPUT_GROUP_LIST_TYPE = 8;
constexpr size_t BYTES_OF_TMP_AMAX_TYPE = 4;
constexpr int64_t ALIGN_BYTES = 32;
constexpr int64_t VREG_BYTES = 256;
constexpr size_t FIRST_DIM = 0;
constexpr int64_t DEFAULT_BASE_LEN = 128;
constexpr int64_t BUFF_NUM = 2;
constexpr size_t SYNC_RESERVE_BYTES = 1024 * 1024;

ge::graphStatus GroupedQuantMaxV2Regbase::DoTiling()
{
    OP_CHECK_IF((GetPlatform() != ge::GRAPH_SUCCESS),
                OP_LOGE(context_->GetNodeName(), "DoGroupedQuantMaxV2Tiling GetPlatform Failed."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF((GetOpParam() != ge::GRAPH_SUCCESS),
                OP_LOGE(context_->GetNodeName(), "DoGroupedQuantMaxV2Tiling GetOpParam Failed."),
                return ge::GRAPH_FAILED);

    OP_CHECK_IF((CalcTiling() != ge::GRAPH_SUCCESS), OP_LOGE(context_->GetNodeName(), "CalcTiling Failed."),
                return ge::GRAPH_FAILED);
    CalcTilingKey();
    return WriteTilingData();
}

ge::graphStatus GroupedQuantMaxV2Regbase::GetPlatform()
{
    OP_LOGD("GroupedQuantMaxV2Tiling", "Enter arch3510 GroupedQuantMaxV2Tiling");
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

ge::graphStatus GroupedQuantMaxV2Regbase::CheckDtype()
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
                    OP_LOGE(context_->GetNodeName(), "scale must be FLOAT"), return ge::GRAPH_FAILED);
    }
    auto groupListInputDesc = context_->GetOptionalInputDesc(INPUT_GROUP_LIST_INDEX);
    hasGroupList_ = groupListInputDesc != nullptr;
    if (hasGroupList_) {
        groupListDtype_ = groupListInputDesc->GetDataType();
        OP_CHECK_IF(groupListDtype_ != ge::DT_INT64,
                    OP_LOGE(context_->GetNodeName(), "group_list must be INT64"), return ge::GRAPH_FAILED);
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
    OP_CHECK_NULL_WITH_CONTEXT(context_, yScaleOutputDesc);
    OP_CHECK_IF(yScaleOutputDesc->GetDataType() != ge::DT_FLOAT,
                OP_LOGE(context_->GetNodeName(), "y_scale must be FLOAT"), return ge::GRAPH_FAILED);

    dtypeSizeX_ = ge::GetSizeByDataType(xDtype_);
    dtypeSizeY_ = ge::GetSizeByDataType(yDtype_);

    return ge::GRAPH_SUCCESS;
}

RoundMode GroupedQuantMaxV2Regbase::GetRoundMode(const std::string& roundMode)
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

ge::graphStatus GroupedQuantMaxV2Regbase::CheckAttrs()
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

    const bool* outputAmax = attrs->GetAttrPointer<bool>(ATTR_OUTPUT_AMAX_INDEX);
    const float* dstTypeMax = attrs->GetAttrPointer<float>(ATTR_DST_TYPE_MAX_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, outputAmax);
    OP_CHECK_NULL_WITH_CONTEXT(context_, dstTypeMax);
    outputAmax_ = *outputAmax;
    dstTypeMax_ = *dstTypeMax;
    OP_CHECK_IF(dstTypeMax_ < 0.0f || dstTypeMax_ > 32768.0f || !std::isfinite(dstTypeMax_) ||
                    (!hasScale_ && !outputAmax_),
                OP_LOGE(context_->GetNodeName(), "Invalid dst_type_max or dynamic output_amax=false."),
                return ge::GRAPH_FAILED);
    std::string roundModeStr = roundMode;
    roundMode_ = GetRoundMode(roundModeStr);
    OP_CHECK_IF(
        (roundMode_ == RoundMode::MODE_UNDEFINED),
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "roundMode", roundMode, errorMsg_.c_str()),
        return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GroupedQuantMaxV2Regbase::CheckShape(const gert::Shape& xShape, const gert::Shape* scaleShape,
                                                     const gert::Shape* groupListShape, const gert::Shape& yShape,
                                                     const gert::Shape& amaxShape, const gert::Shape& yScaleShape) const
{
    OP_CHECK_IF(xShape.GetDimNum() < 2 || xShape.GetDimNum() > 8 || xShape != yShape,
                OP_LOGE(context_->GetNodeName(), "Invalid x/y shape."), return ge::GRAPH_FAILED);
    OP_CHECK_IF(groupListShape != nullptr && groupListShape->GetDimNum() != 1,
                OP_LOGE(context_->GetNodeName(), "group_list must be rank one"), return ge::GRAPH_FAILED);
    const int64_t groups = groupListShape == nullptr ? 1 : groupListShape->GetDim(0);
    OP_CHECK_IF(groups < 1 || groups > 384 ||
                    (scaleShape != nullptr && (scaleShape->GetDimNum() != 1 || scaleShape->GetDim(0) != groups)) ||
                    amaxShape.GetDimNum() != 1 || amaxShape.GetDim(0) != (outputAmax_ ? groups : 0) ||
                    yScaleShape.GetDimNum() != 1 || yScaleShape.GetDim(0) != (hasScale_ ? 0 : groups),
                OP_LOGE(context_->GetNodeName(), "Invalid group/scale/amax/y_scale shape."), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

void GroupedQuantMaxV2Regbase::MergeInputShape(const gert::Shape& input)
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

ge::graphStatus GroupedQuantMaxV2Regbase::GetOpParam()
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
    OP_CHECK_NULL_WITH_CONTEXT(context_, yScaleOutput);
    const gert::Shape& yScaleOutputShape = Ops::Base::EnsureNotScalar(yScaleOutput->GetStorageShape());

    int64_t xSizeNum = xInputShape.GetShapeSize();
    if (xSizeNum == 0ULL) {
        actualCoreNum_ = 0;
    }

    OP_CHECK_IF((CheckDtype() != ge::GRAPH_SUCCESS),
                OP_LOGE(context_->GetNodeName(), "check input/output dtype failed."), return ge::GRAPH_FAILED);

    OP_CHECK_IF((CheckAttrs() != ge::GRAPH_SUCCESS), OP_LOGE(context_->GetNodeName(), "op attrs is invalid."),
                return ge::GRAPH_FAILED);

    OP_CHECK_IF((CheckShape(xInputShape, scaleInputShape, groupListInputShape, yOutputShape, amaxOutputShape, yScaleOutputShape) !=
                 ge::GRAPH_SUCCESS),
                OP_LOGE(context_->GetNodeName(), "input/output shape is invalid."), return ge::GRAPH_FAILED);

    MergeInputShape(xInputShape);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GroupedQuantMaxV2Regbase::CalcUbFactor()
{
    int64_t availableUb = static_cast<int64_t>(ubSize_) - reserveUb_;
    int64_t num_groups = hasGroupList_ ? context_->GetOptionalInputShape(INPUT_GROUP_LIST_INDEX)->GetStorageShape().GetDim(0) : 1;
    numGroups_ = num_groups;

    int64_t scaleSize = ((num_groups * BYTES_OF_INPUT_SCALE_TYPE + ALIGN_BYTES - 1) / ALIGN_BYTES) * ALIGN_BYTES;
    int64_t groupListSize = ((num_groups * BYTES_OF_INPUT_GROUP_LIST_TYPE + ALIGN_BYTES - 1) / ALIGN_BYTES) *
                            ALIGN_BYTES;
    int64_t maxSize = ((num_groups * BYTES_OF_TMP_AMAX_TYPE + ALIGN_BYTES - 1) / ALIGN_BYTES) * ALIGN_BYTES;
    int64_t groupStride = ((num_groups + 7) / 8) * 8;
    int64_t groupMaxSize = coreNum_ * groupStride * BYTES_OF_TMP_AMAX_TYPE + 256;
    int64_t amaxSize = ((num_groups * BYTES_OF_TMP_AMAX_TYPE + ALIGN_BYTES - 1) / ALIGN_BYTES) * ALIGN_BYTES;
    int64_t tmpBuffer = scaleSize + groupListSize + maxSize + groupMaxSize + amaxSize + (hasScale_ ? 0 : scaleSize);

    const int64_t xBufferNum = (xDtype_ == ge::DT_BF16) ? 4 : BUFF_NUM;
    const int64_t ubPerElement = xBufferNum * dtypeSizeX_ + BUFF_NUM * dtypeSizeY_;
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
        constexpr int64_t BF16_DYNAMIC_TILE_CAP = 16384;
        ubFactor_ = std::min(ubFactor_, BF16_DYNAMIC_TILE_CAP);
        const int64_t b16VectorElements = VREG_BYTES / sizeof(uint16_t);
        for (int32_t iter = 0; iter < 32; ++iter) {
            // blockFactor_ is already the flattened element count assigned to one core.
            const int64_t maxCoreElements = blockFactor_;
            const int64_t maxGroupSegments = (numGroups_ < blockFactor_) ? numGroups_ : blockFactor_;
            const int64_t maxTileCount = (maxCoreElements + ubFactor_ - 1) / ubFactor_ + maxGroupSegments;
            int64_t tileCapacity = ((maxTileCount + b16VectorElements - 1) / b16VectorElements) * b16VectorElements;
            if (tileCapacity == 0) { tileCapacity = b16VectorElements; }
            const int64_t tileBufferSize = tileCapacity * sizeof(uint16_t);
            const int64_t nextUbFactor = std::min(
                ((availableUb - tmpBuffer - tileBufferSize) / ubPerElement / alignElem) * alignElem,
                BF16_DYNAMIC_TILE_CAP);
            OP_CHECK_IF((nextUbFactor <= 0),
                        OP_LOGE(context_->GetNodeName(),
                                "UB allocation overflow for BF16 scratch: ubSize=%lu availableUb=%ld "
                                "tmpBuffer=%ld ubPerElement=%ld ubFactor=%ld maxCoreElements=%ld "
                                "maxTileCount=%ld tileBufferSize=%ld nextUbFactor=%ld",
                                ubSize_, availableUb, tmpBuffer, ubPerElement, ubFactor_, maxCoreElements,
                                maxTileCount, tileBufferSize, nextUbFactor),
                        return ge::GRAPH_FAILED);
            if (nextUbFactor == ubFactor_) {
                bf16TileMaxBufferSize_ = tileBufferSize;
                break;
            }
            ubFactor_ = nextUbFactor;
        }
        OP_CHECK_IF((bf16TileMaxBufferSize_ == 0),
                    OP_LOGE(context_->GetNodeName(), "Failed to size BF16 tile max scratch."),
                    return ge::GRAPH_FAILED);
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GroupedQuantMaxV2Regbase::CalcTiling()
{
    int64_t shape = xInputShape_.GetDim(FIRST_DIM);
    int64_t dtypeSize = ge::GetSizeByDataType(xDtype_);
    OP_CHECK_IF((dtypeSize <= 0), OP_LOGE(context_->GetNodeName(), "dtypeSize is invalid: %ld", dtypeSize),
                return ge::GRAPH_FAILED);
    if (shape == 0) { actualCoreNum_ = 0; blockFactor_ = 0; blockTailFactor_ = 0; blockTailCoreNum_ = 0; return CalcUbFactor(); }
    actualCoreNum_ = std::min(shape, coreNum_);
    if (!hasScale_ && xDtype_ == ge::DT_BF16 && hasGroupList_ && coreNum_ >= 64 && dim1_ > 0 &&
        dim1_ % 32 == 0 &&
        shape / dim1_ >= coreNum_ &&
        shape >= (1LL << 20) && shape <= (1LL << 24)) {
        const int64_t groups = context_->GetOptionalInputShape(INPUT_GROUP_LIST_INDEX)->GetStorageShape().GetDim(0);
        if (groups >= 8 && groups <= 64) { actualCoreNum_ = coreNum_ - 2; }
    }
    if (actualCoreNum_ == coreNum_ - 2 && !hasScale_ && hasGroupList_) {
        // Keep every core boundary on a whole row so output writes never share a GM block.
        const int64_t rows = shape / dim1_;
        const int64_t rowsPerCore = CeilDiv(rows, actualCoreNum_);
        blockFactor_ = rowsPerCore * dim1_;
        blockTailCoreNum_ = actualCoreNum_ * rowsPerCore - rows;
        blockTailFactor_ = (rowsPerCore - (blockTailCoreNum_ == 0 ? 0 : 1)) * dim1_;
    } else {
        blockFactor_ = CeilDiv(shape, actualCoreNum_);
        blockTailCoreNum_ = (actualCoreNum_ * blockFactor_) - shape;
        blockTailFactor_ = blockFactor_ - (blockTailCoreNum_ == 0 ? 0 : 1);
    }

    OP_CHECK_IF((CalcUbFactor() != ge::GRAPH_SUCCESS), OP_LOGE(context_->GetNodeName(), "CalcUBFactor failed."),
                return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

void GroupedQuantMaxV2Regbase::CalcTilingKey()
{
    uint32_t roundModeKey = static_cast<uint32_t>(roundMode_);
    tilingKey_ = GET_TPL_TILING_KEY(roundModeKey);
    OP_LOGD(context_->GetNodeName(), "roundMode is %ld", roundMode_);
    context_->SetTilingKey(tilingKey_);
}

ge::graphStatus GroupedQuantMaxV2Regbase::WriteTilingData()
{
    OP_LOGD(context_->GetNodeName(), "coreNum:%ld, tilingKey:%lu", coreNum_, tilingKey_);
    context_->SetBlockDim(coreNum_);
    context_->SetScheduleMode(1);
    const bool needsReduction = !hasScale_ || outputAmax_;
    context_->GetWorkspaceSizes(1)[0] = sysWorkspaceSize_ +
        (needsReduction ? SYNC_RESERVE_BYTES + coreNum_ * ((numGroups_ + 7) / 8 * 8) * sizeof(float) : 0);

    GroupedQuantMaxV2TilingData* tilingData_ = context_->GetTilingData<GroupedQuantMaxV2TilingData>();
    tilingData_->roundMode = static_cast<int64_t>(roundMode_);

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
    tilingData_->isDynamic = !hasScale_;
    tilingData_->hasGroupList = hasGroupList_;
    tilingData_->outputAmax = outputAmax_;
    tilingData_->dstTypeMax = dstTypeMax_;

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingForGroupedQuantMaxV2(gert::TilingContext* context)
{
    OP_LOGD("GroupedQuantMaxV2Tiling", "Enter TilingForGroupedQuantMaxV2Tiling");

    OP_CHECK_IF(context == nullptr, OP_LOGE("GroupedQuantMaxV2Tiling", "Tiling context is null."),
                return ge::GRAPH_FAILED);

    GroupedQuantMaxV2Regbase GroupedQuantMaxV2Tiling(context);
    return GroupedQuantMaxV2Tiling.DoTiling();
}

static ge::graphStatus TilingPrepareForGroupedQuantMaxV2(gert::TilingParseContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE("GroupedQuantMaxV2Tiling", "Tiling context is null."),
                return ge::GRAPH_FAILED);

    auto compileInfoPtr = context->GetCompiledInfo<GroupedQuantMaxV2CompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfoPtr);

    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    compileInfoPtr->vectorCoreNum = ascendcPlatform.GetCoreNumAiv();
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfoPtr->ubSize);
    OP_CHECK_IF((compileInfoPtr->vectorCoreNum <= 0 || compileInfoPtr->ubSize <= 0),
                OP_LOGE(context->GetNodeName(), "GroupedQuantMaxV2 GetHardwareInfo Failed, vectorCoreNum:%d, ubSize:%lu.",
                        compileInfoPtr->vectorCoreNum, compileInfoPtr->ubSize),
                return ge::GRAPH_FAILED);
    OP_LOGD(context->GetNodeName(), "GetCoreNum:%d, ubSize:%lu", compileInfoPtr->vectorCoreNum, compileInfoPtr->ubSize);
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_OPTILING(GroupedQuantMaxV2)
    .Tiling(TilingForGroupedQuantMaxV2)
    .TilingParse<GroupedQuantMaxV2CompileInfo>(TilingPrepareForGroupedQuantMaxV2);
} // namespace optiling
