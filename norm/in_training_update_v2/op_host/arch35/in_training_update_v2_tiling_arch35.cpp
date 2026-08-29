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
 * \file in_training_update_v2_tiling_arch35.cpp
 * \brief Public-contract validation and tiling for INTrainingUpdateV2 on DAV_3510.
 */

#include "in_training_update_v2_tiling_arch35.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <string>

#include "log/log.h"
#include "register/op_impl_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"
#include "../../op_kernel/arch35/in_training_update_v2_tiling_key.h"

using namespace optiling;

BEGIN_TILING_DATA_DEF(INTrainingUpdateV2TilingDataDef)
TILING_DATA_FIELD_DEF(int64_t, n);
TILING_DATA_FIELD_DEF(int64_t, c);
TILING_DATA_FIELD_DEF(int64_t, r);
TILING_DATA_FIELD_DEF(int64_t, totalElements);
TILING_DATA_FIELD_DEF(int64_t, unitCount);
TILING_DATA_FIELD_DEF(int64_t, unitBlocks);
TILING_DATA_FIELD_DEF(int64_t, rCores);
TILING_DATA_FIELD_DEF(int64_t, formerBlockNum);
TILING_DATA_FIELD_DEF(int64_t, formerUnits);
TILING_DATA_FIELD_DEF(int64_t, latterUnits);
TILING_DATA_FIELD_DEF(int64_t, rPerCore);
TILING_DATA_FIELD_DEF(int64_t, tileElems);
TILING_DATA_FIELD_DEF(int64_t, cTile);
TILING_DATA_FIELD_DEF(int64_t, rowStrideElems);
TILING_DATA_FIELD_DEF(int64_t, rTile);
TILING_DATA_FIELD_DEF(int64_t, hasAffine);
TILING_DATA_FIELD_DEF(int64_t, hasRunning);
TILING_DATA_FIELD_DEF(int64_t, gammaBatchStride);
TILING_DATA_FIELD_DEF(int64_t, betaBatchStride);
TILING_DATA_FIELD_DEF(float, invR);
TILING_DATA_FIELD_DEF(float, bessel);
TILING_DATA_FIELD_DEF(float, momentum);
TILING_DATA_FIELD_DEF(float, oneMinusMomentum);
TILING_DATA_FIELD_DEF(float, epsilon);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(INTrainingUpdateV2, INTrainingUpdateV2TilingDataDef)

namespace optiling {
namespace {

constexpr size_t INPUT_X = 0;
constexpr size_t INPUT_SUM = 1;
constexpr size_t INPUT_SQUARE_SUM = 2;
constexpr size_t INPUT_GAMMA = 3;
constexpr size_t INPUT_BETA = 4;
constexpr size_t INPUT_MEAN = 5;
constexpr size_t INPUT_VARIANCE = 6;
constexpr size_t OUTPUT_Y = 0;
constexpr size_t OUTPUT_BATCH_MEAN = 1;
constexpr size_t OUTPUT_BATCH_VARIANCE = 2;
constexpr size_t ATTR_MOMENTUM = 0;
constexpr size_t ATTR_EPSILON = 1;

constexpr uint64_t TILING_KEY_EMPTY = 1000;
constexpr uint64_t TILING_KEY_NCHW = 2000;
constexpr uint64_t TILING_KEY_NHWC = 3000;
constexpr int64_t PUBLIC_RANK = 4;
constexpr int64_t VECTOR_LANES = 64;
constexpr int64_t CHANNEL_TILE = 64;
constexpr int64_t DMA_BLOCK_BYTES = 32;
constexpr int64_t DMA_MAX_BLOCK_COUNT = 4095;
constexpr int64_t RESERVED_UB_BYTES = 13632;

bool IsPublicFormat(ge::Format format) { return format == ge::FORMAT_NCHW || format == ge::FORMAT_NHWC; }

bool SafeMul(int64_t lhs, int64_t rhs, int64_t& result)
{
    if (lhs < 0 || rhs < 0) {
        return false;
    }
    if (lhs != 0 && rhs > std::numeric_limits<int64_t>::max() / lhs) {
        return false;
    }
    result = lhs * rhs;
    return true;
}

int64_t CeilDiv(int64_t value, int64_t divisor) { return value / divisor + ((value % divisor) != 0 ? 1 : 0); }

bool SameDims(const std::array<int64_t, 4>& lhs, const std::array<int64_t, 4>& rhs) { return lhs == rhs; }

} // namespace

ge::graphStatus INTrainingUpdateV2Tiling::GetPlatformInfo()
{
    auto* platformInfo = context_->GetPlatformInfo();
    if (platformInfo == nullptr) {
        const auto* compileInfo = reinterpret_cast<const INTrainingUpdateV2CompileInfo*>(context_->GetCompileInfo());
        if (compileInfo == nullptr) {
            OP_LOGE(context_->GetNodeName(), "compile info is null");
            return ge::GRAPH_FAILED;
        }
        coreNum_ = compileInfo->coreNum;
        ubSize_ = compileInfo->ubSize;
    } else {
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
        coreNum_ = static_cast<int64_t>(ascendcPlatform.GetCoreNumAiv());
        uint64_t ubSize = 0;
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
        if (ubSize > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
            OP_LOGE(context_->GetNodeName(), "UB size is outside int64 range");
            return ge::GRAPH_FAILED;
        }
        ubSize_ = static_cast<int64_t>(ubSize);
    }
    if (coreNum_ <= 0 || ubSize_ <= 0) {
        OP_LOGE(context_->GetNodeName(), "invalid platform info: coreNum=%ld, ubSize=%ld", coreNum_, ubSize_);
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

bool INTrainingUpdateV2Tiling::ReadShape(const gert::StorageShape* shape, const char* name,
                                         std::array<int64_t, 4>& dims) const
{
    if (shape == nullptr) {
        OP_LOGE(context_->GetNodeName(), "%s shape is null", name);
        return false;
    }
    const gert::Shape& originShape = shape->GetOriginShape();
    if (originShape.GetDimNum() != PUBLIC_RANK) {
        OP_LOGE(context_->GetNodeName(), "%s must be rank 4, actual rank is %zu", name, originShape.GetDimNum());
        return false;
    }
    for (size_t i = 0; i < dims.size(); ++i) {
        dims[i] = originShape.GetDim(i);
        if (dims[i] < 0) {
            OP_LOGE(context_->GetNodeName(), "%s dim %zu must be concrete before tiling, actual value is %ld", name, i,
                    dims[i]);
            return false;
        }
    }
    return true;
}

bool INTrainingUpdateV2Tiling::GetOptionalPresence(size_t index, const char* name, bool& present)
{
    const auto* desc = context_->GetOptionalInputDesc(index);
    const auto* shape = context_->GetOptionalInputShape(index);
    if ((desc == nullptr) != (shape == nullptr)) {
        OP_LOGE(context_->GetNodeName(), "%s descriptor and shape presence are inconsistent", name);
        return false;
    }
    present = desc != nullptr;
    return true;
}

bool INTrainingUpdateV2Tiling::ValidatePublicStatSelf(size_t index, const char* name, bool optional, ge::Format& format,
                                                      std::array<int64_t, 4>& dims)
{
    const auto* desc = optional ? context_->GetOptionalInputDesc(index) : context_->GetInputDesc(index);
    const auto* shape = optional ? context_->GetOptionalInputShape(index) : context_->GetRequiredInputShape(index);
    if (desc == nullptr || shape == nullptr) {
        OP_LOGE(context_->GetNodeName(), "%s is required by the active validation path", name);
        return false;
    }
    if (desc->GetDataType() != ge::DT_FLOAT) {
        OP_LOGE(context_->GetNodeName(), "%s dtype must be float32", name);
        return false;
    }
    format = desc->GetOriginFormat();
    if (!IsPublicFormat(format)) {
        OP_LOGE(context_->GetNodeName(), "%s origin format must be NCHW or NHWC", name);
        return false;
    }
    if (!ReadShape(shape, name, dims)) {
        return false;
    }
    const bool spatialIsOne = (format == ge::FORMAT_NCHW) ? (dims[2] == 1 && dims[3] == 1) :
                                                            (dims[1] == 1 && dims[2] == 1);
    if (!spatialIsOne) {
        OP_LOGE(context_->GetNodeName(), "%s spatial dimensions must both be 1", name);
        return false;
    }
    return true;
}

bool INTrainingUpdateV2Tiling::ValidateExactStat(size_t index, const char* name, bool optional)
{
    ge::Format format = ge::FORMAT_RESERVED;
    std::array<int64_t, 4> dims{};
    if (!ValidatePublicStatSelf(index, name, optional, format, dims)) {
        return false;
    }
    if (format != xFormat_ || !SameDims(dims, statDims_)) {
        OP_LOGE(context_->GetNodeName(), "%s must use x's logical format and exact [N,C,1,1]/[N,1,1,C] shape", name);
        return false;
    }
    return true;
}

bool INTrainingUpdateV2Tiling::ValidateAffine(size_t index, const char* name, int64_t& batchStride)
{
    const size_t optionalSlot = index - INPUT_GAMMA;
    const auto& dims = optionalDims_[optionalSlot];
    if (optionalFormats_[optionalSlot] != xFormat_) {
        OP_LOGE(context_->GetNodeName(), "%s must use the same logical format as x when affine is active", name);
        return false;
    }
    const int64_t g = dims[0];
    const int64_t channel = (xFormat_ == ge::FORMAT_NCHW) ? dims[1] : dims[3];
    if ((g != 1 && g != data_.n) || channel != data_.c) {
        OP_LOGE(context_->GetNodeName(), "%s must have G in {1,N} and C equal to x.C", name);
        return false;
    }
    batchStride = (g == 1) ? 0 : data_.c;
    return true;
}

ge::graphStatus INTrainingUpdateV2Tiling::ValidateRequiredInputs()
{
    const auto* xDesc = context_->GetInputDesc(INPUT_X);
    const auto* xShape = context_->GetRequiredInputShape(INPUT_X);
    if (xDesc == nullptr || xShape == nullptr) {
        OP_LOGE(context_->GetNodeName(), "x descriptor or shape is null");
        return ge::GRAPH_FAILED;
    }
    const ge::DataType xDtype = xDesc->GetDataType();
    if (xDtype != ge::DT_FLOAT16 && xDtype != ge::DT_FLOAT) {
        OP_LOGE(context_->GetNodeName(), "x dtype must be float16 or float32");
        return ge::GRAPH_FAILED;
    }
    xDtypeSize_ = (xDtype == ge::DT_FLOAT16) ? 2 : 4;
    xFormat_ = xDesc->GetOriginFormat();
    if (!IsPublicFormat(xFormat_)) {
        OP_LOGE(context_->GetNodeName(), "x origin format must be NCHW or NHWC");
        return ge::GRAPH_FAILED;
    }
    if (!ReadShape(xShape, "x", xDims_)) {
        return ge::GRAPH_FAILED;
    }

    data_.n = xDims_[0];
    if (xFormat_ == ge::FORMAT_NCHW) {
        data_.c = xDims_[1];
        statDims_ = {data_.n, data_.c, 1, 1};
    } else {
        data_.c = xDims_[3];
        statDims_ = {data_.n, 1, 1, data_.c};
    }
    if (!ValidateExactStat(INPUT_SUM, "sum", false) || !ValidateExactStat(INPUT_SQUARE_SUM, "square_sum", false)) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus INTrainingUpdateV2Tiling::ValidateOptionalInputs()
{
    constexpr std::array<size_t, 4> indexes = {INPUT_GAMMA, INPUT_BETA, INPUT_MEAN, INPUT_VARIANCE};
    constexpr std::array<const char*, 4> names = {"gamma", "beta", "mean", "variance"};
    for (size_t slot = 0; slot < indexes.size(); ++slot) {
        if (!GetOptionalPresence(indexes[slot], names[slot], optionalPresent_[slot])) {
            return ge::GRAPH_FAILED;
        }
        if (!optionalPresent_[slot]) {
            continue;
        }
        if (!ValidatePublicStatSelf(indexes[slot], names[slot], true, optionalFormats_[slot], optionalDims_[slot])) {
            return ge::GRAPH_FAILED;
        }
    }

    data_.hasAffine = optionalPresent_[0] && optionalPresent_[1] ? 1 : 0;
    data_.hasRunning = optionalPresent_[2] && optionalPresent_[3] ? 1 : 0;
    if (data_.hasAffine != 0) {
        if (!ValidateAffine(INPUT_GAMMA, "gamma", data_.gammaBatchStride) ||
            !ValidateAffine(INPUT_BETA, "beta", data_.betaBatchStride)) {
            return ge::GRAPH_FAILED;
        }
    }
    if (data_.hasRunning != 0) {
        if (optionalFormats_[2] != xFormat_ || optionalFormats_[3] != xFormat_ ||
            !SameDims(optionalDims_[2], statDims_) || !SameDims(optionalDims_[3], statDims_)) {
            OP_LOGE(context_->GetNodeName(),
                    "mean and variance must use x's logical format and exact statistics shape when active");
            return ge::GRAPH_FAILED;
        }
    }
    return ge::GRAPH_SUCCESS;
}

bool INTrainingUpdateV2Tiling::CheckOutput(size_t index, const char* name, ge::DataType dtype, ge::Format format,
                                           const std::array<int64_t, 4>& dims) const
{
    const auto* desc = context_->GetOutputDesc(index);
    const auto* shape = context_->GetOutputShape(index);
    if (desc == nullptr || shape == nullptr) {
        OP_LOGE(context_->GetNodeName(), "%s descriptor or shape is null", name);
        return false;
    }
    std::array<int64_t, 4> actualDims{};
    if (!ReadShape(shape, name, actualDims)) {
        return false;
    }
    if (desc->GetDataType() != dtype || desc->GetOriginFormat() != format || !SameDims(actualDims, dims)) {
        OP_LOGE(context_->GetNodeName(), "%s dtype/format/shape does not match the public inference result", name);
        return false;
    }
    return true;
}

ge::graphStatus INTrainingUpdateV2Tiling::ValidateOutputs()
{
    const ge::DataType yDtype = (xDtypeSize_ == 2) ? ge::DT_FLOAT16 : ge::DT_FLOAT;
    if (!CheckOutput(OUTPUT_Y, "y", yDtype, xFormat_, xDims_) ||
        !CheckOutput(OUTPUT_BATCH_MEAN, "batch_mean", ge::DT_FLOAT, xFormat_, statDims_) ||
        !CheckOutput(OUTPUT_BATCH_VARIANCE, "batch_variance", ge::DT_FLOAT, xFormat_, statDims_)) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus INTrainingUpdateV2Tiling::ParseAndValidate()
{
    const auto* attrs = context_->GetAttrs();
    if (attrs == nullptr) {
        OP_LOGE(context_->GetNodeName(), "attributes are null");
        return ge::GRAPH_FAILED;
    }
    const float* momentum = attrs->GetFloat(ATTR_MOMENTUM);
    const float* epsilon = attrs->GetFloat(ATTR_EPSILON);
    data_.momentum = (momentum == nullptr) ? 0.1f : *momentum;
    data_.oneMinusMomentum = 1.0f - data_.momentum;
    data_.epsilon = (epsilon == nullptr) ? 1.0e-5f : *epsilon;

    if (ValidateRequiredInputs() != ge::GRAPH_SUCCESS || ValidateOptionalInputs() != ge::GRAPH_SUCCESS ||
        ValidateOutputs() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    int64_t statElements = 0;
    if (!SafeMul(data_.n, data_.c, statElements)) {
        OP_LOGE(context_->GetNodeName(), "N*C overflows int64");
        return ge::GRAPH_FAILED;
    }
    if (data_.n == 0 || data_.c == 0) {
        data_.r = 0;
        data_.totalElements = 0;
        data_.unitCount = 0;
        data_.unitBlocks = 1;
        data_.rCores = 1;
        data_.rPerCore = 0;
        tilingKey_ = TILING_KEY_EMPTY;
        return ge::GRAPH_SUCCESS;
    }

    const int64_t h = (xFormat_ == ge::FORMAT_NCHW) ? xDims_[2] : xDims_[1];
    const int64_t w = (xFormat_ == ge::FORMAT_NCHW) ? xDims_[3] : xDims_[2];
    if (h <= 0 || w <= 0) {
        OP_LOGE(context_->GetNodeName(), "H and W must be positive when N and C are positive");
        return ge::GRAPH_FAILED;
    }
    if (!SafeMul(h, w, data_.r) || !SafeMul(statElements, data_.r, data_.totalElements)) {
        OP_LOGE(context_->GetNodeName(), "shape product overflows int64");
        return ge::GRAPH_FAILED;
    }
    data_.invR = 1.0f / static_cast<float>(data_.r);
    data_.bessel = (data_.r == 1) ? 0.0f : static_cast<float>(data_.r) / static_cast<float>(data_.r - 1);
    tilingKey_ = (xFormat_ == ge::FORMAT_NCHW) ? TILING_KEY_NCHW : TILING_KEY_NHWC;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus INTrainingUpdateV2Tiling::CalculateNormalTiling()
{
    const int64_t ubAvailable = ubSize_ - RESERVED_UB_BYTES;
    if (ubAvailable <= 0) {
        OP_LOGE(context_->GetNodeName(), "UB size %ld is not greater than reserved bytes %ld", ubSize_,
                RESERVED_UB_BYTES);
        return ge::GRAPH_FAILED;
    }
    const int64_t perElementBytes = 4 * xDtypeSize_;
    data_.tileElems = (ubAvailable / perElementBytes) / VECTOR_LANES * VECTOR_LANES;
    if (data_.tileElems < VECTOR_LANES) {
        OP_LOGE(context_->GetNodeName(), "UB tile has only %ld elements, at least 64 are required", data_.tileElems);
        return ge::GRAPH_FAILED;
    }

    if (xFormat_ == ge::FORMAT_NCHW) {
        if (!SafeMul(data_.n, data_.c, data_.unitCount)) {
            OP_LOGE(context_->GetNodeName(), "NCHW unit count overflows int64");
            return ge::GRAPH_FAILED;
        }
        data_.cTile = 0;
        data_.rowStrideElems = 0;
        data_.rTile = 0;
    } else {
        data_.cTile = std::min(data_.c, CHANNEL_TILE);
        const int64_t rowBytes = data_.cTile * xDtypeSize_;
        const int64_t rowStrideBytes = ((rowBytes + DMA_BLOCK_BYTES - 1) / DMA_BLOCK_BYTES) * DMA_BLOCK_BYTES;
        data_.rowStrideElems = rowStrideBytes / xDtypeSize_;
        data_.rTile = std::min(DMA_MAX_BLOCK_COUNT, data_.tileElems / data_.rowStrideElems);
        if (data_.rTile < 1) {
            OP_LOGE(context_->GetNodeName(), "NHWC rTile must be positive");
            return ge::GRAPH_FAILED;
        }
        int64_t channelUnits = CeilDiv(data_.c, CHANNEL_TILE);
        if (!SafeMul(data_.n, channelUnits, data_.unitCount)) {
            OP_LOGE(context_->GetNodeName(), "NHWC unit count overflows int64");
            return ge::GRAPH_FAILED;
        }
        int64_t rowGmBytes = 0;
        if (!SafeMul(data_.c, xDtypeSize_, rowGmBytes) ||
            rowGmBytes > static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
            OP_LOGE(context_->GetNodeName(), "NHWC row byte stride cannot be represented by DataCopyPad");
            return ge::GRAPH_FAILED;
        }
    }

    data_.unitBlocks = std::min(data_.unitCount, coreNum_);
    if (data_.unitBlocks <= 0) {
        OP_LOGE(context_->GetNodeName(), "normal tiling produced no ownership unit");
        return ge::GRAPH_FAILED;
    }
    data_.rCores = 1;
    if (data_.unitBlocks < coreNum_) {
        const int64_t maxByCore = coreNum_ / data_.unitBlocks;
        const int64_t maxByR = (xFormat_ == ge::FORMAT_NCHW) ? (data_.r / VECTOR_LANES) : data_.r;
        if (maxByR > 1) {
            data_.rCores = std::min(maxByCore, maxByR);
        }
    }
    data_.rPerCore = CeilDiv(data_.r, data_.rCores);

    const int64_t baseUnits = data_.unitCount / data_.unitBlocks;
    data_.formerBlockNum = data_.unitCount % data_.unitBlocks;
    data_.formerUnits = baseUnits + (data_.formerBlockNum != 0 ? 1 : 0);
    data_.latterUnits = baseUnits;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus INTrainingUpdateV2Tiling::FillTilingData()
{
    auto* rawData = context_->GetRawTilingData();
    if (rawData == nullptr || rawData->GetData() == nullptr) {
        OP_LOGE(context_->GetNodeName(), "raw tiling data is null");
        return ge::GRAPH_FAILED;
    }
    auto* tilingData = reinterpret_cast<INTrainingUpdateV2TilingData*>(rawData->GetData());
    *tilingData = data_;
    rawData->SetDataSize(sizeof(INTrainingUpdateV2TilingData));

    int64_t usedCores = 1;
    if (tilingKey_ != TILING_KEY_EMPTY && !SafeMul(data_.unitBlocks, data_.rCores, usedCores)) {
        OP_LOGE(context_->GetNodeName(), "used core count overflows int64");
        return ge::GRAPH_FAILED;
    }
    if (usedCores <= 0 || usedCores > coreNum_) {
        OP_LOGE(context_->GetNodeName(), "invalid used core count %ld (available %ld)", usedCores, coreNum_);
        return ge::GRAPH_FAILED;
    }
    context_->SetBlockDim(static_cast<uint32_t>(usedCores));
    ASCENDC_TPL_SEL_PARAM(context_, tilingKey_);
    size_t* workspaces = context_->GetWorkspaceSizes(1);
    if (workspaces == nullptr) {
        OP_LOGE(context_->GetNodeName(), "workspace size buffer is null");
        return ge::GRAPH_FAILED;
    }
    workspaces[0] = 0;

    OP_LOGI(context_->GetNodeName(),
            "INTrainingUpdateV2 key=%lu N=%ld C=%ld R=%ld units=%ld unitBlocks=%ld rCores=%ld tile=%ld "
            "cTile=%ld rTile=%ld affine=%ld running=%ld",
            tilingKey_, data_.n, data_.c, data_.r, data_.unitCount, data_.unitBlocks, data_.rCores, data_.tileElems,
            data_.cTile, data_.rTile, data_.hasAffine, data_.hasRunning);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus INTrainingUpdateV2Tiling::DoTiling()
{
    if (GetPlatformInfo() != ge::GRAPH_SUCCESS || ParseAndValidate() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (tilingKey_ != TILING_KEY_EMPTY && CalculateNormalTiling() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return FillTilingData();
}

static ge::graphStatus TilingForINTrainingUpdateV2(gert::TilingContext* context)
{
    INTrainingUpdateV2Tiling tiling(context);
    return tiling.DoTiling();
}

static ge::graphStatus TilingPrepareForINTrainingUpdateV2(gert::TilingParseContext* context)
{
    auto* compileInfo = context->GetCompiledInfo<INTrainingUpdateV2CompileInfo>();
    if (compileInfo == nullptr || context->GetPlatformInfo() == nullptr) {
        OP_LOGE(context->GetNodeName(), "compile info or platform info is null");
        return ge::GRAPH_FAILED;
    }
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    compileInfo->coreNum = static_cast<int64_t>(ascendcPlatform.GetCoreNumAiv());
    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    if (ubSize > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
        OP_LOGE(context->GetNodeName(), "UB size is outside int64 range");
        return ge::GRAPH_FAILED;
    }
    compileInfo->ubSize = static_cast<int64_t>(ubSize);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(INTrainingUpdateV2)
    .Tiling(TilingForINTrainingUpdateV2)
    .TilingParse<INTrainingUpdateV2CompileInfo>(TilingPrepareForINTrainingUpdateV2);

} // namespace optiling
