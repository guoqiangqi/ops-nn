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
 * \file bn_inference_tiling_arch35.cpp
 * \brief Checked arch35 tiling for BNInference.
 */
#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include "bn_inference_tiling_arch35.h"
#include "../../op_kernel/arch35/bn_inference_tiling_key.h"
#include "log/log.h"
#include "op_common/op_host/util/platform_util.h"
#include "register/tilingdata_base.h"

using namespace optiling;

BEGIN_TILING_DATA_DEF(BNInferenceTilingDataDef)
TILING_DATA_FIELD_DEF(int64_t, totalTiles);
TILING_DATA_FIELD_DEF(int64_t, baseTilesPerCore);
TILING_DATA_FIELD_DEF(int64_t, extraCoreCount);
TILING_DATA_FIELD_DEF(int64_t, usedCoreNum);
TILING_DATA_FIELD_DEF(int64_t, n);
TILING_DATA_FIELD_DEF(int64_t, c);
TILING_DATA_FIELD_DEF(int64_t, inner);
TILING_DATA_FIELD_DEF(int64_t, tileElements);
TILING_DATA_FIELD_DEF(int64_t, tileRows);
TILING_DATA_FIELD_DEF(int64_t, paramTileLen);
TILING_DATA_FIELD_DEF(int64_t, paramCacheLen);
TILING_DATA_FIELD_DEF(int64_t, innerTileCount);
TILING_DATA_FIELD_DEF(float, epsilon);
// Explicit ABI padding: keep the serialized tiling data layout at 104 bytes.
TILING_DATA_FIELD_DEF(uint32_t, reserved);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(BNInference_1000, BNInferenceTilingDataDef);
REGISTER_TILING_DATA_CLASS(BNInference_2000, BNInferenceTilingDataDef);
REGISTER_TILING_DATA_CLASS(BNInference_2001, BNInferenceTilingDataDef);
REGISTER_TILING_DATA_CLASS(BNInference_2002, BNInferenceTilingDataDef);
REGISTER_TILING_DATA_CLASS(BNInference_2003, BNInferenceTilingDataDef);
REGISTER_TILING_DATA_CLASS(BNInference_2100, BNInferenceTilingDataDef);
REGISTER_TILING_DATA_CLASS(BNInference_2101, BNInferenceTilingDataDef);
REGISTER_TILING_DATA_CLASS(BNInference_2102, BNInferenceTilingDataDef);
REGISTER_TILING_DATA_CLASS(BNInference_2103, BNInferenceTilingDataDef);
REGISTER_TILING_DATA_CLASS(BNInference_3000, BNInferenceTilingDataDef);
REGISTER_TILING_DATA_CLASS(BNInference_3001, BNInferenceTilingDataDef);
REGISTER_TILING_DATA_CLASS(BNInference_3002, BNInferenceTilingDataDef);
REGISTER_TILING_DATA_CLASS(BNInference_3003, BNInferenceTilingDataDef);
REGISTER_TILING_DATA_CLASS(BNInference_3100, BNInferenceTilingDataDef);
REGISTER_TILING_DATA_CLASS(BNInference_3101, BNInferenceTilingDataDef);
REGISTER_TILING_DATA_CLASS(BNInference_3102, BNInferenceTilingDataDef);
REGISTER_TILING_DATA_CLASS(BNInference_3103, BNInferenceTilingDataDef);

namespace {
constexpr int64_t INPUT_X = 0;
constexpr int64_t INPUT_MEAN = 1;
constexpr int64_t INPUT_VARIANCE = 2;
constexpr int64_t INPUT_MOMENTUM = 3;
constexpr int64_t INPUT_SCALE = 4;
constexpr int64_t INPUT_OFFSET = 5;
constexpr int64_t OUTPUT_Y = 0;
constexpr int64_t ATTR_EPSILON = 0;
constexpr int64_t PIPE_META_RESERVE = 16 * 1024;
constexpr int64_t MAX_GENERIC_C_VECTORS = 8;
constexpr int64_t SMALL_CF_Q_LIMIT = 32;
constexpr int64_t SMALL_CL_C_LIMIT = 8;
constexpr int64_t SMALL_CL_MIN_B = 65536;
constexpr int64_t MIN_SMALL_CF_N_PER_CORE = 2;
constexpr int64_t FP32_BYTES = 4;

struct DtypeCombination {
    ge::DataType x;
    ge::DataType statistics;
    ge::DataType momentum;
    ge::DataType affine;
};

const std::array<DtypeCombination, 11> DTYPE_COMBINATIONS = {{
    {ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT16},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_BF16},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16},
    {ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT16},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_BF16, ge::DT_BF16},
    {ge::DT_BF16, ge::DT_BF16, ge::DT_FLOAT, ge::DT_BF16},
    {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT},
    {ge::DT_BF16, ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT},
    {ge::DT_BF16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16},
    {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16},
}};

bool TryAddNonNegative(int64_t lhs, int64_t rhs, int64_t& result)
{
    if (lhs < 0 || rhs < 0 || lhs > std::numeric_limits<int64_t>::max() - rhs) {
        return false;
    }
    result = lhs + rhs;
    return true;
}

bool TryMulNonNegative(int64_t lhs, int64_t rhs, int64_t& result)
{
    if (lhs < 0 || rhs < 0 || (lhs != 0 && rhs > std::numeric_limits<int64_t>::max() / lhs)) {
        return false;
    }
    result = lhs * rhs;
    return true;
}

bool TryCeilDivNonNegative(int64_t value, int64_t divisor, int64_t& result)
{
    if (value < 0 || divisor <= 0) {
        return false;
    }
    result = value / divisor + ((value % divisor) != 0 ? 1 : 0);
    return true;
}

bool TryAlignUpNonNegative(int64_t value, int64_t align, int64_t& result)
{
    if (value < 0 || align <= 0) {
        return false;
    }
    const int64_t remainder = value % align;
    return remainder == 0 ? (result = value, true) : TryAddNonNegative(value, align - remainder, result);
}

bool TryAlignedTensorBytes(int64_t elements, int64_t elementBytes, int64_t align, int64_t& result)
{
    int64_t bytes = 0;
    return TryMulNonNegative(elements, elementBytes, bytes) && TryAlignUpNonNegative(bytes, align, result);
}

int64_t GetDtypeBytes(ge::DataType dtype)
{
    if (dtype == ge::DT_FLOAT) {
        return 4;
    }
    if (dtype == ge::DT_FLOAT16 || dtype == ge::DT_BF16) {
        return 2;
    }
    return 0;
}

bool IsParameterShape(const gert::StorageShape* shape, int64_t c)
{
    return shape != nullptr && shape->GetStorageShape().GetDimNum() == 1 && shape->GetStorageShape().GetDim(0) == c;
}
} // namespace

namespace optiling {
ge::graphStatus BNInferenceTiling::GetPlatformInfo()
{
    auto platformInfo = context_->GetPlatformInfo();
    if (platformInfo != nullptr) {
        auto platform = platform_ascendc::PlatformAscendC(platformInfo);
        coreNum_ = static_cast<int64_t>(platform.GetCoreNumAiv());
        uint64_t ubSize = 0;
        platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
        OP_CHECK_IF(ubSize > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()),
                    OP_LOGE(context_, "BNInference: UB size exceeds int64"), return ge::GRAPH_FAILED);
        ubSize_ = static_cast<int64_t>(ubSize);
        vectorLength_ = static_cast<int64_t>(Ops::Base::GetVRegSize(context_));
        blockSize_ = static_cast<int64_t>(Ops::Base::GetUbBlockSize(context_));
    } else {
        auto compileInfo = reinterpret_cast<const BNInferenceCompileInfo*>(context_->GetCompileInfo());
        OP_CHECK_NULL_WITH_CONTEXT(context_, compileInfo);
        coreNum_ = compileInfo->coreNum;
        ubSize_ = compileInfo->ubSize;
        vectorLength_ = compileInfo->vectorLength;
        blockSize_ = compileInfo->blockSize;
    }
    OP_CHECK_IF(coreNum_ <= 0 || ubSize_ <= PIPE_META_RESERVE || vectorLength_ <= 0 || blockSize_ <= 0,
                OP_LOGE(context_, "BNInference: invalid platform values core=%ld ub=%ld vreg=%ld block=%ld", coreNum_,
                        ubSize_, vectorLength_, blockSize_),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(vectorLength_ % FP32_BYTES != 0,
                OP_LOGE(context_, "BNInference: vector length %ld is not divisible by fp32 bytes", vectorLength_),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus BNInferenceTiling::ValidateAndReadInputs()
{
    const auto* xDesc = context_->GetInputDesc(INPUT_X);
    const auto* meanDesc = context_->GetInputDesc(INPUT_MEAN);
    const auto* varianceDesc = context_->GetInputDesc(INPUT_VARIANCE);
    const auto* momentumDesc = context_->GetInputDesc(INPUT_MOMENTUM);
    OP_CHECK_NULL_WITH_CONTEXT(context_, xDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context_, meanDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context_, varianceDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context_, momentumDesc);
    const auto* xShapePtr = context_->GetRequiredInputShape(INPUT_X);
    const auto* meanShapePtr = context_->GetRequiredInputShape(INPUT_MEAN);
    const auto* varianceShapePtr = context_->GetRequiredInputShape(INPUT_VARIANCE);
    const auto* momentumShapePtr = context_->GetRequiredInputShape(INPUT_MOMENTUM);
    OP_CHECK_NULL_WITH_CONTEXT(context_, xShapePtr);
    OP_CHECK_NULL_WITH_CONTEXT(context_, meanShapePtr);
    OP_CHECK_NULL_WITH_CONTEXT(context_, varianceShapePtr);
    OP_CHECK_NULL_WITH_CONTEXT(context_, momentumShapePtr);

    const auto* scaleDesc = context_->GetOptionalInputDesc(INPUT_SCALE);
    const auto* offsetDesc = context_->GetOptionalInputDesc(INPUT_OFFSET);
    const auto* scaleShapePtr = context_->GetOptionalInputShape(INPUT_SCALE);
    const auto* offsetShapePtr = context_->GetOptionalInputShape(INPUT_OFFSET);
    OP_CHECK_IF((scaleDesc == nullptr) != (scaleShapePtr == nullptr),
                OP_LOGE(context_, "BNInference: scale descriptor and shape presence differ"), return ge::GRAPH_FAILED);
    OP_CHECK_IF((offsetDesc == nullptr) != (offsetShapePtr == nullptr),
                OP_LOGE(context_, "BNInference: offset descriptor and shape presence differ"), return ge::GRAPH_FAILED);
    hasScale_ = scaleDesc != nullptr;
    hasOffset_ = offsetDesc != nullptr;

    const gert::Shape& xShape = xShapePtr->GetStorageShape();
    const int64_t rank = static_cast<int64_t>(xShape.GetDimNum());
    const ge::Format xFormat = xDesc->GetStorageFormat();
    channelLast_ = xFormat == ge::FORMAT_NHWC || xFormat == ge::FORMAT_NDHWC;
    const bool validFeature = (xFormat == ge::FORMAT_NCHW && rank == 4) || (xFormat == ge::FORMAT_NHWC && rank == 4) ||
                              (xFormat == ge::FORMAT_NCDHW && rank == 5) || (xFormat == ge::FORMAT_NDHWC && rank == 5);
    OP_CHECK_IF(!validFeature,
                OP_LOGE(context_,
                        "BNInference: x format/rank pair (%d, %ld) must be NCHW/NHWC rank 4 or "
                        "NCDHW/NDHWC rank 5",
                        static_cast<int>(xFormat), rank),
                return ge::GRAPH_FAILED);

    bool hasZeroDim = false;
    for (int64_t i = 0; i < rank; ++i) {
        const int64_t dim = xShape.GetDim(i);
        OP_CHECK_IF(dim < 0, OP_LOGE(context_, "BNInference: runtime x dim %ld is negative", i),
                    return ge::GRAPH_FAILED);
        hasZeroDim = hasZeroDim || dim == 0;
    }
    n_ = xShape.GetDim(0);
    c_ = channelLast_ ? xShape.GetDim(rank - 1) : xShape.GetDim(1);

    const auto* yDesc = context_->GetOutputDesc(OUTPUT_Y);
    const auto* yShapePtr = context_->GetOutputShape(OUTPUT_Y);
    OP_CHECK_NULL_WITH_CONTEXT(context_, yDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context_, yShapePtr);
    const gert::Shape& yShape = yShapePtr->GetStorageShape();
    OP_CHECK_IF(yShape.GetDimNum() != xShape.GetDimNum(), OP_LOGE(context_, "BNInference: y rank must equal x rank"),
                return ge::GRAPH_FAILED);
    for (size_t i = 0; i < xShape.GetDimNum(); ++i) {
        OP_CHECK_IF(yShape.GetDim(i) != xShape.GetDim(i),
                    OP_LOGE(context_, "BNInference: y dim %zu (%ld) differs from x (%ld)", i, yShape.GetDim(i),
                            xShape.GetDim(i)),
                    return ge::GRAPH_FAILED);
    }
    OP_CHECK_IF(yDesc->GetStorageFormat() != xFormat,
                OP_LOGE(context_, "BNInference: y format %d differs from x format %d",
                        static_cast<int>(yDesc->GetStorageFormat()), static_cast<int>(xFormat)),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(yDesc->GetDataType() != xDesc->GetDataType(),
                OP_LOGE(context_, "BNInference: y dtype %d differs from x dtype %d",
                        static_cast<int>(yDesc->GetDataType()), static_cast<int>(xDesc->GetDataType())),
                return ge::GRAPH_FAILED);

    const auto checkNdFormat = [this](const gert::CompileTimeTensorDesc* desc, const char* name) {
        if (desc->GetStorageFormat() != ge::FORMAT_ND) {
            OP_LOGE(context_, "BNInference: %s format %d must be ND", name, static_cast<int>(desc->GetStorageFormat()));
            return false;
        }
        return true;
    };
    OP_CHECK_IF(!checkNdFormat(meanDesc, "mean") || !checkNdFormat(varianceDesc, "variance") ||
                    !checkNdFormat(momentumDesc, "momentum") || (hasScale_ && !checkNdFormat(scaleDesc, "scale")) ||
                    (hasOffset_ && !checkNdFormat(offsetDesc, "offset")),
                OP_LOGE(context_, "BNInference: parameter format validation failed"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(!IsParameterShape(meanShapePtr, c_) || !IsParameterShape(varianceShapePtr, c_),
                OP_LOGE(context_, "BNInference: mean and variance must both have shape [C]=[%ld]", c_),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(hasScale_ && !IsParameterShape(scaleShapePtr, c_),
                OP_LOGE(context_, "BNInference: scale must have shape [C]=[%ld]", c_), return ge::GRAPH_FAILED);
    OP_CHECK_IF(hasOffset_ && !IsParameterShape(offsetShapePtr, c_),
                OP_LOGE(context_, "BNInference: offset must have shape [C]=[%ld]", c_), return ge::GRAPH_FAILED);

    const gert::Shape& momentumShape = momentumShapePtr->GetStorageShape();
    const bool validMomentumShape = momentumShape.GetDimNum() == 0 ||
                                    (momentumShape.GetDimNum() == 1 &&
                                     (momentumShape.GetDim(0) == 1 || momentumShape.GetDim(0) == c_));
    OP_CHECK_IF(!validMomentumShape,
                OP_LOGE(context_, "BNInference: momentum must have rank 0 shape [] or rank 1 shape [1]/[C]"),
                return ge::GRAPH_FAILED);

    const ge::DataType xDtype = xDesc->GetDataType();
    const ge::DataType meanDtype = meanDesc->GetDataType();
    const ge::DataType varianceDtype = varianceDesc->GetDataType();
    const ge::DataType momentumDtype = momentumDesc->GetDataType();
    bool dtypeMatched = false;
    for (const DtypeCombination& combination : DTYPE_COMBINATIONS) {
        if (xDtype == combination.x && meanDtype == combination.statistics && varianceDtype == combination.statistics &&
            momentumDtype == combination.momentum && (!hasScale_ || scaleDesc->GetDataType() == combination.affine) &&
            (!hasOffset_ || offsetDesc->GetDataType() == combination.affine)) {
            dtypeMatched = true;
            break;
        }
    }
    OP_CHECK_IF(!dtypeMatched, OP_LOGE(context_, "BNInference: input dtypes do not match any supported row"),
                return ge::GRAPH_FAILED);
    xBytes_ = GetDtypeBytes(xDtype);
    meanBytes_ = GetDtypeBytes(meanDtype);
    varianceBytes_ = GetDtypeBytes(varianceDtype);
    scaleBytes_ = hasScale_ ? GetDtypeBytes(scaleDesc->GetDataType()) : 0;
    offsetBytes_ = hasOffset_ ? GetDtypeBytes(offsetDesc->GetDataType()) : 0;
    OP_CHECK_IF(xBytes_ == 0 || meanBytes_ == 0 || varianceBytes_ == 0 || (hasScale_ && scaleBytes_ == 0) ||
                    (hasOffset_ && offsetBytes_ == 0),
                OP_LOGE(context_, "BNInference: failed to resolve dtype byte size"), return ge::GRAPH_FAILED);

    auto attrs = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, attrs);
    const float* epsilon = attrs->GetFloat(ATTR_EPSILON);
    epsilon_ = epsilon == nullptr ? 1e-5f : *epsilon;

    empty_ = hasZeroDim;
    if (empty_) {
        totalElements_ = 0;
        inner_ = 0;
        return ge::GRAPH_SUCCESS;
    }

    inner_ = 1;
    if (channelLast_) {
        for (int64_t i = 0; i < rank - 1; ++i) {
            OP_CHECK_IF(!TryMulNonNegative(inner_, xShape.GetDim(i), inner_),
                        OP_LOGE(context_, "BNInference: channel-last outer product overflows int64"),
                        return ge::GRAPH_FAILED);
        }
        OP_CHECK_IF(!TryMulNonNegative(inner_, c_, totalElements_),
                    OP_LOGE(context_, "BNInference: total element count overflows int64"), return ge::GRAPH_FAILED);
    } else {
        for (int64_t i = 2; i < rank; ++i) {
            OP_CHECK_IF(!TryMulNonNegative(inner_, xShape.GetDim(i), inner_),
                        OP_LOGE(context_, "BNInference: channel-first spatial product overflows int64"),
                        return ge::GRAPH_FAILED);
        }
        int64_t nc = 0;
        OP_CHECK_IF(!TryMulNonNegative(n_, c_, nc) || !TryMulNonNegative(nc, inner_, totalElements_),
                    OP_LOGE(context_, "BNInference: total element count overflows int64"), return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

bool BNInferenceTiling::GetParamLedger(int64_t paramLen, int64_t cacheLen, bool packed, int64_t& fixedBytes) const
{
    fixedBytes = 0;
    const auto addSource = [this, paramLen, &fixedBytes](int64_t elementBytes) {
        int64_t aligned = 0;
        int64_t doubled = 0;
        int64_t total = 0;
        return TryAlignedTensorBytes(paramLen, elementBytes, blockSize_, aligned) &&
               TryMulNonNegative(aligned, 2, doubled) && TryAddNonNegative(fixedBytes, doubled, total) &&
               (fixedBytes = total, true);
    };
    if (!addSource(meanBytes_) || !addSource(varianceBytes_) || (hasScale_ && !addSource(scaleBytes_)) ||
        (hasOffset_ && !addSource(offsetBytes_))) {
        return false;
    }

    int64_t cacheBytes = 0;
    int64_t cacheCount = (packed ? 3 : 2) + (hasScale_ ? 1 : 0) + (hasOffset_ ? 1 : 0);
    int64_t allCacheBytes = 0;
    int64_t total = 0;
    return TryAlignedTensorBytes(cacheLen, FP32_BYTES, blockSize_, cacheBytes) &&
           TryMulNonNegative(cacheBytes, cacheCount, allCacheBytes) &&
           TryAddNonNegative(fixedBytes, allCacheBytes, total) && (fixedBytes = total, true);
}

bool BNInferenceTiling::TrySelectPackedChannelFirst()
{
    int64_t q = 0;
    int64_t twiceCore = 0;
    if (!TryMulNonNegative(c_, inner_, q) || q <= 0 || q > SMALL_CF_Q_LIMIT ||
        !TryMulNonNegative(coreNum_, MIN_SMALL_CF_N_PER_CORE, twiceCore) || n_ <= twiceCore) {
        return false;
    }
    const int64_t vlFp32 = vectorLength_ / FP32_BYTES;
    const int64_t cacheLen = (vlFp32 / q) * q;
    if (cacheLen <= 0) {
        return false;
    }
    int64_t fixedBytes = 0;
    if (!GetParamLedger(c_, cacheLen, true, fixedBytes)) {
        return false;
    }
    int64_t unavailable = 0;
    if (!TryAddNonNegative(PIPE_META_RESERVE, fixedBytes, unavailable) || unavailable >= ubSize_) {
        return false;
    }
    int64_t bytesPerRow = 0;
    int64_t fourBytesPerRow = 0;
    if (!TryMulNonNegative(q, xBytes_, bytesPerRow) || !TryMulNonNegative(bytesPerRow, 4, fourBytesPerRow) ||
        fourBytesPerRow <= 0) {
        return false;
    }
    int64_t rows = std::min(n_, (ubSize_ - unavailable) / fourBytesPerRow);
    const int64_t dmaRows = static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) / bytesPerRow;
    rows = std::min(rows, dmaRows);
    rows = std::min(rows, static_cast<int64_t>(std::numeric_limits<uint16_t>::max()) / q);
    while (rows > 0) {
        int64_t elements = 0;
        int64_t xyOne = 0;
        int64_t xyAll = 0;
        int64_t ledger = 0;
        if (TryMulNonNegative(rows, q, elements) && TryAlignedTensorBytes(elements, xBytes_, blockSize_, xyOne) &&
            TryMulNonNegative(xyOne, 4, xyAll) && TryAddNonNegative(unavailable, xyAll, ledger) && ledger <= ubSize_) {
            break;
        }
        --rows;
    }
    if (rows <= 0) {
        return false;
    }
    int64_t tiles = 0;
    if (!TryCeilDivNonNegative(n_, rows, tiles)) {
        return false;
    }
    tileRows_ = rows;
    tileElements_ = q;
    paramTileLen_ = c_;
    paramCacheLen_ = cacheLen;
    innerTileCount_ = tiles;
    totalTiles_ = tiles;
    tilingKey_ = BNInferenceKey::CF_PACKED_BASE + BNInferenceKey::OptionalMask(hasScale_, hasOffset_);
    return true;
}

bool BNInferenceTiling::TrySelectPackedChannelLast()
{
    if (c_ <= 0 || c_ > SMALL_CL_C_LIMIT || inner_ < SMALL_CL_MIN_B) {
        return false;
    }
    const int64_t vlFp32 = vectorLength_ / FP32_BYTES;
    const int64_t cacheLen = (vlFp32 / c_) * c_;
    if (cacheLen <= 0) {
        return false;
    }
    int64_t fixedBytes = 0;
    if (!GetParamLedger(c_, cacheLen, true, fixedBytes)) {
        return false;
    }
    int64_t unavailable = 0;
    if (!TryAddNonNegative(PIPE_META_RESERVE, fixedBytes, unavailable) || unavailable >= ubSize_) {
        return false;
    }
    int64_t bytesPerRow = 0;
    int64_t fourBytesPerRow = 0;
    if (!TryMulNonNegative(c_, xBytes_, bytesPerRow) || !TryMulNonNegative(bytesPerRow, 4, fourBytesPerRow) ||
        fourBytesPerRow <= 0) {
        return false;
    }
    int64_t rows = std::min(inner_, (ubSize_ - unavailable) / fourBytesPerRow);
    const int64_t dmaRows = static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) / bytesPerRow;
    rows = std::min(rows, dmaRows);
    rows = std::min(rows, static_cast<int64_t>(std::numeric_limits<uint16_t>::max()) / c_);
    while (rows > 0) {
        int64_t elements = 0;
        int64_t xyOne = 0;
        int64_t xyAll = 0;
        int64_t ledger = 0;
        if (TryMulNonNegative(rows, c_, elements) && TryAlignedTensorBytes(elements, xBytes_, blockSize_, xyOne) &&
            TryMulNonNegative(xyOne, 4, xyAll) && TryAddNonNegative(unavailable, xyAll, ledger) && ledger <= ubSize_) {
            break;
        }
        --rows;
    }
    if (rows <= 0) {
        return false;
    }
    int64_t tiles = 0;
    if (!TryCeilDivNonNegative(inner_, rows, tiles)) {
        return false;
    }
    tileRows_ = rows;
    tileElements_ = c_;
    paramTileLen_ = c_;
    paramCacheLen_ = cacheLen;
    innerTileCount_ = tiles;
    totalTiles_ = tiles;
    tilingKey_ = BNInferenceKey::CL_PACKED_BASE + BNInferenceKey::OptionalMask(hasScale_, hasOffset_);
    return true;
}

bool BNInferenceTiling::SelectGenericChannelFirst()
{
    int64_t fixedBytes = 0;
    if (!GetParamLedger(1, 1, false, fixedBytes)) {
        return false;
    }
    int64_t unavailable = 0;
    if (!TryAddNonNegative(PIPE_META_RESERVE, fixedBytes, unavailable) || unavailable >= ubSize_) {
        return false;
    }
    int64_t perElement = 0;
    if (!TryMulNonNegative(xBytes_, 4, perElement) || perElement <= 0) {
        return false;
    }
    int64_t tile = std::min(inner_, (ubSize_ - unavailable) / perElement);
    tile = std::min(tile, static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) / xBytes_);
    tile = std::min(tile, static_cast<int64_t>(std::numeric_limits<uint16_t>::max()));
    while (tile > 0) {
        int64_t xyOne = 0;
        int64_t xyAll = 0;
        int64_t ledger = 0;
        if (TryAlignedTensorBytes(tile, xBytes_, blockSize_, xyOne) && TryMulNonNegative(xyOne, 4, xyAll) &&
            TryAddNonNegative(unavailable, xyAll, ledger) && ledger <= ubSize_) {
            break;
        }
        --tile;
    }
    if (tile <= 0) {
        return false;
    }
    int64_t innerTiles = 0;
    int64_t nc = 0;
    int64_t total = 0;
    if (!TryCeilDivNonNegative(inner_, tile, innerTiles) || !TryMulNonNegative(n_, c_, nc) ||
        !TryMulNonNegative(nc, innerTiles, total)) {
        return false;
    }
    tileElements_ = tile;
    tileRows_ = 1;
    paramTileLen_ = 1;
    paramCacheLen_ = 1;
    innerTileCount_ = innerTiles;
    totalTiles_ = total;
    tilingKey_ = BNInferenceKey::CF_GENERIC_BASE + BNInferenceKey::OptionalMask(hasScale_, hasOffset_);
    return true;
}

bool BNInferenceTiling::SelectGenericChannelLast()
{
    const int64_t vlFp32 = vectorLength_ / FP32_BYTES;
    int64_t maxCTile = 0;
    if (!TryMulNonNegative(vlFp32, MAX_GENERIC_C_VECTORS, maxCTile)) {
        return false;
    }
    int64_t cTile = std::min(c_, maxCTile);
    if (cTile > vlFp32) {
        cTile = (cTile / vlFp32) * vlFp32;
    }
    while (cTile > 0) {
        int64_t fixedBytes = 0;
        int64_t unavailable = 0;
        int64_t perRowElements = 0;
        int64_t perRowBytes = 0;
        int64_t rows = 0;
        if (GetParamLedger(cTile, cTile, false, fixedBytes) &&
            TryAddNonNegative(PIPE_META_RESERVE, fixedBytes, unavailable) && unavailable < ubSize_ &&
            TryMulNonNegative(cTile, xBytes_, perRowElements) && TryMulNonNegative(perRowElements, 4, perRowBytes) &&
            perRowBytes > 0 && perRowElements <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
            rows = std::min(inner_, (ubSize_ - unavailable) / perRowBytes);
            rows = std::min(rows, static_cast<int64_t>(std::numeric_limits<uint16_t>::max()));
            while (rows > 0) {
                int64_t elements = 0;
                int64_t xyOne = 0;
                int64_t xyAll = 0;
                int64_t ledger = 0;
                if (TryMulNonNegative(rows, cTile, elements) &&
                    TryAlignedTensorBytes(elements, xBytes_, blockSize_, xyOne) && TryMulNonNegative(xyOne, 4, xyAll) &&
                    TryAddNonNegative(unavailable, xyAll, ledger) && ledger <= ubSize_) {
                    break;
                }
                --rows;
            }
        }
        if (rows > 0) {
            int64_t cBlocks = 0;
            int64_t bBlocks = 0;
            int64_t total = 0;
            if (!TryCeilDivNonNegative(c_, cTile, cBlocks) || !TryCeilDivNonNegative(inner_, rows, bBlocks) ||
                !TryMulNonNegative(cBlocks, bBlocks, total)) {
                return false;
            }
            tileElements_ = cTile;
            tileRows_ = rows;
            paramTileLen_ = cTile;
            paramCacheLen_ = cTile;
            innerTileCount_ = bBlocks;
            totalTiles_ = total;
            tilingKey_ = BNInferenceKey::CL_GENERIC_BASE + BNInferenceKey::OptionalMask(hasScale_, hasOffset_);
            return true;
        }
        if (cTile <= vlFp32) {
            cTile = 0;
        } else {
            cTile -= vlFp32;
        }
    }
    return false;
}

ge::graphStatus BNInferenceTiling::SelectTiling()
{
    if (empty_) {
        tilingKey_ = BNInferenceKey::EMPTY;
        totalTiles_ = 0;
        usedCoreNum_ = 1;
        return ge::GRAPH_SUCCESS;
    }
    const bool selected = channelLast_ ? (TrySelectPackedChannelLast() || SelectGenericChannelLast()) :
                                         (TrySelectPackedChannelFirst() || SelectGenericChannelFirst());
    OP_CHECK_IF(!selected || totalTiles_ <= 0, OP_LOGE(context_, "BNInference: no UB-safe tiling can be selected"),
                return ge::GRAPH_FAILED);
    usedCoreNum_ = std::min(coreNum_, totalTiles_);
    OP_CHECK_IF(usedCoreNum_ <= 0 || static_cast<uint64_t>(usedCoreNum_) > std::numeric_limits<uint32_t>::max(),
                OP_LOGE(context_, "BNInference: invalid used core count %ld", usedCoreNum_), return ge::GRAPH_FAILED);
    baseTilesPerCore_ = totalTiles_ / usedCoreNum_;
    extraCoreCount_ = totalTiles_ % usedCoreNum_;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus BNInferenceTiling::FillTilingData()
{
    auto raw = context_->GetRawTilingData();
    OP_CHECK_NULL_WITH_CONTEXT(context_, raw);
    OP_CHECK_IF(raw->GetData() == nullptr || raw->GetCapacity() < sizeof(BNInferenceTilingData),
                OP_LOGE(context_, "BNInference: raw tiling buffer capacity %zu is smaller than %zu", raw->GetCapacity(),
                        sizeof(BNInferenceTilingData)),
                return ge::GRAPH_FAILED);
    auto* data = reinterpret_cast<BNInferenceTilingData*>(raw->GetData());
    data->totalTiles = totalTiles_;
    data->baseTilesPerCore = baseTilesPerCore_;
    data->extraCoreCount = extraCoreCount_;
    data->usedCoreNum = usedCoreNum_;
    data->n = n_;
    data->c = c_;
    data->inner = inner_;
    data->tileElements = tileElements_;
    data->tileRows = tileRows_;
    data->paramTileLen = paramTileLen_;
    data->paramCacheLen = paramCacheLen_;
    data->innerTileCount = innerTileCount_;
    data->epsilon = epsilon_;
    data->reserved = 0;
    raw->SetDataSize(sizeof(BNInferenceTilingData));
    OP_CHECK_IF(context_->SetTilingKey(tilingKey_) != ge::GRAPH_SUCCESS,
                OP_LOGE(context_, "BNInference: failed to set tiling key %lu", tilingKey_), return ge::GRAPH_FAILED);
    OP_CHECK_IF(context_->SetBlockDim(static_cast<uint32_t>(usedCoreNum_)) != ge::GRAPH_SUCCESS,
                OP_LOGE(context_, "BNInference: failed to set block dim %ld", usedCoreNum_), return ge::GRAPH_FAILED);
    size_t* workspace = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspace);
    workspace[0] = 0;
    OP_LOGI(context_,
            "BNInference tiling key=%lu tiles=%ld cores=%ld base=%ld extra=%ld N=%ld C=%ld inner=%ld "
            "tileElements=%ld tileRows=%ld param=%ld cache=%ld epsilon=%f",
            tilingKey_, totalTiles_, usedCoreNum_, baseTilesPerCore_, extraCoreCount_, n_, c_, inner_, tileElements_,
            tileRows_, paramTileLen_, paramCacheLen_, epsilon_);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus BNInferenceTiling::DoTiling()
{
    if (GetPlatformInfo() != ge::GRAPH_SUCCESS || ValidateAndReadInputs() != ge::GRAPH_SUCCESS ||
        SelectTiling() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return FillTilingData();
}

static ge::graphStatus TilingForBNInference(gert::TilingContext* context)
{
    BNInferenceTiling tiling(context);
    return tiling.DoTiling();
}

static ge::graphStatus TilingPrepareForBNInference(gert::TilingParseContext* context)
{
    auto compileInfo = context->GetCompiledInfo<BNInferenceCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto platform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->coreNum = static_cast<int64_t>(platform.GetCoreNumAiv());
    uint64_t ubSize = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()),
                OP_LOGE(context, "BNInference: UB size exceeds int64"), return ge::GRAPH_FAILED);
    compileInfo->ubSize = static_cast<int64_t>(ubSize);
    compileInfo->vectorLength = static_cast<int64_t>(Ops::Base::GetVRegSize(context));
    compileInfo->blockSize = static_cast<int64_t>(Ops::Base::GetUbBlockSize(context));
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(BNInference)
    .Tiling(TilingForBNInference)
    .TilingParse<BNInferenceCompileInfo>(TilingPrepareForBNInference);
} // namespace optiling
