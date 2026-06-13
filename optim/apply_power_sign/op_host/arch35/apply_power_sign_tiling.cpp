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
 * \file apply_power_sign_tiling.cpp
 * \brief ApplyPowerSign Host-side Tiling implementation (arch35 / DAV_3510)
 */

#include "apply_power_sign_tiling.h"
#include <graph/utils/type_utils.h>
#include "platform/platform_ascendc.h"
#include "log/log.h"
#include "register/tilingdata_base.h"
#include "register/op_impl_registry.h"
#include "runtime/rt_external_mem.h"
#include "tiling/math/sign_tiling.h"
#include "tiling/math/exp_tiling.h"
#include "../../op_kernel/arch35/apply_power_sign_tiling_data.h"
#include "../../op_kernel/arch35/apply_power_sign_tiling_key.h"

namespace optiling {

static inline int64_t CeilDiv(int64_t a, int64_t b) { return (a + b - 1) / b; }
static inline int64_t CeilAlign(int64_t a, int64_t align) { return ((a + align - 1) / align) * align; }
static inline int64_t FloorDiv(int64_t a, int64_t b) { return a / b; }
static inline int64_t FloorAlign(int64_t a, int64_t align) { return (a / align) * align; }
static inline int64_t GetUbBlockSize(gert::TilingContext*) { return 256; }

constexpr int64_t MIN_TILING_BITS = 32768;
constexpr int64_t ELEM_ALIGN_FACTOR = 512;
constexpr int64_t ALIGN_256_BYTES = 256;
// Buffer count for UB calculation (covers both FP32 and FP16/BF16 paths)
// BF16 path (arch35): 5 bf16 queues + 6 FP32 buf = 8.5 → 9 buffers (worst case)
constexpr int64_t UB_BUF_COUNT = 9;

static const gert::Shape g_vec_1_shape = {1};

static inline const gert::Shape EnsureNotScalar(const gert::Shape& inShape)
{
    if (inShape.GetDimNum() == 0) {
        return g_vec_1_shape;
    }
    return inShape;
}

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t* ubSize, int64_t* coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    *coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(*coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, *ubSize);
    OP_CHECK_IF(*ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetShapeAttrsInfo(gert::TilingContext* context, int64_t* dim0,
                                          int32_t* dtypeSize, ge::DataType* dataType)
{
    auto varInput = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, varInput);
    auto varShape = EnsureNotScalar(varInput->GetStorageShape());

    auto mInput = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, mInput);
    auto mShape = EnsureNotScalar(mInput->GetStorageShape());

    auto gradInput = context->GetInputShape(2);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradInput);
    auto gradShape = EnsureNotScalar(gradInput->GetStorageShape());

    OP_CHECK_IF(
        varShape.GetShapeSize() != mShape.GetShapeSize() ||
        varShape.GetShapeSize() != gradShape.GetShapeSize(),
        OP_LOGE(context, "ApplyPowerSign: var/m/grad shape mismatch"),
        return ge::GRAPH_FAILED);

    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    *dataType = inputDesc->GetDataType();

    const std::set<ge::DataType> supportedDtype = {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16};
    OP_CHECK_IF(supportedDtype.count(*dataType) == 0,
                OP_LOGE(context, "ApplyPowerSign: unsupported dtype %d", static_cast<int>(*dataType)),
                return ge::GRAPH_FAILED);

    *dim0 = varShape.GetShapeSize();
    *dtypeSize = (*dataType == ge::DT_FLOAT) ? 4 : 2;

    return ge::GRAPH_SUCCESS;
}

// Convert FP16 (IEEE 754 half-precision) bits to float
static float Fp16BitsToFloat(uint16_t h)
{
    uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    uint32_t exponent = (static_cast<uint32_t>(h) & 0x7C00u) >> 10;
    uint32_t mantissa = (static_cast<uint32_t>(h) & 0x03FFu);

    uint32_t fp32Bits;
    if (exponent == 0) {
        if (mantissa == 0) {
            fp32Bits = sign;
        } else {
            exponent = 1;
            while ((mantissa & 0x0400u) == 0) {
                mantissa <<= 1;
                exponent--;
            }
            mantissa &= 0x03FFu;
            fp32Bits = sign | ((exponent + 127 - 15) << 23) | (mantissa << 13);
        }
    } else if (exponent == 31) {
        fp32Bits = sign | 0x7F800000u | (mantissa << 13);
    } else {
        fp32Bits = sign | ((exponent + 127 - 15) << 23) | (mantissa << 13);
    }

    float result;
    (void)memcpy_s(&result, sizeof(float), &fp32Bits, sizeof(uint32_t));
    return result;
}

// Convert BF16 bits to float (BF16 is upper 16 bits of FP32)
static float Bf16BitsToFloat(uint16_t h)
{
    uint32_t fp32Bits = static_cast<uint32_t>(h) << 16;
    float result;
    (void)memcpy_s(&result, sizeof(float), &fp32Bits, sizeof(uint32_t));
    return result;
}

// Read a scalar value from a rank-0 tensor input, handling FP32/FP16/BF16 dtypes
static bool ReadScalarValue(gert::TilingContext* context, int64_t inputIdx,
                             ge::DataType dataType, float* outVal)
{
    const gert::Tensor* constTensor = context->GetInputTensor(inputIdx);
    if (constTensor == nullptr) {
        OP_LOGW(context, "ReadScalarValue: input tensor %ld is nullptr, using default 0.0", inputIdx);
        *outVal = 0.0f;
        return true;
    }

    gert::TensorPlacement placement = constTensor->GetPlacement();

    if (gert::TensorPlacementUtils::IsOnHost(placement)) {
        if (dataType == ge::DT_FLOAT) {
            const float* dataPtr = constTensor->GetData<float>();
            if (dataPtr == nullptr) { *outVal = 0.0f; return true; }
            *outVal = dataPtr[0];
        } else {
            const uint16_t* dataPtr = constTensor->GetData<uint16_t>();
            if (dataPtr == nullptr) { *outVal = 0.0f; return true; }
            if (dataType == ge::DT_FLOAT16) {
                *outVal = Fp16BitsToFloat(dataPtr[0]);
            } else {
                *outVal = Bf16BitsToFloat(dataPtr[0]);
            }
        }
        return true;
    }

    if (gert::TensorPlacementUtils::IsOnDevice(placement)) {
        if (dataType == ge::DT_FLOAT) {
            float hostVal = 0.0f;
            rtError_t ret = rtMemcpy(&hostVal, sizeof(float),
                constTensor->GetData<float>(), sizeof(float), RT_MEMCPY_DEVICE_TO_HOST);
            if (ret != RT_ERROR_NONE) { *outVal = 0.0f; return false; }
            *outVal = hostVal;
        } else {
            uint16_t hostVal = 0;
            rtError_t ret = rtMemcpy(&hostVal, sizeof(uint16_t),
                constTensor->GetData<uint16_t>(), sizeof(uint16_t), RT_MEMCPY_DEVICE_TO_HOST);
            if (ret != RT_ERROR_NONE) { *outVal = 0.0f; return false; }
            if (dataType == ge::DT_FLOAT16) {
                *outVal = Fp16BitsToFloat(hostVal);
            } else {
                *outVal = Bf16BitsToFloat(hostVal);
            }
        }
        return true;
    }

    OP_LOGW(context, "ReadScalarValue: unknown placement %d for input %ld",
            static_cast<int>(placement), inputIdx);
    const float* dataPtr = constTensor->GetData<float>();
    *outVal = (dataPtr != nullptr) ? dataPtr[0] : 0.0f;
    return true;
}

static ge::graphStatus ReadScalarValues(gert::TilingContext* context,
                                         ge::DataType dataType,
                                         float* lrVal, float* logbaseVal,
                                         float* signDecayVal, float* betaVal)
{
    ReadScalarValue(context, 3, dataType, lrVal);
    ReadScalarValue(context, 4, dataType, logbaseVal);
    ReadScalarValue(context, 5, dataType, signDecayVal);
    ReadScalarValue(context, 6, dataType, betaVal);

    return ge::GRAPH_SUCCESS;
}

// Compute sharedTmpSize for Sign/Exp APIs using official tiling interfaces
static uint32_t ComputeSharedTmpSize(gert::TilingContext* context, int64_t dim0)
{
    ge::Shape srcShape(std::vector<int64_t>{dim0});

    uint32_t signMaxSize = 0, signMinSize = 0;
    AscendC::GetSignMaxMinTmpSize(srcShape, static_cast<uint32_t>(sizeof(float)),
        false, signMaxSize, signMinSize);

    uint32_t expMaxSize = 0, expMinSize = 0;
    bool expOk = AscendC::GetExpMaxMinTmpSize(srcShape, static_cast<uint32_t>(sizeof(float)),
        true, expMaxSize, expMinSize);

    uint32_t sharedTmpSize = signMinSize;
    if (expOk && expMinSize > sharedTmpSize) {
        sharedTmpSize = expMinSize;
    }

    if (sharedTmpSize < 256) {
        sharedTmpSize = 256;
    }
    return sharedTmpSize;
}

static ge::graphStatus ApplyPowerSignTilingFunc(gert::TilingContext* context)
{
    OP_LOGI(context->GetNodeName(), "Enter ApplyPowerSignTilingFunc");

    uint64_t ubSize;
    int64_t availableCoreNum;
    OP_CHECK_IF(
        GetPlatformInfo(context, &ubSize, &availableCoreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);

    int64_t dim0;
    int32_t dtypeSize;
    ge::DataType dataType;
    OP_CHECK_IF(
        GetShapeAttrsInfo(context, &dim0, &dtypeSize, &dataType) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetShapeAttrsInfo error"),
        return ge::GRAPH_FAILED);

    ApplyPowerSignTilingData* tiling = context->GetTilingData<ApplyPowerSignTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(
        memset_s(tiling, sizeof(ApplyPowerSignTilingData), 0, sizeof(ApplyPowerSignTilingData)) != EOK,
        OP_LOGE(context, "set tiling data error"),
        return ge::GRAPH_FAILED);

    tiling->dim0 = dim0;
    tiling->dtypeSize = dtypeSize;

    if (dim0 == 0) {
        tiling->coreNum = 1;
        tiling->blockFormer = 0;
        tiling->blockNum = 0;
        context->SetBlockDim(1);
        ASCENDC_TPL_SEL_PARAM(context, static_cast<uint32_t>(dataType), 0);
        return ge::GRAPH_SUCCESS;
    }

    float lrVal = 0.0f, logbaseVal = 0.0f, signDecayVal = 0.0f, betaVal = 0.0f;
    ReadScalarValues(context, dataType, &lrVal, &logbaseVal, &signDecayVal, &betaVal);
    tiling->lrVal = lrVal;
    tiling->logbaseVal = logbaseVal;
    tiling->signDecayVal = signDecayVal;
    tiling->betaVal = betaVal;

    tiling->sharedTmpSize = ComputeSharedTmpSize(context, dim0);

    int64_t minDtypeBits = dtypeSize * 8;
    int64_t coreNum = (dim0 * minDtypeBits + MIN_TILING_BITS - 1) / MIN_TILING_BITS;
    if (coreNum > availableCoreNum) { coreNum = availableCoreNum; }
    if (coreNum < 1) { coreNum = 1; }

    int64_t blockFormer = CeilAlign(CeilDiv(dim0, coreNum), ELEM_ALIGN_FACTOR);
    if (blockFormer > dim0) { blockFormer = dim0; }
    int64_t blockNum = CeilDiv(dim0, blockFormer);

    tiling->coreNum = static_cast<int32_t>(coreNum);
    tiling->blockFormer = blockFormer;
    tiling->blockNum = blockNum;

    int64_t ubBlockSize = GetUbBlockSize(context);
    int64_t availableUb = static_cast<int64_t>(ubSize) - static_cast<int64_t>(tiling->sharedTmpSize);
    if (availableUb < 0) { availableUb = static_cast<int64_t>(ubSize) / 2; }

    int64_t perElemBudget = UB_BUF_COUNT * static_cast<int64_t>(sizeof(float));
    int64_t maxElemNum = FloorDiv(availableUb, perElemBudget);
    int64_t ubFormer = FloorAlign(maxElemNum, ubBlockSize);
    if (ubFormer < ubBlockSize) { ubFormer = ubBlockSize; }

    tiling->ubFormer = ubFormer;

    int64_t ubLoopOfFormerBlock = CeilDiv(blockFormer, ubFormer);
    int64_t ubTailOfFormerBlock = blockFormer - (ubLoopOfFormerBlock - 1) * ubFormer;

    int64_t blockTail = dim0 - (blockNum - 1) * blockFormer;
    int64_t ubLoopOfTailBlock = CeilDiv(blockTail, ubFormer);
    int64_t ubTailOfTailBlock = blockTail - (ubLoopOfTailBlock - 1) * ubFormer;

    tiling->ubLoopOfFormerBlock = ubLoopOfFormerBlock;
    tiling->ubTailOfFormerBlock = ubTailOfFormerBlock;
    tiling->ubLoopOfTailBlock = ubLoopOfTailBlock;
    tiling->ubTailOfTailBlock = ubTailOfTailBlock;

    context->SetBlockDim(static_cast<uint32_t>(blockNum));

    uint32_t dTypeX = static_cast<uint32_t>(dataType);
    ASCENDC_TPL_SEL_PARAM(context, dTypeX, 0);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForApplyPowerSign([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(ApplyPowerSign)
    .Tiling(ApplyPowerSignTilingFunc)
    .TilingParse<ApplyPowerSignCompileInfo>(TilingParseForApplyPowerSign);

} // namespace optiling
