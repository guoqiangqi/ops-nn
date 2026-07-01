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
 * \brief ApplyPowerSignD Host-side Tiling implementation (arch35 / DAV_3510)
 */

#include "apply_power_sign_d_tiling.h"
#include <graph/utils/type_utils.h>
#include "platform/platform_ascendc.h"
#include "log/log.h"
#include "register/tilingdata_base.h"
#include "register/op_impl_registry.h"
#include "tiling/math/sign_tiling.h"
#include "tiling/math/exp_tiling.h"
#include "../../op_kernel/arch35/apply_power_sign_d_tiling_data.h"
#include "../../op_kernel/arch35/apply_power_sign_d_tiling_key.h"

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

    auto gradInput = context->GetInputShape(6);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradInput);
    auto gradShape = EnsureNotScalar(gradInput->GetStorageShape());

    OP_CHECK_IF(
        varShape.GetShapeSize() != mShape.GetShapeSize() ||
        varShape.GetShapeSize() != gradShape.GetShapeSize(),
        OP_LOGE(context, "ApplyPowerSignD: var/m/grad shape mismatch"),
        return ge::GRAPH_FAILED);

    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    *dataType = inputDesc->GetDataType();

    const std::set<ge::DataType> supportedDtype = {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16};
    OP_CHECK_IF(supportedDtype.count(*dataType) == 0,
                OP_LOGE(context, "ApplyPowerSignD: unsupported dtype %d", static_cast<int>(*dataType)),
                return ge::GRAPH_FAILED);

    *dim0 = varShape.GetShapeSize();
    *dtypeSize = (*dataType == ge::DT_FLOAT) ? 4 : 2;

    return ge::GRAPH_SUCCESS;
}

// Compute sharedTmpSize for Sign/Exp APIs using official tiling interfaces
static uint32_t ComputeSharedTmpSize(int64_t tileSize)
{
    ge::Shape srcShape(std::vector<int64_t>{tileSize});

    uint32_t signMaxSize = 0, signMinSize = 0;
    AscendC::GetSignMaxMinTmpSize(srcShape, static_cast<uint32_t>(sizeof(float)),
        false, signMaxSize, signMinSize);

    uint32_t expMaxSize = 0, expMinSize = 0;
    bool expOk = AscendC::GetExpMaxMinTmpSize(srcShape, static_cast<uint32_t>(sizeof(float)),
        false, expMaxSize, expMinSize);

    uint32_t sharedTmpSize = signMinSize;
    if (expOk && expMinSize > sharedTmpSize) {
        sharedTmpSize = expMinSize;
    }

    if (sharedTmpSize < 2048) {
        sharedTmpSize = 2048;
    }
    return sharedTmpSize;
}

static ge::graphStatus ApplyPowerSignTilingFunc(gert::TilingContext* context)
{
    OP_LOGI(context->GetNodeName(), "Enter ApplyPowerSignDTilingFunc");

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

    ApplyPowerSignTilingData tilingData = {};

    tilingData.dim0 = dim0;
    tilingData.dtypeSize = dtypeSize;
    tilingData.elemNum = dim0;
    tilingData.scheMode = 0;

    if (dim0 == 0) {
        tilingData.coreNum = 1;
        tilingData.blockFormer = 0;
        tilingData.blockNum = 0;
        tilingData.ubFormer = 0;
        context->SetBlockDim(1);
        ASCENDC_TPL_SEL_PARAM(context, static_cast<uint32_t>(dataType), 0);
        auto rawTiling = context->GetRawTilingData();
        OP_CHECK_NULL_WITH_CONTEXT(context, rawTiling);
        memcpy_s(rawTiling->GetData(), rawTiling->GetCapacity(),
                 reinterpret_cast<void*>(&tilingData), sizeof(tilingData));
        rawTiling->SetDataSize(sizeof(tilingData));
        return ge::GRAPH_SUCCESS;
    }

    int64_t minDtypeBits = dtypeSize * 8;
    int64_t coreNum = (dim0 * minDtypeBits + MIN_TILING_BITS - 1) / MIN_TILING_BITS;
    if (coreNum > availableCoreNum) { coreNum = availableCoreNum; }
    if (coreNum < 1) { coreNum = 1; }

    int64_t blockFormer = CeilAlign(CeilDiv(dim0, coreNum), ELEM_ALIGN_FACTOR);
    if (blockFormer > dim0) { blockFormer = dim0; }
    int64_t blockNum = CeilDiv(dim0, blockFormer);

    tilingData.coreNum = static_cast<int32_t>(coreNum);
    tilingData.blockFormer = blockFormer;
    tilingData.blockNum = blockNum;

    int64_t ubBlockSize = GetUbBlockSize(context);
    int64_t perElemBudget = UB_BUF_COUNT * static_cast<int64_t>(sizeof(float));
    int64_t maxElemNum = FloorDiv(static_cast<int64_t>(ubSize), perElemBudget);
    int64_t ubFormer = FloorAlign(maxElemNum, ubBlockSize);
    if (ubFormer < ubBlockSize) { ubFormer = ubBlockSize; }

    uint32_t sharedTmpSize = ComputeSharedTmpSize(ubFormer);
    int64_t availableUb = static_cast<int64_t>(ubSize) - static_cast<int64_t>(sharedTmpSize);
    if (availableUb < 0) { availableUb = static_cast<int64_t>(ubSize) / 2; }
    maxElemNum = FloorDiv(availableUb, perElemBudget);
    ubFormer = FloorAlign(maxElemNum, ubBlockSize);
    if (ubFormer < ubBlockSize) { ubFormer = ubBlockSize; }

    tilingData.sharedTmpSize = sharedTmpSize;
    tilingData.ubFormer = static_cast<int32_t>(ubFormer);

    int64_t ubLoopOfFormerBlock = CeilDiv(blockFormer, ubFormer);
    int64_t ubTailOfFormerBlock = blockFormer - (ubLoopOfFormerBlock - 1) * ubFormer;

    int64_t blockTail = dim0 - (blockNum - 1) * blockFormer;
    int64_t ubLoopOfTailBlock = CeilDiv(blockTail, ubFormer);
    int64_t ubTailOfTailBlock = blockTail - (ubLoopOfTailBlock - 1) * ubFormer;

    tilingData.ubLoopOfFormerBlock = ubLoopOfFormerBlock;
    tilingData.ubTailOfFormerBlock = ubTailOfFormerBlock;
    tilingData.ubLoopOfTailBlock = ubLoopOfTailBlock;
    tilingData.ubTailOfTailBlock = ubTailOfTailBlock;

    context->SetBlockDim(static_cast<uint32_t>(blockNum));
    size_t* wsSizes = context->GetWorkspaceSizes(1);
    if (wsSizes != nullptr) {
        wsSizes[0] = sizeof(ApplyPowerSignTilingData);
    }

    uint32_t dTypeX = static_cast<uint32_t>(dataType);
    ASCENDC_TPL_SEL_PARAM(context, dTypeX, 0);

    auto rawTiling = context->GetRawTilingData();
    OP_CHECK_NULL_WITH_CONTEXT(context, rawTiling);
    memcpy_s(rawTiling->GetData(), rawTiling->GetCapacity(),
             reinterpret_cast<void*>(&tilingData), sizeof(tilingData));
    rawTiling->SetDataSize(sizeof(tilingData));

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForApplyPowerSign([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(ApplyPowerSignD)
    .Tiling(ApplyPowerSignTilingFunc)
    .TilingParse<ApplyPowerSignCompileInfo>(TilingParseForApplyPowerSign);

} // namespace optiling
