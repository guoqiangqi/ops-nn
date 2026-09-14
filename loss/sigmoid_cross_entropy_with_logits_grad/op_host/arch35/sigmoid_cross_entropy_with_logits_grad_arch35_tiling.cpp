/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software: you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file sigmoid_cross_entropy_with_logits_grad_arch35_tiling.cpp
 * \brief
 */

#include "sigmoid_cross_entropy_with_logits_grad_arch35_tiling.h"
#include "register/op_def_registry.h"
#include "log/log.h"
#include "platform/platform_ascendc.h"
#include "op_common/op_host/util/math_util.h"
#include "../../op_kernel/arch35/sigmoid_cross_entropy_with_logits_grad_tiling_data.h"
#include <algorithm>
#include <cstdint>
#include <set>

using namespace ge;

namespace optiling {

static constexpr size_t IDX_PREDICT = 0;
static constexpr size_t IDX_TARGET = 1;
static constexpr size_t IDX_DOUT = 2;
static constexpr size_t WORKSPACE_NUM = 1;
static constexpr size_t MAX_DIM_NUM = 8;

// Tiling 常量（均具名，禁止裸用字面量）
static constexpr int64_t TILE_ALIGN = 32;         // tile/block 元素对齐粒度（与 kernel 侧 TILE_ALIGN 一致）
static constexpr int64_t UB_BYTES_PER_ELEM = 36;  // UB 预算上界：4 队列×2 缓冲×sizeof(T) + 5×fp32 tmp = 36 B/elem
static constexpr int64_t MIN_TILING_BITS = 32768; // 每核至少 4KB 数据量（单位 bits），避免小张量过度切核
static constexpr int64_t FP32_DTYPE_BITS = 32;    // fp32 位宽
static constexpr int64_t FP16_DTYPE_BITS = 16;    // fp16/bf16 位宽

static ge::graphStatus TilingForSigmoidCrossEntropyWithLogitsGrad(gert::TilingContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin the tiling process for Arch35 architecture");
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto nodeName = context->GetNodeName();
    if (nodeName != nullptr) {
        OP_LOGI(nodeName, "Enter SigmoidCrossEntropyWithLogitsGradTilingFunc");
    }
    auto predictShapePtr = context->GetInputShape(IDX_PREDICT);
    if (predictShapePtr == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto predictShape = predictShapePtr->GetStorageShape();

    OP_CHECK_IF(predictShape.GetDimNum() > MAX_DIM_NUM,
                OP_LOGE(nodeName, "predict dim num must be <= 8, got %zu", predictShape.GetDimNum()),
                return ge::GRAPH_FAILED);

    // 逐维校验维值非负并防 int64 连乘溢出（shape 为外部输入，-1/负值/溢出均拒绝）
    int64_t totalElements = 1;
    for (size_t i = 0; i < predictShape.GetDimNum(); ++i) {
        int64_t dim = predictShape.GetDim(i);
        OP_CHECK_IF(dim < 0,
                    OP_LOGE(nodeName, "predict dim[%zu] must be non-negative, got %ld", i, dim),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(dim != 0 && totalElements > INT64_MAX / dim,
                    OP_LOGE(nodeName, "predict shape size overflow at dim[%zu]", i),
                    return ge::GRAPH_FAILED);
        totalElements *= dim;
    }

    auto predictDesc = context->GetInputDesc(IDX_PREDICT);
    if (predictDesc == nullptr) {
        return ge::GRAPH_FAILED;
    }
    ge::DataType inputDtype = predictDesc->GetDataType();

    const std::set<ge::DataType> supportedDtypes = {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16};
    OP_CHECK_IF(supportedDtypes.count(inputDtype) == 0,
                OP_LOGE(nodeName, "predict only supports FP16/FP32/BF16, got %d", static_cast<int32_t>(inputDtype)),
                return ge::GRAPH_FAILED);

    auto targetDesc = context->GetInputDesc(IDX_TARGET);
    if (targetDesc == nullptr) {
        return ge::GRAPH_FAILED;
    }
    ge::DataType targetDtype = targetDesc->GetDataType();
    OP_CHECK_IF(supportedDtypes.count(targetDtype) == 0,
                OP_LOGE(nodeName, "target only supports FP16/FP32/BF16, got %d", static_cast<int32_t>(targetDtype)),
                return ge::GRAPH_FAILED);

    auto doutDesc = context->GetInputDesc(IDX_DOUT);
    if (doutDesc == nullptr) {
        return ge::GRAPH_FAILED;
    }
    ge::DataType doutDtype = doutDesc->GetDataType();
    OP_CHECK_IF(supportedDtypes.count(doutDtype) == 0,
                OP_LOGE(nodeName, "dout only supports FP16/FP32/BF16, got %d", static_cast<int32_t>(doutDtype)),
                return ge::GRAPH_FAILED);

    OP_CHECK_IF(inputDtype != targetDtype,
                OP_LOGE(nodeName, "predict and target dtype must be the same, predict=%d, target=%d",
                        static_cast<int32_t>(inputDtype), static_cast<int32_t>(targetDtype)),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(inputDtype != doutDtype,
                OP_LOGE(nodeName, "predict and dout dtype must be the same, predict=%d, dout=%d",
                        static_cast<int32_t>(inputDtype), static_cast<int32_t>(doutDtype)),
                return ge::GRAPH_FAILED);

    auto targetShapePtr = context->GetInputShape(IDX_TARGET);
    OP_CHECK_NULL_WITH_CONTEXT(context, targetShapePtr);
    auto targetShape = targetShapePtr->GetStorageShape();
    OP_CHECK_IF(targetShape.GetDimNum() > MAX_DIM_NUM,
                OP_LOGE(nodeName, "target dim num must be <= 8, got %zu", targetShape.GetDimNum()),
                return ge::GRAPH_FAILED);

    auto doutShapePtr = context->GetInputShape(IDX_DOUT);
    OP_CHECK_NULL_WITH_CONTEXT(context, doutShapePtr);
    auto doutShape = doutShapePtr->GetStorageShape();
    OP_CHECK_IF(doutShape.GetDimNum() > MAX_DIM_NUM,
                OP_LOGE(nodeName, "dout dim num must be <= 8, got %zu", doutShape.GetDimNum()),
                return ge::GRAPH_FAILED);

    bool targetShapeEqual = (predictShape.GetDimNum() == targetShape.GetDimNum());
    for (size_t i = 0; i < predictShape.GetDimNum() && targetShapeEqual; ++i) {
        if (predictShape.GetDim(i) != targetShape.GetDim(i)) {
            targetShapeEqual = false;
        }
    }
    OP_CHECK_IF(!targetShapeEqual, OP_LOGE(nodeName, "target shape must be equal to predict shape"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(predictShape.GetShapeSize() != doutShape.GetShapeSize(),
                OP_LOGE(nodeName, "predict and dout shape size must be equal"), return ge::GRAPH_FAILED);

    // 平台信息（核数/UB 动态获取，禁止硬编码硬件参数）
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    int64_t coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum <= 0, OP_LOGE(nodeName, "coreNum must be positive, got %ld", coreNum),
                return ge::GRAPH_FAILED);
    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(nodeName, "ubSize must be positive"), return ge::GRAPH_FAILED);

    SigmoidCrossEntropyWithLogitsGradTilingData*
        tilingData = context->GetTilingData<SigmoidCrossEntropyWithLogitsGradTilingData>();
    if (tilingData == nullptr) {
        return ge::GRAPH_FAILED;
    }
    tilingData->totalLength = static_cast<uint64_t>(totalElements);

    size_t* ws = context->GetWorkspaceSizes(WORKSPACE_NUM);
    OP_CHECK_NULL_WITH_CONTEXT(context, ws);
    ws[0] = 0;

    // 空 tensor：零元素直接成功，不下发实际计算
    if (totalElements == 0) {
        tilingData->blockFactor = 0;
        tilingData->tileNum = 1;
        context->SetBlockDim(1);
        return ge::GRAPH_SUCCESS;
    }

    // UB 预算切分 tileNum：单次搬运量与 UB 容量联动（fp16/bf16 ≈ 14KB、fp32 ≈ 20KB @ 256KB UB）
    int64_t tileNum = Ops::Base::FloorAlign(static_cast<int64_t>(ubSize) / UB_BYTES_PER_ELEM, TILE_ALIGN);
    OP_CHECK_IF(tileNum < TILE_ALIGN,
                OP_LOGE(nodeName, "ubSize is too small for tiling, ubSize=%lu", ubSize),
                return ge::GRAPH_FAILED);

    // 多核切分：每核至少 4KB 数据量（防过度切核），需求核数与可用核数取小后均衡切分
    int64_t dtypeBits = (inputDtype == ge::DT_FLOAT) ? FP32_DTYPE_BITS : FP16_DTYPE_BITS;
    int64_t minElemsPerCore = MIN_TILING_BITS / dtypeBits;
    int64_t coreNumWanted = (totalElements + minElemsPerCore - 1) / minElemsPerCore;
    int64_t usedCoreNum = std::min(coreNumWanted, coreNum);
    int64_t blockFactor = Ops::Base::CeilAlign(Ops::Base::CeilDiv(totalElements, usedCoreNum), TILE_ALIGN);
    int64_t blockNum = Ops::Base::CeilDiv(totalElements, blockFactor);

    tilingData->blockFactor = static_cast<uint64_t>(blockFactor);
    tilingData->tileNum = static_cast<uint32_t>(std::min(tileNum, blockFactor));
    context->SetBlockDim(static_cast<uint32_t>(blockNum));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ParseForSigmoidCrossEntropyWithLogitsGrad([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(SigmoidCrossEntropyWithLogitsGrad)
    .Tiling(TilingForSigmoidCrossEntropyWithLogitsGrad)
    .TilingParse<SigmoidCrossEntropyWithLogitsGradCompileInfo>(ParseForSigmoidCrossEntropyWithLogitsGrad);

} // namespace optiling
