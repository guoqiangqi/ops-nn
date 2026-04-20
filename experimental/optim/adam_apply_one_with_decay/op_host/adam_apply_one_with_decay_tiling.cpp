/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file adam_apply_one_with_decay_tiling.cpp
 * \brief AdamApplyOneWithDecay tiling implementation
 *
 * Formula:
 *   output0 = input0^2 * mul3_x + input1 * mul2_x
 *   output1 = input2 * mul0_x + input0 * mul1_x
 *   output2 = input3 - (output1 / (sqrt(output0) + add2_y) + input3 * mul4_x) * input4
 *
 * UB buffer layout:
 *   float (direct path):
 *     4 inputQueues(BUFFER_NUM) + 3 outputQueues(BUFFER_NUM) + 4 tmpBufs(1)
 *     double buffer: (4+3)*2 + 4 = 18 buffers * 4 bytes = 72 bytes/element
 *     single buffer: (4+3)*1 + 4 = 11 buffers * 4 bytes = 44 bytes/element
 *
 *   fp16 (TBE-style - only cast for sqrt):
 *     4 inputQueues(BUFFER_NUM) + 3 outputQueues(BUFFER_NUM) [2-byte half]
 *     + 4 tmpBufs(1) [2-byte half]
 *     + 1 sqrtBuf(1) [4-byte float]
 *     double buffer: 7*2*2 + 4*2 + 1*4 = 28 + 8 + 4 = 40 bytes/element
 *     single buffer: 7*1*2 + 4*2 + 1*4 = 14 + 8 + 4 = 26 bytes/element
 *
 *   bf16 (float computation - API limitation):
 *     4 inputQueues(BUFFER_NUM) + 3 outputQueues(BUFFER_NUM) [2-byte bf16]
 *     + 4 tmpBufs(1) [4-byte float - API doesn't support bf16 for Muls/Adds]
 *     double buffer: 7*2*2 + 4*4 = 28 + 16 = 44 bytes/element
 *     single buffer: 7*1*2 + 4*4 = 14 + 16 = 30 bytes/element
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "op_common/op_host/util/fp16.h"
#include "../op_kernel/adam_apply_one_with_decay_tiling_data.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;
using Ops::Base::GetUbBlockSize;

constexpr int64_t MIN_SPLIT_THRESHOLD = 1024;
constexpr int32_t BROADCAST_INPUT_NUM = 4;  // input0-input3: broadcast tensors
constexpr int32_t OUTPUT_NUM = 3;           // output0-output2

static const gert::Shape g_vec_1_shape = {1};

static inline const gert::Shape EnsureNotScalar(const gert::Shape& in_shape) {
    if (in_shape.GetDimNum() == 0) {
        return g_vec_1_shape;
    }
    return in_shape;
}

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus HandleEmptyTensor(gert::TilingContext* context, ge::DataType dataType)
{
    auto* tiling = context->GetTilingData<AdamApplyOneWithDecayTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(
        memset_s(tiling, sizeof(AdamApplyOneWithDecayTilingData), 0, sizeof(AdamApplyOneWithDecayTilingData)) != EOK,
        OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);
    context->SetBlockDim(1);
    tiling->useDoubleBuffer = 0;
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}

static int64_t CalcBytesPerElement(ge::DataType dataType, int64_t useDoubleBuffer)
{
    int64_t bufferNum = useDoubleBuffer ? 2 : 1;
    if (dataType == ge::DT_FLOAT) {
        // Direct float path: 4 input + 3 output queues + 4 tmp bufs
        int64_t queueBufs = (BROADCAST_INPUT_NUM + OUTPUT_NUM) * bufferNum;
        int64_t tmpBufs = 4; // tmpBuf0-3
        return static_cast<int64_t>(sizeof(float)) * (queueBufs + tmpBufs);
    } else if (dataType == ge::DT_FLOAT16) {
        // fp16 TBE-style: 4 input + 3 output queues (2-byte half) + 4 tmp bufs (2-byte half) + 1 sqrt buf (4-byte float)
        int64_t queueBufs = (BROADCAST_INPUT_NUM + OUTPUT_NUM) * bufferNum * static_cast<int64_t>(sizeof(uint16_t));  // 7*bufferNum*2B
        int64_t tmpBufs = 4 * static_cast<int64_t>(sizeof(uint16_t));  // 4*1*2B
        int64_t floatBufs = 1 * static_cast<int64_t>(sizeof(float));  // 1*4B (sqrt buf)
        return queueBufs + tmpBufs + floatBufs;
    } else {
        // bf16: 4 input + 3 output queues (2-byte bf16) + 4 tmp bufs (4-byte float, API limitation)
        int64_t queueBufs = (BROADCAST_INPUT_NUM + OUTPUT_NUM) * bufferNum * static_cast<int64_t>(sizeof(uint16_t));  // 7*bufferNum*2B
        int64_t tmpBufs = 4 * static_cast<int64_t>(sizeof(float));  // 4*1*4B (float sized for bf16)
        return queueBufs + tmpBufs;
    }
}

static ge::graphStatus AdamApplyOneWithDecayTilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize;
    int64_t coreNum;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);
    auto input0Desc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, input0Desc);
    ge::DataType dataType = input0Desc->GetDataType();
    auto input0Shape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, input0Shape);
    auto storageShape = EnsureNotScalar(input0Shape->GetStorageShape());
    int64_t totalNum = storageShape.GetShapeSize();
    if (totalNum == 0) {
        return HandleEmptyTensor(context, dataType);
    }
    auto* tiling = context->GetTilingData<AdamApplyOneWithDecayTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(
        memset_s(tiling, sizeof(AdamApplyOneWithDecayTilingData), 0, sizeof(AdamApplyOneWithDecayTilingData)) != EOK,
        OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);
    tiling->totalNum = totalNum;
    tiling->blockFactor = CeilDiv(totalNum, coreNum);
    int64_t usedCoreNum = CeilDiv(totalNum, tiling->blockFactor);
    tiling->useDoubleBuffer = (totalNum > MIN_SPLIT_THRESHOLD) ? 1 : 0;
    int64_t ubBlockSize = GetUbBlockSize(context);
    int64_t bytesPerElement = CalcBytesPerElement(dataType, tiling->useDoubleBuffer);
    tiling->ubFactor = FloorAlign(FloorDiv(static_cast<int64_t>(ubSize), bytesPerElement), ubBlockSize);
    context->SetBlockDim(usedCoreNum);
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = 0;

    // Set tilingKey based on input data type
    // FLOAT32_MODE = 0, FLOAT16_MODE = 1, BF16_MODE = 2
    if (dataType == ge::DT_FLOAT) {
        std::cout << "[ADAM_TILING] DT_FLOAT detected, setting tilingKey=0 (FLOAT32_MODE)" << std::endl;
        context->SetTilingKey(0);  // FLOAT32_MODE
    } else if (dataType == ge::DT_FLOAT16) {
        std::cout << "[ADAM_TILING] DT_FLOAT16 detected, setting tilingKey=1 (FLOAT16_MODE)" << std::endl;
        context->SetTilingKey(1);  // FLOAT16_MODE
    } else {  // ge::DT_BF16
        std::cout << "[ADAM_TILING] DT_BF16 detected, setting tilingKey=2 (BF16_MODE)" << std::endl;
        context->SetTilingKey(2);  // BF16_MODE
    }

    std::cout << "[ADAM_TILING] totalNum=" << totalNum << ", blockFactor=" << tiling->blockFactor
              << ", ubFactor=" << tiling->ubFactor << ", useDoubleBuffer=" << tiling->useDoubleBuffer << std::endl;

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForAdamApplyOneWithDecay([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct AdamApplyOneWithDecayCompileInfo {};

IMPL_OP_OPTILING(AdamApplyOneWithDecay)
    .Tiling(AdamApplyOneWithDecayTilingFunc)
    .TilingParse<AdamApplyOneWithDecayCompileInfo>(TilingParseForAdamApplyOneWithDecay);

} // namespace optiling
