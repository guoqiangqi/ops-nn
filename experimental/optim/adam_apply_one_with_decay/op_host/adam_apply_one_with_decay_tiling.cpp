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
 *   output2 = input3 - ((output1 / sqrt(output0) + add2_y) + input3 * mul4_x) * input4
 *
 * UB buffer layout:
 *   float (direct path):
 *     4 inputQueues(BUFFER_NUM) + 3 outputQueues(BUFFER_NUM) + 4 tmpBufs(1)
 *     double buffer: (4+3)*2 + 4 = 18 buffers * 4 bytes = 72 bytes/element
 *     single buffer: (4+3)*1 + 4 = 11 buffers * 4 bytes = 44 bytes/element
 *
 *   half/bf16 (cast path):
 *     4 inputQueues(BUFFER_NUM) + 3 outputQueues(BUFFER_NUM) [2-byte TIn]
 *     + 4 castInBufs(1) + 4 tmpBufs(1) + 3 calcOutBufs(1) [4-byte float]
 *     double buffer: 7*2*2 + 11*4 = 28 + 44 = 72 bytes/element
 *     single buffer: 7*1*2 + 11*4 = 14 + 44 = 58 bytes/element
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "op_common/op_host/util/fp16.h"
#include "../op_kernel/adam_apply_one_with_decay_tiling_data.h"
#include "../op_kernel/adam_apply_one_with_decay_tiling_key.h"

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
    uint64_t useDoubleBuffer = 0;
    ASCENDC_TPL_SEL_PARAM(context, useDoubleBuffer);
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}

static int64_t CalcBytesPerElement(ge::DataType dataType, uint64_t useDoubleBuffer)
{
    int64_t bufferNum = useDoubleBuffer ? 2 : 1;
    if (dataType == ge::DT_FLOAT) {
        // Direct float path: 4 input + 3 output queues + 4 tmp bufs
        int64_t queueBufs = (BROADCAST_INPUT_NUM + OUTPUT_NUM) * bufferNum;
        int64_t tmpBufs = 4; // tmpBuf0-3
        return static_cast<int64_t>(sizeof(float)) * (queueBufs + tmpBufs);
    }
    // Cast path (fp16/bf16): 4 input + 3 output queues (2-byte) + 4 castIn + 4 tmp + 3 calcOut (4-byte float)
    int64_t tinBufs = (BROADCAST_INPUT_NUM + OUTPUT_NUM) * bufferNum * static_cast<int64_t>(sizeof(uint16_t));
    int64_t floatBufs = (4 + 4 + 3) * static_cast<int64_t>(sizeof(float)); // castIn0-3 + tmp0-3 + calcOut0-2
    return tinBufs + floatBufs;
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

    std::cout << "11111111111111111111111111111111111" << std::endl;

    // Read scalar inputs and store as float32 in tiling data
    // input4(idx=4), mul0_x(idx=5), mul1_x(idx=6), mul2_x(idx=7), mul3_x(idx=8), mul4_x(idx=9), add2_y(idx=10)
    auto ReadScalarAsFloat = [&](int32_t idx) -> float {
        const gert::Tensor* tensor = context->GetInputTensor(idx);
        OP_CHECK_NULL_WITH_CONTEXT(context, tensor);
        if (dataType == ge::DT_FLOAT) {
            const float* data = tensor->GetData<float>();
            OP_CHECK_NULL_WITH_CONTEXT(context, data);
            return data[0];
        } else if (dataType == ge::DT_FLOAT16) {
            const Ops::Base::fp16_t* data = tensor->GetData<Ops::Base::fp16_t>();
            OP_CHECK_NULL_WITH_CONTEXT(context, data);
            return static_cast<float>(data[0]);
        } else { // DT_BF16
            const int16_t* data = tensor->GetData<int16_t>();
            OP_CHECK_NULL_WITH_CONTEXT(context, data);
            int32_t f32hex = static_cast<int32_t>(*data) << 16;
            return reinterpret_cast<float&>(f32hex);
        }
    };
    tiling->scalar_input4 = ReadScalarAsFloat(4);
    std::cout << "222222222222222222222222222222222222222" << std::endl;
    tiling->scalar_mul0_x = ReadScalarAsFloat(5);
    std::cout << "3333333333333333333333333333333333333333333" << std::endl;
    tiling->scalar_mul1_x = ReadScalarAsFloat(6);
    std::cout << "444444444444444444444444444444444444444444" << std::endl;
    tiling->scalar_mul2_x = ReadScalarAsFloat(7);
    std::cout << "555555555555555555555555555555555555555555555" << std::endl;
    tiling->scalar_mul3_x = ReadScalarAsFloat(8);
    std::cout << "6666666666666666666666666666666666666666666" << std::endl;
    tiling->scalar_mul4_x = ReadScalarAsFloat(9);
    std::cout << "77777777777777777777777777777777777777777777" << std::endl;
    tiling->scalar_add2_y = ReadScalarAsFloat(10);
    std::cout << "88888888888888888888888888888888888888888888" << std::endl;

    uint64_t useDoubleBuffer = (totalNum > MIN_SPLIT_THRESHOLD) ? 1 : 0;
    int64_t ubBlockSize = GetUbBlockSize(context);
    int64_t bytesPerElement = CalcBytesPerElement(dataType, useDoubleBuffer);
    tiling->ubFactor = FloorAlign(FloorDiv(static_cast<int64_t>(ubSize), bytesPerElement), ubBlockSize);
    context->SetBlockDim(usedCoreNum);

    ASCENDC_TPL_SEL_PARAM(context, useDoubleBuffer);

    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = 0;

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForAdamApplyOneWithDecay([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct AdamApplyOneWithDecayCompileInfo {};

IMPL_OP_OPTILING(AdamApplyOneWithDecay)
    .Tiling(AdamApplyOneWithDecayTilingFunc)
    .TilingInputsDataDependency({4, 5, 6, 7, 8, 9, 10})
    .TilingParse<AdamApplyOneWithDecayCompileInfo>(TilingParseForAdamApplyOneWithDecay);

} // namespace optiling
