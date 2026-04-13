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
 * \file fast_gelu_v2_tiling.cpp
 * \brief FastGeluV2 Tiling 实现（arch35 架构）
 *
 * 迭代三：支持 float16 + float32 + bfloat16
 * Buffer 策略：
 *   float32 路径（直接计算）：1 输入(f32) + 1 输出(f32) + 3 临时(f32) = 5 (单缓冲) / 7 (双缓冲)
 *   float16 路径（Cast 路径）：1 输入(f16) + 1 输出(f16) + 3 临时(f32)
 *     单缓冲：2+2+12 = 16 B/elem，双缓冲：4+4+12 = 20 B/elem
 *   bfloat16 路径（Cast 路径）：与 float16 路径相同（bf16 也是 2 字节）
 *     单缓冲：2+2+12 = 16 B/elem，双缓冲：4+4+12 = 20 B/elem
 * 双缓冲阈值：totalNum > 1024
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../../op_kernel/arch35/fast_gelu_v2_tiling_data.h"
#include "../../op_kernel/arch35/fast_gelu_v2_tiling_key.h"

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;
using Ops::Base::GetUbBlockSize;

constexpr uint32_t WS_SYS_SIZE = 0U;
// 双缓冲阈值：数据量大于此值时启用双缓冲
constexpr int64_t MIN_SPLIT_THRESHOLD = 1024;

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

static ge::graphStatus GetShapeAttrsInfo(gert::TilingContext* context, int64_t& totalIdx,
    ge::DataType& dataType, float& paramA, float& paramB)
{
    // 获取输入 shape
    auto inputX = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputX);
    auto inputShapeX = EnsureNotScalar(inputX->GetStorageShape());

    totalIdx = inputShapeX.GetShapeSize();

    // 获取 dtype
    const std::set<ge::DataType> supportedDtype = {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16};
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    dataType = inputDesc->GetDataType();
    if (supportedDtype.count(dataType) == 0) {
        OP_LOGE(context, "FastGeluV2: unsupported dtype: %d", static_cast<int>(dataType));
        return ge::GRAPH_FAILED;
    }

    // 获取标量属性 a, b
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    auto pA = attrs->GetFloat(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, pA);
    paramA = *pA;
    auto pB = attrs->GetFloat(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, pB);
    paramB = *pB;

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus FastGeluV2TilingFunc(gert::TilingContext* context)
{
    // 1. 获取平台信息
    uint64_t ubSize;
    int64_t coreNum;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);

    // 2. 获取 shape、属性信息
    int64_t totalIdx;
    ge::DataType dataType;
    float paramA, paramB;
    OP_CHECK_IF(
        GetShapeAttrsInfo(context, totalIdx, dataType, paramA, paramB) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetShapeAttrsInfo error"),
        return ge::GRAPH_FAILED);

    // 3. 获取 WorkspaceSize
    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    // 4. 计算 Tiling 参数
    FastGeluV2TilingData* tiling = context->GetTilingData<FastGeluV2TilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(
        memset_s(tiling, sizeof(FastGeluV2TilingData), 0, sizeof(FastGeluV2TilingData)) != EOK,
        OP_LOGE(context, "set tiling data error"),
        return ge::GRAPH_FAILED);

    // 多核切分
    tiling->totalNum = totalIdx;
    tiling->blockFactor = CeilDiv(totalIdx, coreNum);
    int64_t usedCoreNum = CeilDiv(totalIdx, tiling->blockFactor);

    // UB 切分（按字节计算）
    // float32 路径（直接计算，无 Cast）：
    //   - 输入 queue: float (4B) × BUFFER_NUM
    //   - 输出 queue: float (4B) × BUFFER_NUM
    //   - 3 个 tmp buffer (float): 4B × 3 = 12B
    //   单缓冲: 4 + 4 + 12 = 20 B/elem
    //   双缓冲: 8 + 8 + 12 = 28 B/elem
    //
    // float16/bfloat16 路径（Cast 路径，中间计算在 fp32）：
    //   - 输入 queue: half/bfloat16 (2B) × BUFFER_NUM
    //   - 输出 queue: half/bfloat16 (2B) × BUFFER_NUM
    //   - 3 个 tmp buffer (fp32 中间计算): float (4B) × 3 = 12B
    //   单缓冲: 2 + 2 + 12 = 16 B/elem
    //   双缓冲: 4 + 4 + 12 = 20 B/elem
    int64_t ubBlockSize = GetUbBlockSize(context);
    uint64_t useDoubleBuffer = (totalIdx > MIN_SPLIT_THRESHOLD) ? 1 : 0;
    int64_t ioTypeSize = (dataType == ge::DT_FLOAT) ? 4 : 2;
    int64_t tmpTypeSize = 4; // fp32 中间 buffer (所有路径统一使用 fp32 中间计算)
    int64_t bufferNumIO = useDoubleBuffer ? 2 : 1;
    int64_t bytesPerElem = ioTypeSize * bufferNumIO * 2 /*input+output*/ + tmpTypeSize * 3;
    tiling->ubFactor = FloorAlign(
        FloorDiv(static_cast<int64_t>(ubSize), bytesPerElem),
        ubBlockSize);

    // 标量参数
    tiling->paramA = paramA;
    tiling->paramB = paramB;

    context->SetBlockDim(usedCoreNum);

    // 5. 设置 TilingKey
    uint32_t dTypeX = static_cast<uint32_t>(dataType);
    ASCENDC_TPL_SEL_PARAM(context, dTypeX, useDoubleBuffer);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForFastGeluV2([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct FastGeluV2CompileInfo {};

IMPL_OP_OPTILING(FastGeluV2).Tiling(FastGeluV2TilingFunc).TilingParse<FastGeluV2CompileInfo>(TilingParseForFastGeluV2);

} // namespace optiling
