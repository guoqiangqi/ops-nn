/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2026 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Pei Haobo<@xiaopei-1>
 * - Su Tonghua <@sutonghua>
 *
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file squared_relu_tiling.cpp
 * \brief SquaredRelu算子的tiling(分块)策略实现
 *
 * 本文件提供tiling逻辑，将计算任务划分为较小的块在AI Core上并行执行。
 * 采用基于UB容量约束的二分搜索求解最优tile长度，并完成核间(small/big core)负载均衡。
 */

#include "log/log.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "../op_kernel/squared_relu_tiling_data.h"
#include "../op_kernel/squared_relu_tiling_key.h"

namespace optiling {

constexpr uint32_t BLOCK_SIZE = 32;
constexpr uint32_t BUFFER_NUM = 2;
constexpr uint32_t WS_SYS_SIZE = 0U;

// Kernel侧缓冲区布局:
//   TQue (VECIN/VECOUT, 双缓冲): xQueue, yQueue -> 2个queue * BUFFER_NUM
//   Compute 内原地 Relu 后 Mul 到输出队列，无额外中间 TBuf。
constexpr uint32_t NUM_QUEUES = 2;

static uint32_t CalcUbUsage(uint32_t tileLen, uint32_t typeBytes)
{
    uint32_t alignT = ((tileLen * typeBytes + BLOCK_SIZE - 1) / BLOCK_SIZE) * BLOCK_SIZE;
    return NUM_QUEUES * BUFFER_NUM * alignT;
}

static uint32_t FindOptimalTileLength(uint64_t ubSize, uint32_t typeBytes)
{
    constexpr uint32_t alignUnit = 32;

    uint32_t lo = alignUnit;
    uint32_t hi = ubSize / (NUM_QUEUES * BUFFER_NUM * typeBytes);
    hi = (hi / alignUnit) * alignUnit;
    if (hi < lo)
        hi = lo;

    uint32_t best = lo;
    while (lo <= hi) {
        uint32_t mid = ((lo + hi) / 2 / alignUnit) * alignUnit;
        if (mid < lo)
            mid = lo;

        if (CalcUbUsage(mid, typeBytes) <= ubSize) {
            best = mid;
            lo = mid + alignUnit;
        } else {
            if (mid <= lo)
                break;
            hi = mid - alignUnit;
        }
    }
    return best;
}

struct SquaredReluCompileInfo {};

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

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus SquaredReluTilingFunc(gert::TilingContext* context)
{
    // 1. 获取平台运行时信息
    uint64_t ubSize;
    int64_t coreNum;
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);

    // 2. 获取输入信息
    auto dt = context->GetInputDesc(0)->GetDataType();
    uint32_t inputNum = context->GetInputShape(0)->GetStorageShape().GetShapeSize();
    uint32_t typeLength = 0;
    ge::TypeUtils::GetDataTypeLength(dt, typeLength);

    // 3. 获取WorkspaceSize
    OP_CHECK_IF(GetWorkspaceSize(context) != ge::GRAPH_SUCCESS, OP_LOGE(context, "GetWorkspaceSize error"),
                return ge::GRAPH_FAILED);

    // 4. 求解最优tile长度
    uint32_t tileDataNum = FindOptimalTileLength(ubSize, typeLength);
    uint32_t tileBlockNum = (tileDataNum * typeLength) / BLOCK_SIZE;

    // 5. 核间负载均衡
    uint32_t inputLength = inputNum * typeLength;
    uint32_t inputLengthAlgin32 = (((inputLength + BLOCK_SIZE - 1) / BLOCK_SIZE) * BLOCK_SIZE);
    coreNum = (coreNum < inputLengthAlgin32 / BLOCK_SIZE) ? coreNum : inputLengthAlgin32 / BLOCK_SIZE;
    coreNum = (coreNum >= 1) ? coreNum : 1;

    {
        uint32_t minBlocksPerCore = tileBlockNum * 2;
        uint32_t maxEffectiveCores = (inputLengthAlgin32 / BLOCK_SIZE) / minBlocksPerCore;
        if (maxEffectiveCores < 1)
            maxEffectiveCores = 1;
        if (coreNum > maxEffectiveCores) {
            coreNum = maxEffectiveCores;
        }
    }

    uint32_t everyCoreInputBlockNum = inputLengthAlgin32 / BLOCK_SIZE / coreNum;
    uint32_t tailBlockNum = (inputLengthAlgin32 / BLOCK_SIZE) % coreNum;

    uint32_t smallCoreDataNum = everyCoreInputBlockNum * BLOCK_SIZE / typeLength;
    uint32_t smallTileNum = everyCoreInputBlockNum / tileBlockNum;
    uint32_t finalSmallTileNum = (everyCoreInputBlockNum % tileBlockNum) == 0 ? smallTileNum : smallTileNum + 1;
    uint32_t smallTailDataNum = smallCoreDataNum - (tileDataNum * smallTileNum);
    smallTailDataNum = smallTailDataNum == 0 ? tileDataNum : smallTailDataNum;

    everyCoreInputBlockNum += 1;
    uint32_t bigCoreDataNum = everyCoreInputBlockNum * BLOCK_SIZE / typeLength;
    uint32_t bigTileNum = everyCoreInputBlockNum / tileBlockNum;
    uint32_t finalBigTileNum = (everyCoreInputBlockNum % tileBlockNum) == 0 ? bigTileNum : bigTileNum + 1;
    uint32_t bigTailDataNum = bigCoreDataNum - tileDataNum * bigTileNum;
    bigTailDataNum = bigTailDataNum == 0 ? tileDataNum : bigTailDataNum;

    // 6. 设置tiling数据
    SquaredReluTilingData* tiling = context->GetTilingData<SquaredReluTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    OP_CHECK_IF(memset_s(tiling, sizeof(SquaredReluTilingData), 0, sizeof(SquaredReluTilingData)) != EOK,
                OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);

    tiling->smallCoreDataNum = smallCoreDataNum;
    tiling->bigCoreDataNum = bigCoreDataNum;
    tiling->tileDataNum = tileDataNum;
    tiling->smallTailDataNum = smallTailDataNum;
    tiling->bigTailDataNum = bigTailDataNum;
    tiling->finalSmallTileNum = finalSmallTileNum;
    tiling->finalBigTileNum = finalBigTileNum;
    tiling->tailBlockNum = tailBlockNum;
    tiling->inputNum = inputNum;
    tiling->dataTypeId = dt;

    context->SetBlockDim(coreNum);

    // 数据类型合法性校验，仅支持 FLOAT / FLOAT16，避免非法 dtype 触发后续除零等异常。
    if (dt != ge::DT_FLOAT && dt != ge::DT_FLOAT16) {
        OP_LOGE(context, "get dtype error");
        return ge::GRAPH_FAILED;
    }
    context->SetTilingKey(GET_TPL_TILING_KEY(SQUARED_RELU_TPL_SCH_MODE_0));

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForSquaredRelu([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(SquaredRelu)
    .Tiling(SquaredReluTilingFunc)
    .TilingParse<SquaredReluCompileInfo>(TilingParseForSquaredRelu);
} // namespace optiling
