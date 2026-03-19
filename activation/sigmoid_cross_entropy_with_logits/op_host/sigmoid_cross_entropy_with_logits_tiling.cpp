/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "log/log.h"
#include "util/math_util.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "../op_kernel/sigmoid_cross_entropy_with_logits_tiling_data.h"
#include "../op_kernel/sigmoid_cross_entropy_with_logits_tiling_key.h"

namespace optiling {

using namespace Ops::NN::OpTiling;

constexpr uint32_t BLOCK_SIZE = 32; // 内存对齐单位（字节）
constexpr uint32_t BUFFER_NUM = 2;  // 双缓冲
constexpr uint32_t WS_SYS_SIZE = 512U;

struct SigmoidCrossEntropyWithLogitsCompileInfo {};

// 辅助函数：获取平台信息
static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    
    coreNum = ascendcPlatform.GetCoreNumAiv();
    if (coreNum <= 0) {
        OP_LOGE(context->GetNodeName(), "coreNum is 0 or negative");
        return ge::GRAPH_FAILED;
    }
    
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    if (ubSize == 0) {
        OP_LOGE(context->GetNodeName(), "ubSize is 0");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

// 辅助函数：计算单核内部的 Tile 详情
static void ComputeCoreDetail(uint64_t coreBlockNum, uint32_t tileBlockNum, uint32_t inputBytes, 
                             uint32_t tileDataNum, uint32_t& finalTileNum, uint32_t& tailDataNum)
{
    if (tileBlockNum == 0 || inputBytes == 0) {
        return;
    }
    
    uint32_t coreTileNum = static_cast<uint32_t>(coreBlockNum / tileBlockNum);
    finalTileNum = ((coreBlockNum % tileBlockNum) == 0) ? coreTileNum : (coreTileNum + 1);
    
    uint32_t coreDataNum = static_cast<uint32_t>(coreBlockNum * BLOCK_SIZE / inputBytes);
    int64_t tailDataNum_i = static_cast<int64_t>(coreDataNum) - 
                            static_cast<int64_t>(tileDataNum) * static_cast<int64_t>(coreTileNum);
    tailDataNum = (tailDataNum_i <= 0) ? tileDataNum : static_cast<uint32_t>(tailDataNum_i);
}

// 辅助函数：执行核心 Tiling 逻辑计算
static void DoTilingCompute(SigmoidCrossEntropyWithLogitsTilingData* tiling, uint64_t totalElements, 
                            uint64_t ubSize, int64_t coreNum, uint32_t inputBytes)
{
    // 1. 计算 UB 可容纳的 block 数
    if (inputBytes == 0) {
        return;
    }
    
    uint32_t ubDataNumber = 8U; 
    uint64_t tmp = (ubSize / BLOCK_SIZE / BUFFER_NUM);
    uint32_t tileBlockNum = (tmp > ubDataNumber) ? static_cast<uint32_t>(tmp / ubDataNumber) : 1U;

    // 2. 计算每个 tile 的元素数
    uint32_t tileDataNum = (tileBlockNum * BLOCK_SIZE) / inputBytes;
    tileDataNum = (tileDataNum == 0) ? 1U : tileDataNum;

    // 3. 计算 Block 分配
    uint64_t inputLengthBytes = totalElements * inputBytes;
    uint64_t blocksTotal = (inputLengthBytes + BLOCK_SIZE - 1ULL) / BLOCK_SIZE;
    uint64_t coreNum64 = std::min(static_cast<uint64_t>(coreNum), blocksTotal);
    coreNum64 = (coreNum64 == 0) ? 1ULL : coreNum64;

    uint64_t everyCoreInputBlockNum = blocksTotal / coreNum64;
    uint32_t tailBlockNum = static_cast<uint32_t>(blocksTotal % coreNum64);

    // 4. 小核计算 (Small Core)
    uint32_t finalSmallTileNum = 0, smallTailDataNum = 0;
    ComputeCoreDetail(everyCoreInputBlockNum, tileBlockNum, inputBytes, tileDataNum, finalSmallTileNum, smallTailDataNum);

    // 5. 大核计算 (Big Core)
    uint32_t finalBigTileNum = 0, bigTailDataNum = 0;
    ComputeCoreDetail(everyCoreInputBlockNum + 1ULL, tileBlockNum, inputBytes, tileDataNum, finalBigTileNum, bigTailDataNum);

    // 6. 填充结果
    tiling->smallCoreDataNum = static_cast<int64_t>(everyCoreInputBlockNum * BLOCK_SIZE / inputBytes);
    tiling->bigCoreDataNum = static_cast<int64_t>((everyCoreInputBlockNum + 1ULL) * BLOCK_SIZE / inputBytes);
    tiling->tileDataNum = static_cast<int64_t>(tileDataNum);
    tiling->smallTailDataNum = static_cast<int64_t>(smallTailDataNum);
    tiling->bigTailDataNum = static_cast<int64_t>(bigTailDataNum);
    tiling->finalSmallTileNum = static_cast<int64_t>(finalSmallTileNum);
    tiling->finalBigTileNum = static_cast<int64_t>(finalBigTileNum);
    tiling->tailBlockNum = static_cast<int64_t>(tailBlockNum);
}

// 主 Tiling 函数
static ge::graphStatus SigmoidCrossEntropyWithLogitsTilingFunc(gert::TilingContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin SigmoidCrossEntropyWithLogitsTilingFunc");

    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    if (GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS) return ge::GRAPH_FAILED;

    // 获取输入信息
    auto inputX = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputX);
    int64_t totalElements = inputX->GetStorageShape().GetShapeSize();

    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    ge::DataType dataType = inputDesc->GetDataType();

    // 处理空输入
    auto tiling = context->GetTilingData<SigmoidCrossEntropyWithLogitsTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    if (totalElements <= 0) {
        context->SetBlockDim(1);
        context->SetTilingKey(GET_TPL_TILING_KEY(SIGMOID_CE_MODE_FLOAT));
        return ge::GRAPH_SUCCESS;
    }

    // 设置 Workspace
    uint32_t sysWorkspaceSize = platform_ascendc::PlatformAscendC(context->GetPlatformInfo()).GetLibApiWorkSpaceSize();
    context->GetWorkspaceSizes(1)[0] = WS_SYS_SIZE + sysWorkspaceSize;

    // 获取类型长度并防止除零
    uint32_t typeLength = 0;
    ge::TypeUtils::GetDataTypeLength(dataType, typeLength);
    if (typeLength == 0) {
        OP_LOGE(context->GetNodeName(), "Invalid typeLength 0");
        return ge::GRAPH_FAILED;
    }

    // 执行计算
    DoTilingCompute(tiling, static_cast<uint64_t>(totalElements), ubSize, coreNum, typeLength);

    // 属性及调度设置
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    tiling->reduction = (attrs && attrs->GetInt(0)) ? *attrs->GetInt(0) : 0;

    context->SetBlockDim(static_cast<uint32_t>(std::min<int64_t>(coreNum, (totalElements * typeLength + BLOCK_SIZE - 1) / BLOCK_SIZE)));
    context->SetTilingKey((dataType == ge::DT_FLOAT16) ? GET_TPL_TILING_KEY(SIGMOID_CE_MODE_FLOAT16) : GET_TPL_TILING_KEY(SIGMOID_CE_MODE_FLOAT));

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForSigmoidCrossEntropyWithLogits([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(SigmoidCrossEntropyWithLogits)
    .Tiling(SigmoidCrossEntropyWithLogitsTilingFunc)
    .TilingParse<SigmoidCrossEntropyWithLogitsCompileInfo>(TilingParseForSigmoidCrossEntropyWithLogits);

} // namespace optiling