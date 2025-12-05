/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file softplus_backward_tiling.cpp
 * \brief
 */
#include "../op_kernel/softplus_v2_grad_tiling_data.h"
#include "tiling_base/tiling_util.h"
#include "tiling/platform/platform_ascendc.h"
#include "register/op_impl_registry.h"
#include "tiling_base/tiling_templates_registry.h"
#include "log/log.h"

namespace optiling {
    static const uint32_t BLOCK_SIZE = 32;
    static const uint32_t BUFFER_NUM = 2;
    static const uint32_t DATA_COPY_ALIGNMENT = 32;
    static const uint32_t COMPUTE_ALIGNMENT = 256;

static uint32_t AlignSize(uint32_t size, uint32_t alignment) {
    return (size + alignment - 1) / alignment * alignment;
}

struct SoftplusV2GradCompileInfo {};

static ge::graphStatus TilingParseForSoftplusV2Grad([[maybe_unused]] gert::TilingParseContext* context) {
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum) {
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    return ge::GRAPH_SUCCESS;
}

// 精确计算Kernel侧内存需求
static uint32_t CalculateKernelMemoryRequirement(uint32_t dataType, uint32_t tileDataNum, uint32_t typeLength) {
    // 基于softplus_v2_grad.cpp的缓冲区使用分析
    const uint32_t FLOAT_SIZE = sizeof(float);
    
    // 1. 数据搬运缓冲区（3个队列 × 双缓冲 × tileDataNum × 数据类型大小）
    uint32_t dataTransferMem = 3 * BUFFER_NUM * tileDataNum * typeLength;
    
    // 2. 计算缓冲区（参考kernel实现中的5个主要缓冲区）
    uint32_t computeMem = 0;
    
    // mainComputeBuf: 3个float缓冲区（gradOutputFloat, selfFloat, gradInputFloat）
    computeMem += 3 * tileDataNum * FLOAT_SIZE;
    
    // intermediateBuf + tempBuf1 + tempBuf2: 3个float缓冲区
    computeMem += 3 * tileDataNum * FLOAT_SIZE;
    
    // maskBuf: uint8_t类型，大小为tileDataNum/4（因为每个元素用8位表示）
    computeMem += (tileDataNum + 3) / 4;  // 向上取整
    
    // 3. 系统预留和内存对齐开销（约2-3%）
    uint32_t systemOverhead = AlignSize(dataTransferMem + computeMem, 256) - (dataTransferMem + computeMem);
    
    // 4. 地址对齐带来的额外开销（保守估计1%）
    uint32_t alignmentOverhead = (dataTransferMem + computeMem) / 100;
    
    return dataTransferMem + computeMem + systemOverhead + alignmentOverhead;
}

// 动态计算最优tile大小
static uint32_t CalculateOptimalTileSize(uint32_t dataType, uint64_t ubSize, uint32_t typeLength, uint64_t totalElements) {
    const uint32_t MIN_TILE_SIZE = 256;
    const uint32_t MAX_TILE_SIZE = 16 * 1024;
    const uint32_t SYSTEM_RESERVE = 2048;  // 系统预留2KB
    
    uint32_t availableUb = ubSize - SYSTEM_RESERVE;
    
    // 二分查找最优tile大小
    uint32_t low = MIN_TILE_SIZE;
    uint32_t high = (totalElements < MAX_TILE_SIZE) ? totalElements : MAX_TILE_SIZE;
    uint32_t bestTileSize = low;
    
    while (low <= high) {
        uint32_t mid = (low + high) / 2;
        uint32_t alignedMid = AlignSize(mid, 32/typeLength);  // 数据拷贝对齐
        
        uint32_t requiredMem = CalculateKernelMemoryRequirement(dataType, alignedMid, typeLength);
        
        if (requiredMem <= availableUb) {
            // 当前tile大小可以容纳，尝试更大的tile
            bestTileSize = alignedMid;
            low = mid + 1;
        } else {
            // 当前tile大小太大，尝试更小的tile
            high = mid - 1;
        }
    }
    
    // 最终检查，确保最佳tile大小是安全的
    uint32_t finalRequiredMem = CalculateKernelMemoryRequirement(dataType, bestTileSize, typeLength);
    if (finalRequiredMem > availableUb) {
        // 如果仍然超出，逐步减小tile大小直到安全
        while (bestTileSize > MIN_TILE_SIZE && finalRequiredMem > availableUb) {
            bestTileSize = bestTileSize * 9 / 10;  // 减少10%
            bestTileSize = AlignSize(bestTileSize, 32/typeLength);
            finalRequiredMem = CalculateKernelMemoryRequirement(dataType, bestTileSize, typeLength);
        }
    }
    
    return (bestTileSize < MIN_TILE_SIZE) ? MIN_TILE_SIZE : bestTileSize;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context) {
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);
    
    uint32_t typeLength = 0;
    ge::TypeUtils::GetDataTypeLength(context->GetInputDesc(0)->GetDataType(), typeLength);
    
    size_t usrSize = COMPUTE_ALIGNMENT * 2;
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = usrSize;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus SoftplusV2GradTilingFunc(gert::TilingContext* context) {
    SoftplusV2GradTilingData* tiling = context->GetTilingData<SoftplusV2GradTilingData>();
    if (tiling == nullptr) {
        return ge::GRAPH_FAILED;
    }
    
    uint64_t ubSize;
    int64_t coreNum;
    ge::graphStatus ret = GetPlatformInfo(context, ubSize, coreNum);
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }

    auto dataType = context->GetInputDesc(0)->GetDataType();
    uint64_t inputNum = context->GetInputShape(0)->GetStorageShape().GetShapeSize();
    if (inputNum == 0) {
        return ge::GRAPH_FAILED;
    }

    uint32_t typeLength = 0;
    ge::TypeUtils::GetDataTypeLength(dataType, typeLength);
    
    uint32_t dataTypeFlag = 0;
    if (dataType == ge::DT_FLOAT16) {
        dataTypeFlag = 0;
    } else if (dataType == ge::DT_FLOAT) {
        dataTypeFlag = 1;
    } else if (dataType == ge::DT_BF16) {
        dataTypeFlag = 2;
    }

    // 关键优化：动态计算最优tile大小
    uint32_t tileDataNum = CalculateOptimalTileSize(dataTypeFlag, ubSize, typeLength, inputNum);
    
    // 对齐处理
    uint32_t elementsPerDataCopyAlign = DATA_COPY_ALIGNMENT / typeLength;
    uint32_t elementsPerComputeAlign = COMPUTE_ALIGNMENT / sizeof(float);

    tileDataNum = AlignSize(tileDataNum, elementsPerDataCopyAlign);

    // 输入数据对齐
    uint64_t inputLengthAlgin32 = ((inputNum + BLOCK_SIZE - 1) / BLOCK_SIZE) * BLOCK_SIZE;

    // 核心数调整
    if (tileDataNum >= inputNum) {
        coreNum = 1;
        tileDataNum = AlignSize(inputNum, elementsPerDataCopyAlign);
    } else {
        uint64_t maxNeededCores = (inputLengthAlgin32 + BLOCK_SIZE - 1) / BLOCK_SIZE;
        coreNum = (coreNum < maxNeededCores) ? coreNum : maxNeededCores;
    }

    if (BLOCK_SIZE == 0 || coreNum == 0 || tileDataNum == 0) {
        OP_LOGE(context, "Invalid tiling parameters: BLOCK_SIZE=%u, coreNum=%ld, tileDataNum=%u", 
                BLOCK_SIZE, coreNum, tileDataNum);
        return ge::GRAPH_FAILED;
    }

    // 计算每个Core的Block分配
    uint64_t totalBlocks = inputLengthAlgin32 / BLOCK_SIZE;
    uint64_t blocksPerCore = totalBlocks / coreNum;
    uint64_t tailBlocks = totalBlocks % coreNum;

    // 大核小核数据计算
    uint64_t bigCoreBlocks = blocksPerCore + 1;
    uint64_t smallCoreBlocks = blocksPerCore;
    
    uint64_t bigCoreDataNum = bigCoreBlocks * BLOCK_SIZE;
    uint64_t smallCoreDataNum = smallCoreBlocks * BLOCK_SIZE;
    
    bigCoreDataNum = AlignSize(bigCoreDataNum, elementsPerDataCopyAlign);
    smallCoreDataNum = AlignSize(smallCoreDataNum, elementsPerDataCopyAlign);

    // 计算tile数量和尾块
    uint64_t bigTileNum = (bigCoreDataNum + tileDataNum - 1) / tileDataNum;
    uint64_t smallTileNum = (smallCoreDataNum + tileDataNum - 1) / tileDataNum;
    
    uint64_t bigTailDataNum = bigCoreDataNum - (bigTileNum - 1) * tileDataNum;
    uint64_t smallTailDataNum = smallCoreDataNum - (smallTileNum - 1) * tileDataNum;
    
    if (bigTailDataNum == 0) {
        bigTailDataNum = tileDataNum;
        bigTileNum = (bigCoreDataNum + tileDataNum - 1) / tileDataNum;
    }
    if (smallTailDataNum == 0) {
        smallTailDataNum = tileDataNum;
        smallTileNum = (smallCoreDataNum + tileDataNum - 1) / tileDataNum;
    }

    // 计算对齐后的计算数据量
    uint32_t bigProcessDataNumComputes = AlignSize(tileDataNum * sizeof(float), COMPUTE_ALIGNMENT) / sizeof(float);
    uint32_t smallProcessDataNumComputes = bigProcessDataNumComputes;
    uint32_t tailBigProcessDataNumComputes = AlignSize(bigTailDataNum * sizeof(float), COMPUTE_ALIGNMENT) / sizeof(float);
    uint32_t tailSmallProcessDataNumComputes = AlignSize(smallTailDataNum * sizeof(float), COMPUTE_ALIGNMENT) / sizeof(float);

    // 填充Tiling参数
    tiling->dataType = dataTypeFlag;
    tiling->typeLength = typeLength;
    tiling->smallCoreDataNum = static_cast<uint32_t>(smallCoreDataNum);
    tiling->bigCoreDataNum = static_cast<uint32_t>(bigCoreDataNum);
    tiling->tileDataNum = static_cast<uint32_t>(tileDataNum);
    tiling->smallTailDataNum = static_cast<uint32_t>(smallTailDataNum);
    tiling->bigTailDataNum = static_cast<uint32_t>(bigTailDataNum);
    tiling->finalSmallTileNum = static_cast<uint32_t>(smallTileNum);
    tiling->finalBigTileNum = static_cast<uint32_t>(bigTileNum);
    tiling->tailBlockNum = static_cast<uint32_t>(tailBlocks);
    tiling->bigprocessDataNum_computes = bigProcessDataNumComputes;
    tiling->smallprocessDataNum_computes = smallProcessDataNumComputes;
    tiling->tailbigprocessDataNum_computes = tailBigProcessDataNumComputes;
    tiling->tailsmallprocessDataNum_computes = tailSmallProcessDataNumComputes;
    
    // 获取算子属性
    float beta = 1.0f;
    float threshold = 20.0f;
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const float* beta_ptr = attrs->GetFloat(0);
        if (beta_ptr != nullptr) beta = *beta_ptr;
        const float* threshold_ptr = attrs->GetFloat(1);
        if (threshold_ptr != nullptr) threshold = *threshold_ptr;
    }
    tiling->beta = beta;
    tiling->threshold = threshold;

    // 设置Workspace大小
    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS, OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);
    
    context->SetTilingKey(0);
    context->SetBlockDim(coreNum);
    
    // 记录内存使用情况
    uint32_t actualMemoryUsed = CalculateKernelMemoryRequirement(dataTypeFlag, tileDataNum, typeLength);
    uint32_t memoryUtilization = (actualMemoryUsed * 100) / ubSize;
    
    OP_LOGI(context, "SoftplusV2Grad Tiling: tileDataNum=%u, UB使用率=%u%%, 输入数据量=%lu", 
            tileDataNum, memoryUtilization, inputNum);
    
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(SoftplusV2Grad).Tiling(SoftplusV2GradTilingFunc).TilingParse<SoftplusV2GradCompileInfo>(TilingParseForSoftplusV2Grad);
} // namespace optiling