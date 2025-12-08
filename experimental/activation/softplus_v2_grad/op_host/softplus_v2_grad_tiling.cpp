/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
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
    static const uint32_t SYSTEM_RESERVE = 8192; // 增加系统预留到8KB，确保安全

// 对齐计算函数
static uint32_t AlignSize(uint32_t size, uint32_t alignment) {
    if (alignment == 0) return size;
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

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context) {
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);
    
    uint32_t typeLength = 0;
    ge::TypeUtils::GetDataTypeLength(context->GetInputDesc(0)->GetDataType(), typeLength);
    
    size_t usrSize = COMPUTE_ALIGNMENT * 2;
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = usrSize;
    return ge::GRAPH_SUCCESS;
}

// 精确计算Kernel侧内存需求（基于实际实现分析）
static uint32_t CalculateKernelMemoryRequirement(uint32_t dataType, uint32_t tileDataNum, uint32_t typeLength) {
    const uint32_t FLOAT_SIZE = sizeof(float);
    
    // 基于softplus_v2_grad.cpp的精确缓冲区分析[2,6](@ref)
    // 1. 数据搬运缓冲区：3个队列 × 双缓冲
    // 每个输入输出队列：tileDataNum * typeLength，对齐到32字节
    uint32_t inputQueueMem = 3 * BUFFER_NUM * AlignSize(tileDataNum * typeLength, DATA_COPY_ALIGNMENT);
    
    // 2. 计算缓冲区（精确计算，基于kernel实现）
    // mainComputeBuf: 3个float张量（gradOutputFloat, selfFloat, gradInputFloat）
    uint32_t mainComputeMem = 3 * AlignSize(tileDataNum * FLOAT_SIZE, COMPUTE_ALIGNMENT);
    
    // intermediateBuf: 用于中间计算（betaSelf, negBetaSelf, onePlusExp, sigmoid等）
    uint32_t intermediateMem = AlignSize(tileDataNum * FLOAT_SIZE, COMPUTE_ALIGNMENT);
    
    // tempBuf1, tempBuf2: 2个临时float缓冲区
    uint32_t tempMem = 2 * AlignSize(tileDataNum * FLOAT_SIZE, COMPUTE_ALIGNMENT);
    
    // maskBuf: uint8_t掩码缓冲区（每个元素1字节）
    uint32_t maskMem = AlignSize(tileDataNum, COMPUTE_ALIGNMENT);
    
    // 3. 数据类型转换开销（bfloat16->float32会使内存需求翻倍）
    float dataTypeFactor = 1.0f;
    if (dataType == 0 || dataType == 2) { // float16或bfloat16
        dataTypeFactor = 2.0f; // 上转为float32，内存需求翻倍
    }
    
    // 4. 流水线和双缓冲开销[6](@ref)
    uint32_t pipelineOverhead = AlignSize(tileDataNum * FLOAT_SIZE, COMPUTE_ALIGNMENT);
    
    // 5. 内存对齐额外开销（估计为总内存的10%）
    uint32_t totalBaseMem = inputQueueMem + mainComputeMem + intermediateMem + tempMem + maskMem + pipelineOverhead;
    uint32_t alignmentOverhead = totalBaseMem * 10 / 100;
    
    // 6. 系统管理和安全边际（15%）
    uint32_t managementOverhead = totalBaseMem * 15 / 100;
    
    // 总内存需求（应用数据类型因子）
    uint32_t totalMemory = static_cast<uint32_t>(totalBaseMem * dataTypeFactor) + 
                          alignmentOverhead + managementOverhead + SYSTEM_RESERVE;
    
    return totalMemory;
}

// 安全计算最大Tile大小（保守策略）
static uint32_t CalculateSafeTileSize(uint32_t dataType, uint64_t ubSize, uint32_t typeLength, uint64_t totalElements) {
    const uint32_t MIN_TILE_SIZE = 64;    // 减小最小Tile大小
    const uint32_t MAX_TILE_SIZE = 4 * 1024; // 大幅减小最大Tile大小，防止UB溢出
    
    uint64_t availableUB = ubSize - SYSTEM_RESERVE;
   
    
    // 二分查找安全Tile大小
    uint32_t low = MIN_TILE_SIZE;
    uint32_t high = (totalElements < MAX_TILE_SIZE) ? static_cast<uint32_t>(totalElements) : MAX_TILE_SIZE;
    uint32_t bestTileSize = low;
    
    int maxIterations = 20; // 防止无限循环
    int iterations = 0;
    
    while (low <= high && iterations < maxIterations) {
        iterations++;
        uint32_t mid = (low + high) / 2;
        
        // 简化对齐计算，减少对齐开销
        uint32_t alignedMid = AlignSize(mid, 64 / typeLength); // 使用64字节对齐减少开销
        
        uint32_t requiredMem = CalculateKernelMemoryRequirement(dataType, alignedMid, typeLength);
        
        if (requiredMem <= availableUB) {
            // 当前大小安全，但继续检查更保守的值
            bestTileSize = alignedMid;
            low = mid + 1;
            
            // 额外安全检查：如果接近UB限制，提前终止
            if (requiredMem > availableUB * 85 / 100) {
                break;
            }
        } else {
            // 当前大小超出UB容量，尝试更小的Tile
            high = mid - 1;
        }
    }
    
    // 最终安全检查：逐步验证直到找到安全值
    uint32_t finalTileSize = bestTileSize;
    uint32_t finalRequiredMem = CalculateKernelMemoryRequirement(dataType, finalTileSize, typeLength);
    
    int safetyChecks = 0;
    while (finalRequiredMem > availableUB && finalTileSize > MIN_TILE_SIZE && safetyChecks < 10) {
        safetyChecks++;
        finalTileSize = finalTileSize * 7 / 10; // 减少30%
        finalTileSize = AlignSize(finalTileSize, 64 / typeLength);
        finalRequiredMem = CalculateKernelMemoryRequirement(dataType, finalTileSize, typeLength);
    }
    
    // 确保不超过总元素数
    if (finalTileSize > totalElements) {
        finalTileSize = AlignSize(static_cast<uint32_t>(totalElements), 64 / typeLength);
    }
    
    // 最终边界检查
    if (finalTileSize < MIN_TILE_SIZE) {
        finalTileSize = MIN_TILE_SIZE;
    }
    
    return finalTileSize;
}

static ge::graphStatus SoftplusV2GradTilingFunc(gert::TilingContext* context) {
    SoftplusV2GradTilingData* tiling = context->GetTilingData<SoftplusV2GradTilingData>();
    if (tiling == nullptr) {
        OP_LOGE(context, "tiling data is nullptr");
        return ge::GRAPH_FAILED;
    }
    
    uint64_t ubSize;
    int64_t coreNum;
    ge::graphStatus ret = GetPlatformInfo(context, ubSize, coreNum);
    if (ret != ge::GRAPH_SUCCESS) {
        OP_LOGE(context, "GetPlatformInfo failed");
        return ret;
    }

    auto dataType = context->GetInputDesc(0)->GetDataType();
    uint64_t inputNum = context->GetInputShape(0)->GetStorageShape().GetShapeSize();
    if (inputNum == 0) {
        OP_LOGE(context, "input number is zero");
        return ge::GRAPH_FAILED;
    }

    uint32_t typeLength = 0;
    ge::TypeUtils::GetDataTypeLength(dataType, typeLength);
    if (typeLength == 0) {
        OP_LOGE(context, "type length is zero");
        return ge::GRAPH_FAILED;
    }
    
    uint32_t dataTypeFlag = 0;
    if (dataType == ge::DT_FLOAT16) {
        dataTypeFlag = 0;
    } else if (dataType == ge::DT_FLOAT) {
        dataTypeFlag = 1;
    } else if (dataType == ge::DT_BF16) {
        dataTypeFlag = 2;
    } else {
        OP_LOGE(context, "unsupported data type");
        return ge::GRAPH_FAILED;
    }

    // 关键修复：使用更安全保守的Tile大小计算
    uint32_t tileDataNum = CalculateSafeTileSize(dataTypeFlag, ubSize, typeLength, inputNum);
    
    // 简化对齐要求，减少对齐开销
    uint32_t elementsPerDataCopyAlign = (typeLength > 0) ? 64 / typeLength : 1; // 使用64字节对齐减少开销
    uint32_t elementsPerComputeAlign = COMPUTE_ALIGNMENT / sizeof(float);

    // 输入数据对齐
    uint64_t inputLengthAlgin32 = ((inputNum + BLOCK_SIZE - 1) / BLOCK_SIZE) * BLOCK_SIZE;

    // 核心数调整：保守策略，优先保证单核安全
    if (tileDataNum >= inputNum) {
        coreNum = 1;
        tileDataNum = AlignSize(static_cast<uint32_t>(inputNum), elementsPerDataCopyAlign);
        OP_LOGI(context, "Using single core processing, tileDataNum=%u", tileDataNum);
    } else {
        // 限制核心数，避免过度切分
        uint64_t maxNeededCores = (inputLengthAlgin32 + BLOCK_SIZE - 1) / BLOCK_SIZE;
        coreNum = (coreNum < maxNeededCores) ? coreNum : static_cast<int64_t>(maxNeededCores);
        
        // 确保每个核心有足够的工作量，避免过度切分
        uint64_t minDataPerCore = tileDataNum * 2;
        uint64_t maxCoresByData = (inputNum + minDataPerCore - 1) / minDataPerCore;
        if (maxCoresByData < static_cast<uint64_t>(coreNum)) {
            coreNum = (maxCoresByData > 0) ? static_cast<int64_t>(maxCoresByData) : 1;
            OP_LOGI(context, "Adjusted core count to %ld based on data distribution", coreNum);
        }
        
        // 对于bfloat16，进一步限制核心数以确保安全
        if (dataTypeFlag == 2 && coreNum > 4) {
            coreNum = 4;
            OP_LOGI(context, "Limited core count to 4 for bfloat16 safety");
        }
    }

    // 严格的安全检查
    if (BLOCK_SIZE == 0 || coreNum == 0 || tileDataNum == 0) {
        OP_LOGE(context, "Invalid tiling parameters: BLOCK_SIZE=%u, coreNum=%ld, tileDataNum=%u", 
                BLOCK_SIZE, coreNum, tileDataNum);
        return ge::GRAPH_FAILED;
    }

    // 最终内存使用检查
    uint32_t finalMemoryRequired = CalculateKernelMemoryRequirement(dataTypeFlag, tileDataNum, typeLength);
    if (finalMemoryRequired > ubSize) {
        OP_LOGW(context, "Memory requirement %u may exceed UB size %lu, applying emergency reduction", 
                finalMemoryRequired, ubSize);
        
        // 紧急减小Tile大小
        tileDataNum = tileDataNum * 5 / 10; // 减少50%
        tileDataNum = AlignSize(tileDataNum, elementsPerDataCopyAlign);
        
        // 重新检查
        finalMemoryRequired = CalculateKernelMemoryRequirement(dataTypeFlag, tileDataNum, typeLength);
        if (finalMemoryRequired > ubSize) {
            OP_LOGE(context, "Emergency reduction failed, memory requirement %u still exceeds UB size %lu", 
                    finalMemoryRequired, ubSize);
            return ge::GRAPH_FAILED;
        }
    }

    // 计算每个Core的Block分配（简化逻辑）
    uint64_t totalBlocks = (inputLengthAlgin32 + BLOCK_SIZE - 1) / BLOCK_SIZE;
    uint64_t blocksPerCore = totalBlocks / coreNum;
    uint64_t tailBlocks = totalBlocks % coreNum;

    // 大核和小核数据计算
    uint64_t bigCoreBlocks = blocksPerCore + (tailBlocks > 0 ? 1 : 0);
    uint64_t smallCoreBlocks = blocksPerCore;
    
    uint64_t bigCoreDataNum = bigCoreBlocks * BLOCK_SIZE;
    uint64_t smallCoreDataNum = smallCoreBlocks * BLOCK_SIZE;
    
    // 最小化对齐操作
    bigCoreDataNum = AlignSize(static_cast<uint32_t>(bigCoreDataNum), elementsPerDataCopyAlign);
    smallCoreDataNum = AlignSize(static_cast<uint32_t>(smallCoreDataNum), elementsPerDataCopyAlign);

    // 计算每个核的tile数量
    uint64_t bigTileNum = (bigCoreDataNum + tileDataNum - 1) / tileDataNum;
    uint64_t smallTileNum = (smallCoreDataNum + tileDataNum - 1) / tileDataNum;
    
    uint64_t bigTailDataNum = bigCoreDataNum % tileDataNum;
    uint64_t smallTailDataNum = smallCoreDataNum % tileDataNum;
    
    // 处理边界情况
    if (bigTailDataNum == 0) {
        bigTailDataNum = tileDataNum;
    }
    if (smallTailDataNum == 0) {
        smallTailDataNum = tileDataNum;
    }

    // 计算对齐后的计算数据量
    uint32_t bigProcessDataNumComputes = AlignSize(static_cast<uint32_t>(tileDataNum) * sizeof(float), COMPUTE_ALIGNMENT) / sizeof(float);
    uint32_t smallProcessDataNumComputes = bigProcessDataNumComputes;
    uint32_t tailBigProcessDataNumComputes = AlignSize(static_cast<uint32_t>(bigTailDataNum) * sizeof(float), COMPUTE_ALIGNMENT) / sizeof(float);
    uint32_t tailSmallProcessDataNumComputes = AlignSize(static_cast<uint32_t>(smallTailDataNum) * sizeof(float), COMPUTE_ALIGNMENT) / sizeof(float);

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
    if (GetWorkspaceSize(context) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context, "GetWorkspaceSize error");
        return ge::GRAPH_FAILED;
    }
    
    context->SetTilingKey(0);
    context->SetBlockDim(coreNum);
    
    // 详细的内存使用日志
    uint32_t actualMemoryUsed = CalculateKernelMemoryRequirement(dataTypeFlag, tileDataNum, typeLength);
    uint32_t memoryUtilization = (actualMemoryUsed * 100) / ubSize;
    
    OP_LOGI(context, "Safe SoftplusV2Grad Tiling: tileDataNum=%u, UB使用率=%u%%, 核心数=%ld, 输入数据量=%lu, 数据类型=%s", 
            tileDataNum, memoryUtilization, coreNum, inputNum, 
            (dataTypeFlag == 0) ? "float16" : (dataTypeFlag == 1) ? "float32" : "bfloat16");
    
    OP_LOGI(context, "Memory details: UB大小=%lu, 实际需求=%u, 安全边际=%u%%", 
            ubSize, actualMemoryUsed, 100 - memoryUtilization);
    
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(SoftplusV2Grad).Tiling(SoftplusV2GradTilingFunc).TilingParse<SoftplusV2GradCompileInfo>(TilingParseForSoftplusV2Grad);
} // namespace optiling