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
#include "../op_kernel/softplus_backward_tiling_data.h"
#include "tiling_base/tiling_util.h"
#include "tiling/platform/platform_ascendc.h"
#include "register/op_impl_registry.h"
#include "tiling_base/tiling_templates_registry.h"
#include "log/log.h"

namespace optiling {
    static const uint32_t BLOCK_SIZE = 32;
    static const uint32_t BUFFER_NUM = 2;
    static const uint32_t UB_DATA_NUMBER = 16;
    static const uint32_t DATA_COPY_ALIGNMENT = 32;    // DataCopy要求32字节对齐
    static const uint32_t COMPUTE_ALIGNMENT = 256;     // Compare等计算操作要求256字节对齐

// 对齐计算函数
static uint32_t AlignSize(uint32_t size, uint32_t alignment) {
    return (size + alignment - 1) / alignment * alignment;
}

struct SoftplusBackwardCompileInfo {};

static ge::graphStatus TilingParseForSoftplusBackward([[maybe_unused]] gert::TilingParseContext* context) {
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum) {
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    coreNum = ascendcPlatform.GetCoreNum();
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);
    
    // 计算Workspace大小，确保对齐
    uint32_t typeLength = 0;
    ge::TypeUtils::GetDataTypeLength(context->GetInputDesc(0)->GetDataType(), typeLength);
    
    // Workspace用于临时存储对齐后的数据
    size_t usrSize = COMPUTE_ALIGNMENT * 2; // 预留足够的对齐空间
    
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = usrSize;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus SoftplusBackwardTilingFunc(gert::TilingContext* context) {
    SoftplusBackwardTilingData* tiling = context->GetTilingData<SoftplusBackwardTilingData>();
    if (tiling == nullptr) {
        return ge::GRAPH_FAILED;
    }
    
    uint64_t ubSize;
    int64_t coreNum;
    ge::graphStatus ret = GetPlatformInfo(context, ubSize, coreNum);
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }

    // 获取输入数据信息
    auto dataType = context->GetInputDesc(0)->GetDataType();
    uint64_t inputNum = context->GetInputShape(0)->GetStorageShape().GetShapeSize();
    if (inputNum == 0) {
        return ge::GRAPH_FAILED;
    }

    uint32_t typeLength = 0;
    ge::TypeUtils::GetDataTypeLength(dataType, typeLength);
    
    // 设置数据类型标识
    uint32_t dataTypeFlag = 0;
    if (dataType == ge::DT_FLOAT16) {
        dataTypeFlag = 0;
    } else if (dataType == ge::DT_FLOAT) {
        dataTypeFlag = 1;
    } else if (dataType == ge::DT_BF16) {
        dataTypeFlag = 2;
    }

    // 关键修复1：计算DataCopy对齐要求的元素数
    uint32_t elementsPerDataCopyAlign = DATA_COPY_ALIGNMENT / typeLength;
    uint32_t elementsPerComputeAlign = COMPUTE_ALIGNMENT / sizeof(float);

    // 计算UB可容纳的元素数（以float为单位，因为计算使用float32）
    uint64_t ubElementCapacity = ubSize / sizeof(float);
    
    // 确保每个tile的字节数满足对齐要求
    uint32_t tileBlockNum = (ubElementCapacity / BLOCK_SIZE / BUFFER_NUM) / UB_DATA_NUMBER;
    uint32_t tileDataNum = tileBlockNum * BLOCK_SIZE;

    // 关键修复2：将tileDataNum对齐到DataCopy要求（32字节）
    tileDataNum = AlignSize(tileDataNum, elementsPerDataCopyAlign);

    // 输入数据按BLOCK_SIZE对齐
    uint64_t inputLengthAlgin32 = AlignSize(inputNum, BLOCK_SIZE);

    // 核心数限制
    if (tileDataNum >= inputNum) {
        coreNum = 1;
        tileDataNum = AlignSize(inputNum, elementsPerDataCopyAlign);
    } else {
        coreNum = (coreNum < inputLengthAlgin32 / BLOCK_SIZE) ? coreNum : inputLengthAlgin32 / BLOCK_SIZE;
    }

    if (BLOCK_SIZE == 0 || coreNum == 0) {
        return ge::GRAPH_FAILED;
    }

    // 计算每个Core的Block分配
    uint64_t everyCoreInputBlockNum = inputLengthAlgin32 / BLOCK_SIZE / coreNum;
    uint64_t tailBlockNum = (inputLengthAlgin32 / BLOCK_SIZE) % coreNum;

    // 小核数据计算
    uint64_t smallCoreDataNum = everyCoreInputBlockNum * BLOCK_SIZE;
    smallCoreDataNum = AlignSize(smallCoreDataNum, elementsPerDataCopyAlign);
    
    uint64_t smallTileNum = everyCoreInputBlockNum / (tileDataNum / BLOCK_SIZE);
    uint64_t finalSmallTileNum = (everyCoreInputBlockNum % (tileDataNum / BLOCK_SIZE)) == 0 ? smallTileNum : smallTileNum + 1;
    uint64_t smallTailDataNum = smallCoreDataNum - (tileDataNum * smallTileNum);
    smallTailDataNum = (smallTailDataNum == 0) ? tileDataNum : AlignSize(smallTailDataNum, elementsPerDataCopyAlign);
    
    // 关键修复3：计算缓冲区大小必须256字节对齐（Compare操作要求）
    uint32_t smallprocessDataNum_computes = AlignSize(tileDataNum, elementsPerComputeAlign);
    uint32_t tailsmallprocessDataNum_computes = AlignSize(smallTailDataNum, elementsPerComputeAlign);

    // 大核数据计算
    uint64_t bigCoreDataNum = (everyCoreInputBlockNum + 1) * BLOCK_SIZE;
    bigCoreDataNum = AlignSize(bigCoreDataNum, elementsPerDataCopyAlign);
    
    uint64_t bigTileNum = (everyCoreInputBlockNum + 1) / (tileDataNum / BLOCK_SIZE);
    uint64_t finalBigTileNum = ((everyCoreInputBlockNum + 1) % (tileDataNum / BLOCK_SIZE)) == 0 ? bigTileNum : bigTileNum + 1;
    uint64_t bigTailDataNum = bigCoreDataNum - tileDataNum * bigTileNum;
    bigTailDataNum = (bigTailDataNum == 0) ? tileDataNum : AlignSize(bigTailDataNum, elementsPerDataCopyAlign);
    
    uint32_t bigprocessDataNum_computes = AlignSize(tileDataNum, elementsPerComputeAlign);
    uint32_t tailbigprocessDataNum_computes = AlignSize(bigTailDataNum, elementsPerComputeAlign);

    // 填充Tiling参数
    tiling->dataType = dataTypeFlag;
    tiling->typeLength = typeLength;
    tiling->smallCoreDataNum = static_cast<uint32_t>(smallCoreDataNum);
    tiling->bigCoreDataNum = static_cast<uint32_t>(bigCoreDataNum);
    tiling->tileDataNum = static_cast<uint32_t>(tileDataNum);
    tiling->smallTailDataNum = static_cast<uint32_t>(smallTailDataNum);
    tiling->bigTailDataNum = static_cast<uint32_t>(bigTailDataNum);
    tiling->finalSmallTileNum = static_cast<uint32_t>(finalSmallTileNum);
    tiling->finalBigTileNum = static_cast<uint32_t>(finalBigTileNum);
    tiling->tailBlockNum = static_cast<uint32_t>(tailBlockNum);
    tiling->bigprocessDataNum_computes = bigprocessDataNum_computes;
    tiling->smallprocessDataNum_computes = smallprocessDataNum_computes;
    tiling->tailbigprocessDataNum_computes = tailbigprocessDataNum_computes;
    tiling->tailsmallprocessDataNum_computes = tailsmallprocessDataNum_computes;
    
    // 获取SoftplusBackward算子属性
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
    
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(SoftplusBackward).Tiling(SoftplusBackwardTilingFunc).TilingParse<SoftplusBackwardCompileInfo>(TilingParseForSoftplusBackward);
} // namespace optiling