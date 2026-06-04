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
 * \file index_fill_d_tiling.cpp
 * \brief
 */
#include "log/log.h"
#include "util/math_util.h"
#include "op_host/tiling_util.h"
#include "tiling/platform/platform_ascendc.h"
#include "register/op_impl_registry.h"
#include "op_host/tiling_templates_registry.h"
#include "../op_kernel/index_fill_d_tiling_data.h"
#include "../op_kernel/index_fill_d_tiling_key.h"

namespace optiling {

    using namespace Ops::NN::OpTiling;

    const uint32_t BLOCK_SIZE = 256;
    const uint32_t WS_SYS_SIZE = 0;
    const uint32_t DATA_NUM_FP32 = 13;
    const uint32_t DATA_NUM_I32 = 12;
    const uint32_t DATA_NUM_FP16 = 7;
    const uint32_t DATA_NUM_BF16 = 11;
    const uint32_t DATA_NUM_I8 = 5;
    const uint32_t DATA_NUM_I16 = 10;
    const uint32_t DATA_NUM_I64 = 36;
    const uint32_t DATA_NUM_FP64 = 36;
    const uint32_t TILE_SPLIT_NUM = 1024;
    const uint32_t SINGLE_BUFFER_NUM = 1;
    const uint32_t DOUBLE_BUFFER_NUM = 2;
    struct IndexFillDCompileInfo {};

    static ge::graphStatus TilingParseForIndexFillD([[maybe_unused]] gert::TilingParseContext* context)
    {
        return ge::GRAPH_SUCCESS;
    }

    static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
    {
        auto platformInfo = context->GetPlatformInfo();
        OP_CHECK_IF(platformInfo == nullptr, OP_LOGE(context, "platformInfo is nullptr"), return ge::GRAPH_FAILED);
        // 获取ubsize coreNum
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
        coreNum = ascendcPlatform.GetCoreNumAiv();
        OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
        OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
        return ge::GRAPH_SUCCESS;
    }

    static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
    {
        OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
        uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
        size_t* currentWorkspace = context->GetWorkspaceSizes(
            1); // 通过框架获取workspace的指针，GetWorkspaceSizes入参为所需workspace的块数。当前限制使用一块。
        currentWorkspace[0] = sysWorkspaceSize;
        return ge::GRAPH_SUCCESS;
    }

    // 辅助函数：根据数据类型获取UB数据量倍数
    static uint64_t GetUbDataNumberByType(ge::DataType dataType)
    {
        switch (dataType)
        {
            case ge::DT_FLOAT:   return DATA_NUM_FP32;
            case ge::DT_BF16:    return DATA_NUM_BF16;
            case ge::DT_FLOAT16: return DATA_NUM_FP16;
            case ge::DT_INT32:   return DATA_NUM_I32;
            case ge::DT_BOOL:
            case ge::DT_INT8:
            case ge::DT_UINT8:   return DATA_NUM_I8;
            case ge::DT_INT16:   return DATA_NUM_I16;
            case ge::DT_DOUBLE:  return DATA_NUM_FP64;
            case ge::DT_INT64:   return DATA_NUM_I64;
            default:             return 0;
        }
    }

    static ge::graphStatus GetShapeAttrsInfo(gert::TilingContext* context,
                                        uint64_t ubSize, uint64_t coreNum,
                                        uint64_t& inputNum, uint64_t& inputBytes,
                                        uint64_t& tileBlockNum, uint64_t& tileDataNum,
                                        uint64_t& inputLengthAlgin, uint32_t& bufferNum)
    {
        inputNum = context->GetInputShape(0)->GetStorageShape().GetShapeSize();
        if (inputNum == 0) {
            OP_LOGE(context, "inputNum is 0");
            return ge::GRAPH_FAILED;
        }
        
        uint32_t typeLength = 0;
        auto dataType = context->GetInputDesc(0)->GetDataType();
        ge::TypeUtils::GetDataTypeLength(dataType, typeLength);
        
        uint64_t inputLength = inputNum * typeLength;
        inputBytes = inputLength / inputNum;
        
        // 获取UB数据量倍数
        uint64_t ubDataNumber = GetUbDataNumberByType(dataType);
        
        // 计算对齐后的输入长度
        inputLengthAlgin = (((inputLength + BLOCK_SIZE - 1) / BLOCK_SIZE) * BLOCK_SIZE);
        
        // 计算单流水所需的总UB空间，动态决定buffer数量
        uint64_t singleBufferNeedSize = inputLengthAlgin * ubDataNumber / typeLength;
        bufferNum = singleBufferNeedSize <= coreNum * ubSize ? SINGLE_BUFFER_NUM : DOUBLE_BUFFER_NUM;
        
        // 校验并计算tile参数
        if (ubDataNumber == 0 || bufferNum == 0 || inputBytes == 0) {
            OP_LOGE(context, "ubDataNumber=%lu, bufferNum=%u, inputBytes=%lu are invalid", 
                    ubDataNumber, bufferNum, inputBytes);
            return ge::GRAPH_FAILED;
        }
        
        tileBlockNum = (ubSize / bufferNum / BLOCK_SIZE) * typeLength / ubDataNumber;
        tileDataNum = (tileBlockNum * BLOCK_SIZE) / inputBytes;
        
        return ge::GRAPH_SUCCESS;
    }

    static ge::graphStatus CalculateCoreBlockNums(
        gert::TilingContext* context,
        uint64_t inputLengthAlgin,
        int64_t coreNum,
        uint64_t tileBlockNum,
        uint64_t inputBytes,
        uint64_t tileDataNum,
        uint64_t& smallCoreDataNum,
        uint64_t& bigCoreDataNum,
        uint64_t& smallTailDataNum,
        uint64_t& bigTailDataNum,
        uint64_t& finalSmallTileNum,
        uint64_t& finalBigTileNum,
        uint64_t& tailBlockNum)
    {
        if(0 == BLOCK_SIZE || 0 == coreNum || 0 == tileBlockNum || 0 == inputBytes) {
            OP_LOGE(context, "BLOCK_SIZE is 0 or coreNum is 0 or tileBlockNum is 0 or inputBytes is 0");
            return ge::GRAPH_FAILED;
        }
        
        uint64_t everyCoreInputBlockNum = inputLengthAlgin / BLOCK_SIZE / coreNum;
        tailBlockNum = (inputLengthAlgin / BLOCK_SIZE) % coreNum;
        
        smallCoreDataNum = everyCoreInputBlockNum * BLOCK_SIZE / inputBytes;
        uint64_t smallTileNum = everyCoreInputBlockNum / tileBlockNum;
        finalSmallTileNum = (everyCoreInputBlockNum % tileBlockNum) == 0 ? smallTileNum : smallTileNum + 1;
        smallTailDataNum = smallCoreDataNum - (tileDataNum * smallTileNum);
        smallTailDataNum = smallTailDataNum == 0 ? tileDataNum : smallTailDataNum;

        everyCoreInputBlockNum += 1;
        bigCoreDataNum = everyCoreInputBlockNum * BLOCK_SIZE / inputBytes;
        uint64_t bigTileNum = everyCoreInputBlockNum / tileBlockNum;
        finalBigTileNum = (everyCoreInputBlockNum % tileBlockNum) == 0 ? bigTileNum : bigTileNum + 1;
        bigTailDataNum = bigCoreDataNum - tileDataNum * bigTileNum;
        bigTailDataNum = bigTailDataNum == 0 ? tileDataNum : bigTailDataNum;
        
        return ge::GRAPH_SUCCESS;
    }

    static ge::graphStatus IndexFillDTilingFunc(gert::TilingContext* context)
    {
        IndexFillDTilingData* tiling = context->GetTilingData<IndexFillDTilingData>();
        OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
        OP_CHECK_IF(
            memset_s(tiling, sizeof(IndexFillDTilingData), 0, sizeof(IndexFillDTilingData)) != EOK,
            OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);
        
        // 获取平台运行信息
        // 获取输入数据信息和动态决定buffer数量
        uint64_t ubSize, inputNum, inputBytes, tileBlockNum, tileDataNum, inputLengthAlgin;
        int64_t coreNum;
        uint32_t bufferNum;
        ge::graphStatus ret = GetPlatformInfo(context, ubSize, coreNum);
        OP_CHECK_IF(ret != ge::GRAPH_SUCCESS,
            OP_LOGE(context, "GetPlatformInfo error"), return ret);

        ret = GetShapeAttrsInfo(context, ubSize, coreNum, inputNum, inputBytes, tileBlockNum,
                               tileDataNum, inputLengthAlgin, bufferNum);
        OP_CHECK_IF(ret != ge::GRAPH_SUCCESS,
            OP_LOGE(context, "GetShapeAttrsInfo error"), return ret);

        // 计算coreNum
        uint64_t calcCoreNum = inputNum / TILE_SPLIT_NUM;

        if (inputNum % TILE_SPLIT_NUM) calcCoreNum = calcCoreNum + 1;
        coreNum = (calcCoreNum < static_cast<uint64_t>(coreNum)) ? calcCoreNum : coreNum;
        
        // 计算每个core处理的数据块数
        uint64_t smallCoreDataNum, bigCoreDataNum, smallTailDataNum, bigTailDataNum, finalSmallTileNum, finalBigTileNum, tailBlockNum;
        ret = CalculateCoreBlockNums(context, inputLengthAlgin, coreNum, tileBlockNum, inputBytes,
                                    tileDataNum, smallCoreDataNum, bigCoreDataNum,
                                    smallTailDataNum, bigTailDataNum, finalSmallTileNum,
                                    finalBigTileNum, tailBlockNum);
        OP_CHECK_IF(ret != ge::GRAPH_SUCCESS,
            OP_LOGE(context, "CalculateCoreBlockNums error"), return ret);
        
        // 设置tiling数据
        tiling->smallCoreDataNum = smallCoreDataNum;
        tiling->bigCoreDataNum = bigCoreDataNum;
        tiling->tileDataNum = tileDataNum;
        tiling->smallTailDataNum = smallTailDataNum;
        tiling->bigTailDataNum = bigTailDataNum;
        tiling->finalSmallTileNum = finalSmallTileNum;
        tiling->finalBigTileNum = finalBigTileNum;
        tiling->tailBlockNum = tailBlockNum;
        
        // 计算workspace大小
        OP_CHECK_IF(GetWorkspaceSize(context) != ge::GRAPH_SUCCESS, 
                   OP_LOGE(context, "GetWorkspaceSize error"), return ge::GRAPH_FAILED);
        uint64_t tilingKey = 0;
        if(bufferNum == DOUBLE_BUFFER_NUM) {
            tilingKey = GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_0);
        }
        else {
            tilingKey = GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_1);
        }
        context->SetTilingKey(tilingKey);
        context->SetBlockDim(coreNum);
        
        return ge::GRAPH_SUCCESS;
    }

    // tiling注册入口.
    IMPL_OP_OPTILING(IndexFillD).Tiling(IndexFillDTilingFunc).TilingParse<IndexFillDCompileInfo>(TilingParseForIndexFillD);
} // namespace optiling