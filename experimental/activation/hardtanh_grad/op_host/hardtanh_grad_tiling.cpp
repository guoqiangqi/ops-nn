/**
 * This program is free software, you can redistribute it and/or modify it.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file hardtanh_grad_tiling.cpp
 * \brief
 */
#include <algorithm> 
#include "log/log.h"
#include "util/math_util.h"
#include "tiling_base/tiling_util.h"
#include "tiling/platform/platform_ascendc.h"
#include "register/op_impl_registry.h"
#include "tiling_base/tiling_templates_registry.h"
#include "../op_kernel/hardtanh_grad_tiling_data.h"
#include "../op_kernel/hardtanh_grad_tiling_key.h"

namespace optiling {

#define BLOCK_SIZE 32U
#define UB_DATA_NUM_UINT8 16U // 对应DT_FLOAT, DT_INT32, DT_UINT32类型的ub分块数量
#define UB_DATA_NUM_OTHER 8U // 对应DT_FLOAT16, DT_BFLOAT16, DT_INT16, DT_UINT16其他数据类型的ub分块数量
constexpr uint32_t BUFFER_NUM = 2;
constexpr uint32_t GM_ALIGN = 512;
constexpr uint32_t REPEAT_ALIGN = 256;
constexpr uint32_t RESERVED_UB_SIZE = 8 * 1024; // 910b, ub固定预留8k，用于select api的mode1和mode2
constexpr uint32_t DB_THRESHOLD_VALUE = 6144 * 24;
constexpr uint32_t MAX_TILEDATA = 6144;
constexpr uint32_t TILE_BASE_SIZE = 1024;
constexpr uint32_t TILE_THRESHOLD_FACTOR = 8;
constexpr uint32_t TILE_MAX_REGULAR_INDEX = 4;
constexpr uint32_t THRESHOLD_VALUE = 6144 * 20;
constexpr uint32_t BITS_PER_BYTE = 8;
struct HardtanhGradCompileInfo {};

static ge::graphStatus TilingParseForHardtanhGrad([[maybe_unused]] gert::TilingParseContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);
    // 获取ubsize coreNum
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    coreNum = ascendcPlatform.GetCoreNum();
    OP_CHECK_IF(coreNum <= 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(ubSize <= 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);
    size_t usrSize = 0;
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t* currentWorkspace = context->GetWorkspaceSizes(
        1); // 通过框架获取workspace的指针，GetWorkspaceSizes入参为所需workspace的块数。当前限制使用一块。
    currentWorkspace[0] = usrSize + sysWorkspaceSize;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus HardtanhGradTilingFunc(gert::TilingContext* context)
{
    // HardtanhGradTilingData tiling;
    HardtanhGradTilingData* tiling = context->GetTilingData<HardtanhGradTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(
        memset_s(tiling, sizeof(HardtanhGradTilingData), 0, sizeof(HardtanhGradTilingData)) != EOK,
        OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);
    // 获取平台运行信息
    uint64_t ubSize;
    int64_t coreNum;
    ge::graphStatus ret = GetPlatformInfo(context, ubSize, coreNum);
    OP_CHECK_IF(ret != ge::GRAPH_SUCCESS, OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);
    // 获取输入数据信息
    uint64_t inputNum, tileBlockNum, tileDataNum;
    OP_CHECK_IF(
        context == nullptr || context->GetInputShape(0) == nullptr, OP_LOGE(context, "context is nullptr"),
        return ge::GRAPH_FAILED);
    float min = *context->GetAttrs()->GetFloat(0);
    float max = *context->GetAttrs()->GetFloat(1);
    inputNum = context->GetInputShape(0)->GetStorageShape().GetShapeSize();
    uint32_t typeLength = 0;
    ge::TypeUtils::GetDataTypeLength(context->GetInputDesc(1)->GetDataType(), typeLength);
    uint64_t elemsPerGmBlock = (GM_ALIGN / typeLength);
    uint64_t inputLengthAlgin512 = (inputNum + elemsPerGmBlock - 1) / elemsPerGmBlock * elemsPerGmBlock;

    // 计算切分参数，选择合适的tilingKey
    uint64_t smallCoreDataNum, bigCoreDataNum, smallTailDataNum, bigTailDataNum;
    uint64_t finalSmallTileNum, finalBigTileNum, tailBlockNum;
    // 计算下最大的ub
    if (inputNum > DB_THRESHOLD_VALUE) 
    {// 大shape
        tileDataNum = MAX_TILEDATA; 
        uint64_t tilingKey = GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_1);
        context->SetTilingKey(tilingKey);
        // 核间切分
        int64_t needCoreNum = (inputLengthAlgin512 + tileDataNum * BUFFER_NUM - 1) / (tileDataNum * BUFFER_NUM);
        coreNum = ((coreNum) < needCoreNum) ? coreNum : needCoreNum;
        uint64_t needCoreDataNum = ((inputLengthAlgin512 + coreNum - 1) / coreNum);
        uint64_t needTileDataNum = (needCoreDataNum + BUFFER_NUM - 1) / BUFFER_NUM;
        needTileDataNum = (needTileDataNum + elemsPerGmBlock - 1) / elemsPerGmBlock * elemsPerGmBlock;
        tileDataNum = (tileDataNum < needTileDataNum) ? tileDataNum : needTileDataNum;
        uint64_t everyCoreInputBlockNum = inputLengthAlgin512 / elemsPerGmBlock / coreNum;
        tailBlockNum = (inputLengthAlgin512 / elemsPerGmBlock) % coreNum;
        smallCoreDataNum = everyCoreInputBlockNum * elemsPerGmBlock;
        finalSmallTileNum = (smallCoreDataNum + tileDataNum - 1) / tileDataNum;
        smallTailDataNum = smallCoreDataNum - (finalSmallTileNum - 1) * tileDataNum;
        bigCoreDataNum = smallCoreDataNum + elemsPerGmBlock;
        finalBigTileNum = (bigCoreDataNum + tileDataNum - 1) / tileDataNum;
        bigTailDataNum = bigCoreDataNum - (finalBigTileNum - 1) * tileDataNum;   
    }
    else
    { // 小shape
        uint64_t tilingKey = GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_0);
        context->SetTilingKey(tilingKey); 

        uint64_t threshold = TILE_BASE_SIZE * TILE_THRESHOLD_FACTOR;
        if (threshold == 0) {
            return ge::GRAPH_FAILED;
        }        
        uint64_t index = (inputLengthAlgin512 - 1) / threshold;
        tileDataNum = (index < TILE_MAX_REGULAR_INDEX) ? 
            (TILE_BASE_SIZE * (index + 1)) : MAX_TILEDATA;

        // 计算coreNum
        if (tileDataNum == 0) {
            return ge::GRAPH_FAILED;
        }
        int64_t needCoreNum = (inputLengthAlgin512 + tileDataNum  - 1) / tileDataNum;
        if (needCoreNum == 0) {
            return ge::GRAPH_FAILED;
        }        
        tileDataNum = (inputLengthAlgin512 + needCoreNum  - 1) / needCoreNum;
        tileDataNum = (tileDataNum + elemsPerGmBlock - 1) / elemsPerGmBlock * elemsPerGmBlock;
        if (tileDataNum == 0) {
            return ge::GRAPH_FAILED;
        }        
        coreNum = (inputLengthAlgin512 + tileDataNum  - 1) / tileDataNum;
        smallTailDataNum = inputLengthAlgin512 - (coreNum - 1) * tileDataNum;
        smallCoreDataNum = 0;
        bigCoreDataNum = 0;
        bigTailDataNum = 0;
        finalSmallTileNum = 0;
        finalBigTileNum = 0;
        tailBlockNum = 0;
    }
    uint64_t maskTileDataNum = (tileDataNum + BITS_PER_BYTE - 1)/ BITS_PER_BYTE;
    maskTileDataNum = (maskTileDataNum + REPEAT_ALIGN - 1) / REPEAT_ALIGN * REPEAT_ALIGN;
    // 设置tiling数据
    tiling->smallCoreDataNum = smallCoreDataNum;
    tiling->bigCoreDataNum = bigCoreDataNum;
    tiling->finalBigTileNum = finalBigTileNum;
    tiling->finalSmallTileNum = finalSmallTileNum;
    tiling->tileDataNum = tileDataNum;
    tiling->smallTailDataNum = smallTailDataNum;
    tiling->bigTailDataNum = bigTailDataNum;
    tiling->tailBlockNum = tailBlockNum;
    tiling->maskTileDataNum = maskTileDataNum;
    tiling->min = min;
    tiling->max = max;

    // 计算workspace大小
    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS, OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);
    context->SetBlockDim(coreNum);
    return ge::GRAPH_SUCCESS;
}

// tiling注册入口.
IMPL_OP_OPTILING(HardtanhGrad).Tiling(HardtanhGradTilingFunc).TilingParse<HardtanhGradCompileInfo>(TilingParseForHardtanhGrad);
} // namespace optiling
