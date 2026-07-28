/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "register/op_impl_registry.h"
#include "log/log.h"
#include "util/math_util.h"
#include "util/platform_util.h"
#include <graph/utils/type_utils.h>
#include "tiling/platform/platform_ascendc.h"
#include "../op_kernel/sigmoid_custom_tiling_data.h"
#include "../op_kernel/sigmoid_custom_tiling_key.h"

namespace optiling {

struct SigmoidCustomCompileInfo {};

ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t coreNum = ascendcPlatform.GetCoreNum();

    uint32_t totalLength = context->GetInputShape(0)->GetStorageShape().GetShapeSize();
    ge::DataType dataType = context->GetInputDesc(0)->GetDataType();

    ge::DataType computeType = dataType;
    if (dataType == ge::DT_INT8 || dataType == ge::DT_UINT8) {
        computeType = ge::DT_FLOAT;
    }

    uint32_t typeLength = 0;
    ge::TypeUtils::GetDataTypeLength(computeType, typeLength);
    uint32_t inputLength = totalLength * typeLength;
    const uint32_t BLOCK_SIZE = 32;

    uint32_t inputLengthAlign32 = (((inputLength + BLOCK_SIZE - 1) / BLOCK_SIZE) * BLOCK_SIZE);
    uint32_t inputBlockNum = std::max(inputLengthAlign32 / BLOCK_SIZE, 1U);

    uint32_t blockDim = std::min(coreNum, inputBlockNum);
    blockDim = std::max(blockDim, static_cast<uint32_t>(1));
    context->SetBlockDim(blockDim);

    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    const uint32_t BUFFER_NUM = 2;
    const uint32_t ubDataNumber = 2;
    uint32_t tileBlockNum = (ubSize / BLOCK_SIZE / BUFFER_NUM) / ubDataNumber;
    uint32_t tileDataNum = (tileBlockNum * BLOCK_SIZE) / typeLength;

    uint32_t everyCoreInputBlockNumBase = inputBlockNum / blockDim;
    uint32_t tailBlockNum = inputBlockNum % blockDim;

    uint32_t smallCoreDataNum = everyCoreInputBlockNumBase * BLOCK_SIZE / typeLength;
    uint32_t smallTileNum = everyCoreInputBlockNumBase / tileBlockNum;
    uint32_t finalSmallTileNum = (everyCoreInputBlockNumBase % tileBlockNum) == 0
                                      ? smallTileNum
                                      : smallTileNum + 1;
    uint32_t smallTailDataNum = smallCoreDataNum - tileDataNum * smallTileNum;
    smallTailDataNum = smallTailDataNum == 0 ? tileDataNum : smallTailDataNum;

    uint32_t bigCoreInputBlockNum = everyCoreInputBlockNumBase + 1;
    uint32_t bigCoreDataNum = bigCoreInputBlockNum * BLOCK_SIZE / typeLength;
    uint32_t bigTileNum = bigCoreInputBlockNum / tileBlockNum;
    uint32_t finalBigTileNum = (bigCoreInputBlockNum % tileBlockNum) == 0
                                    ? bigTileNum
                                    : bigTileNum + 1;
    uint32_t bigTailDataNum = bigCoreDataNum - tileDataNum * bigTileNum;
    bigTailDataNum = bigTailDataNum == 0 ? tileDataNum : bigTailDataNum;

    SigmoidCustomTilingData* tiling = context->GetTilingData<SigmoidCustomTilingData>();
    tiling->totalLength = totalLength;
    tiling->tileLength = tileDataNum;
    tiling->smallCoreDataNum = smallCoreDataNum;
    tiling->bigCoreDataNum = bigCoreDataNum;
    tiling->finalSmallTileNum = finalSmallTileNum;
    tiling->finalBigTileNum = finalBigTileNum;
    tiling->smallTailDataNum = smallTailDataNum;
    tiling->bigTailDataNum = bigTailDataNum;
    tiling->tailBlockNum = tailBlockNum;
    tiling->blockDim = blockDim;

    uint64_t tilingKey = 0;
    if (computeType == ge::DT_FLOAT) {
        tilingKey = GET_TPL_TILING_KEY(SIGMOID_CUSTOM_SCH_MODE_FP32);
    } else if (computeType == ge::DT_FLOAT16) {
        tilingKey = GET_TPL_TILING_KEY(SIGMOID_CUSTOM_SCH_MODE_FP16);
    } else if (computeType == ge::DT_BF16) {
        tilingKey = GET_TPL_TILING_KEY(SIGMOID_CUSTOM_SCH_MODE_BF16);
    } else {
        OP_LOGE(context, "SigmoidCustom: unsupported data type");
        return ge::GRAPH_FAILED;
    }
    context->SetTilingKey(tilingKey);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForSigmoidCustom([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(SigmoidCustom).Tiling(TilingFunc).TilingParse<SigmoidCustomCompileInfo>(TilingParseForSigmoidCustom);
} // namespace optiling
