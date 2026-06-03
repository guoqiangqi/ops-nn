/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2026 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Shi Xiangyang <@shi-xiangyang225>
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
 * \file re_lu_grad_tiling.cpp
 * \brief ReLUGrad算子的tiling(分块)策略实现，支持多核切分和多数据类型
 */

#include "log/log.h"
#include "util/math_util.h"
#include "op_host/util/platform_util.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "../op_kernel/re_lu_grad_tiling_data.h"
#include "../op_kernel/re_lu_grad_tiling_key.h"

namespace optiling {

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr uint32_t BUFFER_NUM = 2;
constexpr uint32_t BLOCK_SIZE = 256;//api需要
// 3 TQue (x, y, z) + 1 TBuf (selector) = 4 UB数据项
constexpr uint32_t UB_DATA_NUMBER = 4;
// Select模式需要预留8KB UB临时空间
constexpr uint32_t SELECT_RESERVED_UB = 8 * 1024;

static const gert::Shape g_vec_1_shape = {1};

struct ReLUGradCompileInfo {
};

inline const gert::Shape &EnsureNotScalar(const gert::Shape &in_shape) {
  if (in_shape.IsScalar()) {
    return g_vec_1_shape;
  }
  return in_shape;
}

static int64_t GetTypeSize(ge::DataType dtype) {
    if (dtype == ge::DT_FLOAT16 || dtype == ge::DT_BF16) {
        return 2;
    }
    return 4;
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

ge::graphStatus GetShapeAttrsInfo(gert::TilingContext* context, int64_t& totalIdx, ge::DataType& dataType)
{
    auto inputX = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputX);
    auto inputShapeX = EnsureNotScalar(inputX->GetStorageShape());

    auto inputY = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputY);
    (void)EnsureNotScalar(inputY->GetStorageShape());

    auto outZ = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, outZ);
    (void)EnsureNotScalar(outZ->GetStorageShape());

    totalIdx = inputShapeX.GetShapeSize();

    const std::set<ge::DataType> supportedDtype = {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16};
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    dataType = inputDesc->GetDataType();

    if (supportedDtype.count(dataType) == 0) {
        OP_LOGE(context, "invalid dtype");
        return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ReLUGradTilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize;
    int64_t coreNum;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);

    int64_t totalIdx;
    ge::DataType dataType;

    OP_CHECK_IF(
        GetShapeAttrsInfo(context, totalIdx, dataType) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetShapeAttrsInfo error"),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    ReLUGradTilingData* tiling = context->GetTilingData<ReLUGradTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    OP_CHECK_IF(
        memset_s(tiling, sizeof(ReLUGradTilingData), 0, sizeof(ReLUGradTilingData)) != EOK,
        OP_LOGE(context, "set tiling data error"),
        return ge::GRAPH_FAILED);

    // 总数据量
    int64_t totalLength = totalIdx;
    tiling->totalLength = static_cast<uint64_t>(totalLength);

    // 根据数据类型获取元素字节大小
    int64_t typeSize = GetTypeSize(dataType);

    // ReLUGrad特有的UB分块计算（CompareScalar/Select需要BLOCK_SIZE=256对齐）
    int64_t availableUbSize = static_cast<int64_t>(ubSize > SELECT_RESERVED_UB ? ubSize - SELECT_RESERVED_UB : ubSize);
    // bf16: 3 TQue + 1 sel + 3 float cast = 7; half/float: 3 TQue + 1 TBuf = 4
    uint32_t ubDataNumber = (dataType == ge::DT_BF16) ? 7 : UB_DATA_NUMBER;
    int64_t tileBlockNum = (availableUbSize / BLOCK_SIZE / BUFFER_NUM) / ubDataNumber;
    int64_t ubPartDataNum = (tileBlockNum * BLOCK_SIZE) / typeSize;
    // 确保至少处理一个元素
    if (ubPartDataNum == 0) {
        ubPartDataNum = 1;
    }
    tiling->ubPartDataNum = static_cast<uint64_t>(ubPartDataNum);

    // 按数据量合理分配核数，确保每核数据量不少于 ubPartDataNum
    int64_t maxUsefulCores = (totalLength + ubPartDataNum - 1) / ubPartDataNum;
    if (maxUsefulCores == 0) maxUsefulCores = 1;
    int64_t usedCoreNum = std::min(static_cast<int64_t>(coreNum), maxUsefulCores);
    int64_t bigCoreDataNum;
    int64_t smallCoreDataNum;
    int64_t tailBlockNum;

    if (usedCoreNum == 1) {
        bigCoreDataNum = totalLength;
        smallCoreDataNum = totalLength;
        tailBlockNum = 0;
    } else if (totalLength <= usedCoreNum * ubPartDataNum) {
        bigCoreDataNum = 0;
        tailBlockNum = 0;
        smallCoreDataNum = Ops::Base::CeilDiv(totalLength, usedCoreNum);
        usedCoreNum = Ops::Base::CeilDiv(totalLength, smallCoreDataNum);
    } else {
        bigCoreDataNum = ubPartDataNum;
        int64_t remainAfterBig = totalLength - bigCoreDataNum * usedCoreNum;
        if (remainAfterBig > 0 && remainAfterBig <= usedCoreNum) {
            tailBlockNum = remainAfterBig;
            smallCoreDataNum = bigCoreDataNum + 1;
        } else {
            tailBlockNum = 0;
            smallCoreDataNum = bigCoreDataNum;
        }
    }

    tiling->bigCoreDataNum = static_cast<uint64_t>(bigCoreDataNum);
    tiling->smallCoreDataNum = static_cast<uint64_t>(smallCoreDataNum);
    tiling->tailBlockNum = static_cast<uint64_t>(tailBlockNum);

    // 计算循环次数和尾数据量
    tiling->bigCoreLoopNum = (bigCoreDataNum > 0) ? static_cast<uint64_t>(Ops::Base::CeilDiv(bigCoreDataNum, ubPartDataNum)) : 0;
    tiling->bigCoreTailDataNum = (bigCoreDataNum > 0) ? static_cast<uint64_t>(bigCoreDataNum - (static_cast<int64_t>(tiling->bigCoreLoopNum) - 1) * ubPartDataNum) : 0;
    tiling->smallCoreLoopNum = static_cast<uint64_t>(Ops::Base::CeilDiv(smallCoreDataNum, ubPartDataNum));
    tiling->smallCoreTailDataNum = static_cast<uint64_t>(smallCoreDataNum - (static_cast<int64_t>(tiling->smallCoreLoopNum) - 1) * ubPartDataNum);

    context->SetBlockDim(2);

    uint64_t tilingKey = 0;
    if (dataType == ge::DT_FLOAT) {
        tilingKey = GET_TPL_TILING_KEY(RE_LU_GRAD_TPL_SCH_MODE_FLOAT);
        context->SetTilingKey(tilingKey);
    } else if (dataType == ge::DT_FLOAT16) {
        tilingKey = GET_TPL_TILING_KEY(RE_LU_GRAD_TPL_SCH_MODE_FLOAT16);
        context->SetTilingKey(tilingKey);
    } else if (dataType == ge::DT_BF16) {
        tilingKey = GET_TPL_TILING_KEY(RE_LU_GRAD_TPL_SCH_MODE_BF16);
        context->SetTilingKey(tilingKey);
    } else {
        OP_LOGE(context, "get dtype error");
        return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForReLUGrad([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(ReLUGrad).Tiling(ReLUGradTilingFunc).TilingParse<ReLUGradCompileInfo>(TilingParseForReLUGrad);
} // namespace optiling
