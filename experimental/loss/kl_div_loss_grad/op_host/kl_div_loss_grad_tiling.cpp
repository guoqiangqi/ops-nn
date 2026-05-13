/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file kl_div_loss_grad_tiling.cpp
 * \brief
 */

#include "log/log.h"
#include "util/math_util.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "../op_kernel/kl_div_loss_grad_tiling_data.h"
#include "../op_kernel/kl_div_loss_grad_tiling_key.h"

#include <iostream>

namespace optiling {

struct KlDivLossGradCompileInfo {};

constexpr uint32_t BLOCK_SIZE = 32;

enum Reduction {
    NONE,
    MEAN,
    SUM,
    BATCHMEAN,
};

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    // 获取平台信息指针
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);

    // 创建AscendC平台对象
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);

    // 获取AI Core数量
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);

    // 获取UB(统一缓冲区)大小
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GetShapeAttrsInfo(gert::TilingContext* context, int64_t& inputNum, int64_t& gradNum,
                                  ge::DataType& inputType, Reduction& reduction, bool& logTarget, int64_t& batchSize)
{
    // 获取输入grad的shape信息
    auto inputGrad = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputGrad);

    // 如果输入shape是标量，转换为{1}，否则保持原shape不变
    auto inputShapeGrad = Ops::NN::OpTiling::EnsureNotScalar(inputGrad->GetStorageShape());

    // 获取grad的大小
    gradNum = inputShapeGrad.GetShapeSize();

    // 获取输入input的shape信息
    auto inputInput = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputInput);

    // 如果输入shape是标量，转换为{1}，否则保持原shape不变
    auto inputShapeInput = Ops::NN::OpTiling::EnsureNotScalar(inputInput->GetStorageShape());

    // 获取shape的大小与batch大小(用于后续batchmean计算)
    inputNum = inputShapeInput.GetShapeSize();
    batchSize = inputShapeInput.GetDim(0);

    // 数据类型校验
    const std::set<ge::DataType> supportedDtype = {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16};
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    inputType = inputDesc->GetDataType();

    OP_CHECK_IF(
        supportedDtype.count(inputType) == 0,
        OP_LOGE(context, "KlDivLossGrad: invalid dtype, only support float, fp16 and bf16"),
        return ge::GRAPH_FAILED);

    // 获取属性信息
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);

    const char* reductionPtr = attrs->GetStr(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, reductionPtr);

    const bool* logTargetPtr = attrs->GetBool(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, logTargetPtr);
    logTarget = *logTargetPtr;

    // 解析reduction属性
    if (std::strcmp(reductionPtr, "none") == 0) {
        reduction = NONE;
    } else if (std::strcmp(reductionPtr, "mean") == 0) {
        reduction = MEAN;
    } else if (std::strcmp(reductionPtr, "sum") == 0) {
        reduction = SUM;
    } else if (std::strcmp(reductionPtr, "batchmean") == 0) {
        reduction = BATCHMEAN;
    } else {
        OP_LOGE(context, "KlDivLossGrad: invalid reduction type: %s", reductionPtr);
        return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    // 获取工作空间大小数组
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus KlDivLossGradTilingFunc(gert::TilingContext* context)
{
    // 1、获取平台运行时信息
    uint64_t ubSize;
    int64_t coreNum;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS, 
        OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);

    // 2、获取shape、属性信息
    int64_t inputNum;
    int64_t gradNum;
    int64_t batchSize;
    ge::DataType inputType;
    Reduction reduction;
    bool logTarget;

    OP_CHECK_IF(
        GetShapeAttrsInfo(context, inputNum, gradNum, inputType, reduction, logTarget, batchSize) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetShapeAttrsInfo error"), 
        return ge::GRAPH_FAILED);

    // 3、获取WorkspaceSize信息
    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    // 4、计算Tiling切分信息
    int64_t inputTypeLength = (inputType == ge::DT_FLOAT) ? 4 : 2;
    int64_t blockElemNum = BLOCK_SIZE / inputTypeLength;

    int64_t ubTileNum;
    if (gradNum != 1) {
        ubTileNum = (inputTypeLength == 2) ? 12 : 6;
    } else {
        ubTileNum = (inputTypeLength == 2) ? 8 : 4;
    }
    int64_t ubBlockNum = Ops::Base::FloorDiv(ubSize, static_cast<uint64_t>(BLOCK_SIZE));
    int64_t tileBlockNum = Ops::Base::FloorDiv(ubBlockNum, ubTileNum);
    OP_CHECK_IF(tileBlockNum == 0, OP_LOGE(context, "tileBlockNum is 0"), return ge::GRAPH_FAILED);

    int64_t tileDataNum = tileBlockNum * blockElemNum;

    int64_t inputBlockNum = Ops::Base::CeilDiv(inputNum, blockElemNum);

    // 核切分：优先使用更多的核并行计算
    int64_t maxCoreNum = Ops::Base::CeilDiv(inputBlockNum, tileBlockNum);
    int64_t usedCoreNum = std::max(std::min(coreNum, maxCoreNum), static_cast<int64_t>(1));

    int64_t smallCoreBlockNum = Ops::Base::FloorDiv(inputBlockNum, usedCoreNum);
    int64_t bigCoreNum = inputBlockNum % usedCoreNum;

    int64_t smallCoreDataNum = smallCoreBlockNum * blockElemNum;
    int64_t bigCoreDataNum = smallCoreDataNum + blockElemNum;

    // 计算系数
    float coff = 1.0f;
    if (reduction == BATCHMEAN) {
        OP_CHECK_IF(batchSize == 0, OP_LOGE(context, "batchSize is 0"), return ge::GRAPH_FAILED);
        coff = 1.0f / batchSize;
    } else if (reduction == MEAN) {
        OP_CHECK_IF(inputNum == 0, OP_LOGE(context, "inputNum is 0"), return ge::GRAPH_FAILED);
        coff = 1.0f / inputNum;
    }

    // 5、设置tiling信息
    KlDivLossGradTilingData* tiling = context->GetTilingData<KlDivLossGradTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    // 初始化tiling数据为0
    OP_CHECK_IF(
        memset_s(tiling, sizeof(KlDivLossGradTilingData), 0, sizeof(KlDivLossGradTilingData)) != EOK,
        OP_LOGE(context, "set tiling data error"), 
        return ge::GRAPH_FAILED);

    tiling->bigCoreDataNum = bigCoreDataNum;
    tiling->smallCoreDataNum = smallCoreDataNum;
    tiling->tileDataNum = tileDataNum;
    tiling->bigCoreNum = bigCoreNum;
    tiling->coff = coff;

    // 设置使用的AI Core数量
    context->SetBlockDim(usedCoreNum);

    // 根据属性设置tiling key
    uint64_t tilingKey = GET_TPL_TILING_KEY(logTarget, (gradNum == 1));
    context->SetTilingKey(tilingKey);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForKlDivLossGrad([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

// tiling注册入口.
IMPL_OP_OPTILING(KlDivLossGrad).Tiling(KlDivLossGradTilingFunc).TilingParse<KlDivLossGradCompileInfo>(TilingParseForKlDivLossGrad);
} // namespace optiling
