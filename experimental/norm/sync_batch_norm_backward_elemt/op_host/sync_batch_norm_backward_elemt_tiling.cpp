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
 * \file sync_batch_norm_backward_elemt_tiling.cpp
 * \brief
 */

#include <iostream>
#include "log/log.h"
#include "util/math_util.h"
#include "util/platform_util.h"
#include "op_host/tiling_util.h"               //tiling_base<8.5.0>; op_host<9.0.0>
#include "op_host/tiling_templates_registry.h" //tiling_base<8.5.0>; op_host<9.0.0>
#include "tiling/platform/platform_ascendc.h"
#include "register/op_impl_registry.h"
#include "../op_kernel/sync_batch_norm_backward_elemt_tilingdata.h"
#include "../op_kernel/sync_batch_norm_backward_elemt_tiling_key.h"

// using namespace ge;
// using namespace std;
// using namespace AscendC;

namespace optiling {

// using namespace Ops::Math::OpTiling;

constexpr uint32_t GRAD_OUTPUT_INDEX = 0;
constexpr uint32_t SAVE_INPUT_INDEX = 1;
constexpr uint32_t MEAN_INDEX = 2;
constexpr uint32_t INVSTD_INDEX = 3;
constexpr uint32_t WEIGHT_INDEX = 4;
constexpr uint32_t MEAN_DY_INDEX = 5;
constexpr uint32_t MEAN_DY_XMU_INDEX = 6;
constexpr uint32_t GRAD_INPUT_INDEX = 0;
constexpr uint32_t BUFFER_NUM = 2;
constexpr uint32_t UB_ALIGN = 32;
constexpr uint32_t REPEAT_ALIGN = 256;
constexpr uint32_t GM_ALIGN = 512;
constexpr uint32_t RESERVED_UB_SIZE = 0; // 有些api需要预留ub空间
constexpr uint32_t MAX_TILEDATA = 2048;  // 最大可以到4864

struct SyncBatchNormBackwardElemtCompileInfo {};

static ge::graphStatus TilingParseForSyncBatchNormBackwardElemt([[maybe_unused]] gert::TilingParseContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// 获取平台信息如ubSize, coreNum
static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);
    // 获取ubsize coreNum
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    coreNum = ascendcPlatform.GetCoreNum();

    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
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

static ge::graphStatus CalcAndSetTilingData(uint64_t inputNum, uint32_t typeLength, int64_t realCoreNum,
                                            SyncBatchNormBackwardElemtTilingData* tiling, gert::TilingContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);

    uint64_t elemsPerGmBlock = (GM_ALIGN / typeLength);
    uint64_t inputLengthAlgin512 = (inputNum + elemsPerGmBlock - 1) / elemsPerGmBlock * elemsPerGmBlock;

    uint64_t max_tileDataNum = 0;

    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    ge::DataType t_Dtype = inputDesc->GetDataType();

    auto input1Desc = context->GetInputDesc(2);
    OP_CHECK_NULL_WITH_CONTEXT(context, input1Desc);
    ge::DataType t1_Dtype = input1Desc->GetDataType();

    // t_Dtype = context->GetInputDesc(0)->GetDataType();
    // t1_Dtype = context->GetInputDesc(2)->GetDataType();

    if (t_Dtype == ge::DT_FLOAT16 && t1_Dtype == ge::DT_FLOAT16) {
        // float16 + float16
        max_tileDataNum = 6144;
    } else if (t_Dtype == ge::DT_BF16 && t1_Dtype == ge::DT_BF16) {
        // bf16 + bf16
        max_tileDataNum = 3072;
    } else if (t_Dtype == ge::DT_FLOAT16 && t1_Dtype == ge::DT_FLOAT) {
        // float16 + float
        max_tileDataNum = 3072;
    } else {
        // float + float
        max_tileDataNum = 3072;
    }
    uint64_t tileDataNum = max_tileDataNum;
    std::cout << "max_tileDataNum: " << max_tileDataNum << std::endl;
    // 要不要二次均衡下负载。

    int64_t needCoreNum = (inputLengthAlgin512 + tileDataNum * BUFFER_NUM - 1) / (tileDataNum * BUFFER_NUM);
    int64_t coreNum = ((realCoreNum) < needCoreNum) ? realCoreNum : needCoreNum;
    uint64_t needCoreDataNum = ((inputLengthAlgin512 + coreNum - 1) / coreNum);
    // 如果所需要的aicore数量少于1/4的核心数，将核心数*2
    if ((coreNum < realCoreNum / 4) && (needCoreDataNum > max_tileDataNum / 4)) {
        coreNum = coreNum * 2;
        needCoreDataNum = ((inputLengthAlgin512 + coreNum - 1) / coreNum);
    }
    uint32_t bufferNum = BUFFER_NUM;
    uint32_t usedDb = 1;
    if (needCoreDataNum < (max_tileDataNum / 2)) {
        bufferNum = 1;
        usedDb = 0;
    }

    uint64_t needTileDataNum = (needCoreDataNum + bufferNum - 1) / bufferNum;
    needTileDataNum = (needTileDataNum + elemsPerGmBlock - 1) / elemsPerGmBlock * elemsPerGmBlock;
    tileDataNum = (tileDataNum < needTileDataNum) ? tileDataNum : needTileDataNum;
    uint64_t everyCoreInputBlockNum = inputLengthAlgin512 / elemsPerGmBlock / coreNum;
    uint64_t tailBlockNum = (inputLengthAlgin512 / elemsPerGmBlock) % coreNum;
    uint64_t smallCoreDataNum = everyCoreInputBlockNum * elemsPerGmBlock;
    uint64_t finalSmallTileNum = (smallCoreDataNum + tileDataNum - 1) / tileDataNum;
    uint64_t smallTailDataNum = smallCoreDataNum - (finalSmallTileNum - 1) * tileDataNum;
    uint64_t bigCoreDataNum = smallCoreDataNum + elemsPerGmBlock;
    uint64_t finalBigTileNum = (bigCoreDataNum + tileDataNum - 1) / tileDataNum;
    uint64_t bigTailDataNum = bigCoreDataNum - (finalBigTileNum - 1) * tileDataNum;

    // 计算最后一个包的处理参数
    // 最后一个包的实际大小。
    uint64_t realLastPackLenth = smallTailDataNum - (inputLengthAlgin512 - inputNum);

    uint64_t elemsPerRepeat = (REPEAT_ALIGN / typeLength);
    uint32_t lastCalcLength = (realLastPackLenth + elemsPerRepeat - 1) / elemsPerRepeat * elemsPerRepeat;

    uint64_t elemsPerUbBlock = (UB_ALIGN / typeLength);
    uint32_t lastCopyLength = (realLastPackLenth + elemsPerUbBlock - 1) / elemsPerUbBlock * elemsPerUbBlock;

    uint32_t rightPaddingElemNums = lastCopyLength - realLastPackLenth;

    // 填充tiling数据结构
    tiling->smallCoreDataNum = smallCoreDataNum;
    tiling->bigCoreDataNum = bigCoreDataNum;
    tiling->finalBigTileNum = finalBigTileNum;
    tiling->finalSmallTileNum = finalSmallTileNum;
    tiling->tileDataNum = tileDataNum;
    tiling->smallTailDataNum = smallTailDataNum;
    tiling->bigTailDataNum = bigTailDataNum;
    tiling->tailBlockNum = tailBlockNum;
    tiling->usedDb = usedDb;
    // tiling->lastCopyLength = lastCopyLength;
    // tiling->rightPaddingElemNums = rightPaddingElemNums;
    // tiling->lastCalcLength = lastCalcLength;

    std::cout << "inputNum: " << inputNum << std::endl;
    std::cout << "typeLength: " << typeLength << std::endl;
    std::cout << "realCoreNum: " << realCoreNum << std::endl;

    std::cout << "coreNum: " << coreNum << std::endl;
    std::cout << "bufferNum: " << bufferNum << std::endl;
    std::cout << "usedDb: " << usedDb << std::endl;

    std::cout << "smallCoreDataNum: " << smallCoreDataNum << std::endl;
    std::cout << "bigCoreDataNum: " << bigCoreDataNum << std::endl;
    std::cout << "finalBigTileNum: " << finalBigTileNum << std::endl;
    std::cout << "finalSmallTileNum: " << finalSmallTileNum << std::endl;
    std::cout << "tileDataNum: " << tileDataNum << std::endl;
    std::cout << "smallTailDataNum: " << smallTailDataNum << std::endl;
    std::cout << "bigTailDataNum: " << bigTailDataNum << std::endl;
    std::cout << "tailBlockNum: " << tailBlockNum << std::endl;

    std::cout << "realLastPackLenth: " << realLastPackLenth << std::endl;
    std::cout << "lastCopyLength: " << tailBlockNum << std::endl;
    std::cout << "rightPaddingElemNums: " << tailBlockNum << std::endl;
    std::cout << "lastCalcLength: " << tailBlockNum << std::endl;

    context->SetBlockDim(coreNum);
    return ge::GRAPH_SUCCESS;
}

// tiling 分发入口
static ge::graphStatus TilingForSyncBatchNormBackwardElemt(gert::TilingContext* context)
{
    // 1、获取平台运行信息
    uint64_t ubSize;
    int64_t realCoreNum;
    ge::graphStatus ret = GetPlatformInfo(context, ubSize, realCoreNum);
    OP_CHECK_IF(ret != ge::GRAPH_SUCCESS, OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);

    SyncBatchNormBackwardElemtTilingData* tiling = context->GetTilingData<SyncBatchNormBackwardElemtTilingData>();
    uint64_t inputNum;
    inputNum = context->GetInputShape(0)->GetStorageShape().GetShapeSize();
    uint32_t typeLength = 0;
    ge::TypeUtils::GetDataTypeLength(context->GetInputDesc(0)->GetDataType(), typeLength);

    std::cout << "ubSize: " << ubSize << std::endl;
    std::cout << "realCoreNum: " << realCoreNum << std::endl;

    auto xInput = context->GetInputShape(GRAD_OUTPUT_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, xInput);
    auto meanInput = context->GetInputShape(MEAN_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, meanInput);
    auto investdInput = context->GetInputShape(INVSTD_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, investdInput);
    auto weightInput = context->GetInputShape(WEIGHT_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, weightInput);
    auto meandyInput = context->GetInputShape(MEAN_DY_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, meandyInput);
    auto meandyxmuInput = context->GetInputShape(MEAN_DY_XMU_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, meandyxmuInput);

    const gert::Shape& xInputShape = xInput->GetStorageShape();
    const gert::Shape& meanInputShape = meanInput->GetStorageShape();
    const gert::Shape& investdInputShape = investdInput->GetStorageShape();
    const gert::Shape& weightInputShape = weightInput->GetStorageShape();
    const gert::Shape& meandyInputShape = meandyInput->GetStorageShape();
    const gert::Shape& meandyxmuInputShape = meandyxmuInput->GetStorageShape();

    std::cout << " xInputShape.GetDimNum(): " << xInputShape.GetDimNum() << std::endl;
    std::cout << " meanInputShape.GetDimNum(): " << meanInputShape.GetDimNum() << std::endl;
    std::cout << " investdInputShape.GetDimNum(): " << investdInputShape.GetDimNum() << std::endl;
    std::cout << " weightInputShape.GetDimNum(): " << weightInputShape.GetDimNum() << std::endl;
    std::cout << " meandyInputShape.GetDimNum(): " << meandyInputShape.GetDimNum() << std::endl;
    std::cout << " meandyxmuInputShape.GetDimNum(): " << meandyxmuInputShape.GetDimNum() << std::endl;

    CalcAndSetTilingData(inputNum, typeLength, realCoreNum, tiling, context);

    ret = GetWorkspaceSize(context);
    OP_CHECK_IF(ret != ge::GRAPH_SUCCESS, OP_LOGE(context, "GetWorkspaceSize error"), return ge::GRAPH_FAILED);

    uint64_t tilingKey = 0;
    tilingKey = GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_0);
    context->SetTilingKey(tilingKey);
    std::cout << "tilingKey: " << tilingKey << std::endl;
    return ge::GRAPH_SUCCESS;
}

// // ------------------------------------

// ge::graphStatus SyncBatchNormBackwardElemtTiling::SetTilingData()
// {
//     size_t* currentWorkspace = tilingContext->GetWorkspaceSizes(1);
//     OP_CHECK_IF(
//         currentWorkspace == nullptr,
//         OP_LOGE(tilingContext, "GetWorkspaceSizes failed"),
//         return ge::GRAPH_FAILED);

//     fe::PlatFormInfos *platformInfoPtr = tilingContext->GetPlatformInfo();
//     OP_CHECK_NULL_WITH_CONTEXT(tilingContext, platformInfoPtr);
//     auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
//     currentWorkspace[0] = ascendcPlatform.GetLibApiWorkSpaceSize();
//     tilingContext->SetTilingKey(SYNC_BATCH_NORM_BACKWARD_ELEMT_TILING_KEY_ELEMENTWISE);
//     tilingContext->SetBlockDim(tiling->baseTiling.blockNum);
//     return ge::GRAPH_SUCCESS;
// }

// ge::graphStatus SyncBatchNormBackwardElemtTiling::CalcInputDtype()
// {
//     auto gradOutputDesc = tilingContext->GetInputDesc(GRAD_OUTPUT_INDEX);
//     OP_CHECK_NULL_WITH_CONTEXT(tilingContext, gradOutputDesc);
//     this->gradOutputDtype = gradOutputDesc->GetDataType();
//     OP_CHECK_IF(
//         this->gradOutputDtype != ge::DT_FLOAT16 && this->gradOutputDtype != ge::DT_BF16 &&
//             this->gradOutputDtype != ge::DT_FLOAT,
//         OP_LOGE(
//             tilingContext->GetNodeName(), "input grad dtype[%s] not support",
//             ge::TypeUtils::DataTypeToSerialString(this->gradOutputDtype).c_str()),
//         return ge::GRAPH_FAILED);

//     auto saveInputDesc = tilingContext->GetInputDesc(SAVE_INPUT_INDEX);
//     OP_CHECK_NULL_WITH_CONTEXT(tilingContext, saveInputDesc);
//     this->saveInputDtype = saveInputDesc->GetDataType();

//     auto meanDesc = tilingContext->GetInputDesc(MEAN_INDEX);
//     OP_CHECK_NULL_WITH_CONTEXT(tilingContext, meanDesc);
//     this->meanDtype = meanDesc->GetDataType();

//     auto invstdDesc = tilingContext->GetInputDesc(INVSTD_INDEX);
//     OP_CHECK_NULL_WITH_CONTEXT(tilingContext, invstdDesc);
//     this->invstdDtype = invstdDesc->GetDataType();

//     auto weightDesc = tilingContext->GetInputDesc(WEIGHT_INDEX);
//     OP_CHECK_NULL_WITH_CONTEXT(tilingContext, weightDesc);
//     this->weightDtype = weightDesc->GetDataType();

//     auto meanDyDesc = tilingContext->GetInputDesc(MEAN_DY_INDEX);
//     OP_CHECK_NULL_WITH_CONTEXT(tilingContext, meanDyDesc);
//     this->meanDyDtype = meanDyDesc->GetDataType();

//     auto meanDyXmuDesc = tilingContext->GetInputDesc(MEAN_DY_XMU_INDEX);
//     OP_CHECK_NULL_WITH_CONTEXT(tilingContext, meanDyXmuDesc);
//     this->meanDyXmuDtype = meanDyXmuDesc->GetDataType();

//     if (this->gradOutputDtype == ge::DT_FLOAT16 && this->meanDtype == ge::DT_FLOAT) {
//         OP_CHECK_IF(
//             this->gradOutputDtype != this->saveInputDtype || this->meanDtype != this->invstdDtype ||
//                 this->meanDtype != this->weightDtype || this->meanDtype != this->meanDyDtype ||
//                 this->meanDtype != this->meanDyXmuDtype,
//             OP_LOGE(tilingContext, "when need transform dtype, input dtype is diff, check failed"),
//             return ge::GRAPH_FAILED);
//     } else {
//         OP_CHECK_IF(
//             this->gradOutputDtype != this->saveInputDtype || this->gradOutputDtype != this->meanDtype ||
//                 this->gradOutputDtype != this->invstdDtype || this->gradOutputDtype != this->weightDtype ||
//                 this->gradOutputDtype != this->meanDyDtype || this->gradOutputDtype != this->meanDyXmuDtype,
//             OP_LOGE(tilingContext, "input dtype is diff, check failed"), return ge::GRAPH_FAILED);
//     }

//     return ge::GRAPH_SUCCESS;
// }

// ge::graphStatus SyncBatchNormBackwardElemtTiling::CalcOutputDtype()
// {
//     auto outputDesc = tilingContext->GetOutputDesc(GRAD_INPUT_INDEX);
//     OP_CHECK_NULL_WITH_CONTEXT(tilingContext, outputDesc);
//     this->outputDtype = outputDesc->GetDataType();

//     OP_CHECK_IF(
//         this->gradOutputDtype != this->outputDtype,
//         OP_LOGE(tilingContext, "input dtype[%s] and output dtype[%s] is diff, check failed",
//             ge::TypeUtils::DataTypeToSerialString(this->gradOutputDtype).c_str(),
//             ge::TypeUtils::DataTypeToSerialString(this->outputDtype).c_str()),
//         return ge::GRAPH_FAILED);
//     return ge::GRAPH_SUCCESS;
// }

// ge::graphStatus SyncBatchNormBackwardElemtTiling::RunTiling()
// {
//     ElewiseBaseTiling elewiseBaseTiling(tilingContext);
//     OP_CHECK_IF(
//         CalcInputDtype() == ge::GRAPH_FAILED, OP_LOGE(tilingContext, "check input dtype failed"),
//         return ge::GRAPH_FAILED);

//     OP_CHECK_IF(
//         CalcOutputDtype() == ge::GRAPH_FAILED, OP_LOGE(tilingContext, "check output dtype failed"),
//         return ge::GRAPH_FAILED);

//     tiling = tilingContext->GetTilingData<SyncBatchNormBackwardElemtTilingData>();
//     OP_CHECK_NULL_WITH_CONTEXT(tilingContext, tiling);
//     ge::graphStatus res = ge::GRAPH_FAILED;
//     if (this->outputDtype == ge::DT_FLOAT16) {
//         if (this->meanDtype == DT_FLOAT) {
//             res = elewiseBaseTiling.DoTiling<SyncBatchNormBackwardElemtDag<half, float>::OpDag>(
//                 tiling->baseTiling);
//         } else {
//             res = elewiseBaseTiling.DoTiling<SyncBatchNormBackwardElemtDag<half, half>::OpDag>(tiling->baseTiling);
//         }
//     } else if (this->outputDtype == ge::DT_FLOAT) {
//         res = elewiseBaseTiling.DoTiling<SyncBatchNormBackwardElemtDag<float, float>::OpDag>(tiling->baseTiling);
//     } else if (this->outputDtype == ge::DT_BF16) {
//         res = elewiseBaseTiling.DoTiling<SyncBatchNormBackwardElemtDag<bfloat16_t,
//         bfloat16_t>::OpDag>(tiling->baseTiling);
//     } else {
//         OP_LOGE(tilingContext, "Data type check failed. Input grad dtype[%s] not support",
//             ge::TypeUtils::DataTypeToSerialString(this->gradOutputDtype).c_str());
//         return ge::GRAPH_FAILED;
//     }

//     OP_CHECK_IF(
//         res == ge::GRAPH_FAILED, OP_LOGE(tilingContext, "DoTiling failed"),
//         return ge::GRAPH_FAILED);

//     ge::graphStatus result = SetTilingData();
//     return result;
// }

// static ge::graphStatus TilingForSyncBatchNormBackwardElemt(gert::TilingContext* context)
// {
//     OP_LOGD("SyncBatchNormBackwardElemt", "Enter TilingForSyncBatchNormBackwardElemt");
//     OP_CHECK_IF(
//         context == nullptr, OP_LOGE(context, "Tiling context is null"), return ge::GRAPH_FAILED);

//     auto compileInfo = reinterpret_cast<const ElewiseCompileInfo*>(context->GetCompileInfo());
//     OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
//     SyncBatchNormBackwardElemtTiling tiling(context);
//     return tiling.RunTiling();
// }
// // ------------------------------------

ge::graphStatus TilingPrepareForSyncBatchNormBackwardElemt([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(SyncBatchNormBackwardElemt)
    .Tiling(TilingForSyncBatchNormBackwardElemt)
    .TilingParse<SyncBatchNormBackwardElemtCompileInfo>(TilingPrepareForSyncBatchNormBackwardElemt);
} // namespace optiling
