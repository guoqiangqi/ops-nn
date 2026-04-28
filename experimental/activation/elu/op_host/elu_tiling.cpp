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
 * \file elu_tiling.cpp
 * \brief
 */

#include "log/log.h"
#include "util/math_util.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "../op_kernel/elu_tiling_data.h"
#include "../op_kernel/elu_tiling_key.h"

namespace optiling {

const uint32_t BLOCK_SIZE = 256;
const uint32_t BUFFER_NUM = 2;
static const gert::Shape g_vec_1_shape = {1};

struct EluCompileInfo {};

inline const gert::Shape &EnsureNotScalar(const gert::Shape &in_shape) {
  if (in_shape.IsScalar()) {
    return g_vec_1_shape;
  }
  return in_shape;
}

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

ge::graphStatus GetShapeAttrsInfo(gert::TilingContext* context, int64_t& totalIdx, ge::DataType& dataType)
{
    // 获取输入x的shape信息
    auto inputX = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputX);
    
    // 如果输入shape是标量，转换为{1}，否则保持原shape不变
    auto inputShapeX = EnsureNotScalar(inputX->GetStorageShape());
    
    
    // 获取输出y的shape信息
    auto outY = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, outY);
    auto outShapeY = EnsureNotScalar(outY->GetStorageShape());

    // shape校验
    OP_CHECK_IF(
        inputShapeX.GetDimNum() != outShapeY.GetDimNum(),
        OP_LOGE(
            context, "Elu: inputx,outputy shape dim = %zu, %zu, should be equal",
            inputShapeX.GetDimNum(), outShapeY.GetDimNum()),
        return ge::GRAPH_FAILED);

    // 获取shape的维度值
    totalIdx = inputShapeX.GetShapeSize();
    
    // 数据类型校验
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
    // 获取工作空间大小数组
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}


// tiling 分发入口
static ge::graphStatus EluTilingFunc(gert::TilingContext* context)
{
    // 1、获取平台运行时信息
    uint64_t ubSize;
    int64_t coreNum;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS, 
        OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);
    
    // 2、获取shape、属性信息
    int64_t inputDataNum;
    ge::DataType dataType;

    OP_CHECK_IF(
        GetShapeAttrsInfo(context, inputDataNum, dataType) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetShapeAttrsInfo error"), 
        return ge::GRAPH_FAILED);
    
    // 3、获取WorkspaceSize信息
    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    // 4、设置tiling信息
    EluTilingData* tiling = context->GetTilingData<EluTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    
    // 初始化tiling数据为0
    OP_CHECK_IF(
        memset_s(tiling, sizeof(EluTilingData), 0, sizeof(EluTilingData)) != EOK,
        OP_LOGE(context, "set tiling data error"), 
        return ge::GRAPH_FAILED);

    const float alpha = *(context->GetAttrs()->GetFloat(0));
    const float scale = *(context->GetAttrs()->GetFloat(1));
    const float inputScale = *(context->GetAttrs()->GetFloat(2));

    int64_t dataTypeLength = (dataType == ge::DT_FLOAT) ? 4 : 2;

    int64_t inputLength = inputDataNum * dataTypeLength;

    int64_t ubPartNum = (dataTypeLength == 4) ? 6 : 11;

    int64_t coreProcessBlockNum = ubSize / (ubPartNum * BLOCK_SIZE);
    int64_t coreProcessDataNum = (coreProcessBlockNum * BLOCK_SIZE) / dataTypeLength;

    int64_t inputLengthAlign256 = (((inputLength + BLOCK_SIZE - 1) / BLOCK_SIZE) * BLOCK_SIZE);

    coreNum = (coreNum <  inputLengthAlign256 / BLOCK_SIZE) ? coreNum : inputLengthAlign256 / BLOCK_SIZE;
    coreNum = (coreNum >= 1) ? coreNum : 1;

    int64_t everyCoreInputBlockNum = inputLengthAlign256 / BLOCK_SIZE / coreNum;
    int64_t tailBlockNum = (inputLengthAlign256 / BLOCK_SIZE) % coreNum;

    int64_t smallCoreDataNum = everyCoreInputBlockNum * BLOCK_SIZE / dataTypeLength;
    int64_t smallCoreTileNum = smallCoreDataNum / coreProcessDataNum;
    smallCoreTileNum = (everyCoreInputBlockNum % coreProcessBlockNum) == 0 ? smallCoreTileNum : smallCoreTileNum + 1;

    int64_t smallCoreTailDataNum = smallCoreDataNum - coreProcessDataNum * (smallCoreTileNum-1);
    smallCoreTailDataNum = smallCoreTailDataNum == 0 ? coreProcessDataNum : smallCoreTailDataNum;
    
    int64_t bigCoreDataNum = 0;
    int64_t bigCoreTileNum = 0;
    int64_t bigCoreTailDataNum = 0;
    if(0 != tailBlockNum)
    {
        everyCoreInputBlockNum += 1;
        bigCoreDataNum = everyCoreInputBlockNum * BLOCK_SIZE / dataTypeLength;
        bigCoreTileNum = bigCoreDataNum / coreProcessDataNum;
        bigCoreTileNum = (everyCoreInputBlockNum % coreProcessBlockNum) == 0 ? bigCoreTileNum : bigCoreTileNum + 1;
        bigCoreTailDataNum = bigCoreDataNum - coreProcessDataNum * (bigCoreTileNum-1);
        bigCoreTailDataNum = bigCoreTailDataNum == 0 ? coreProcessDataNum : bigCoreTailDataNum;
    }

    context->SetBlockDim(coreNum);

    tiling->coreProcessDataNum = coreProcessDataNum;
    tiling->tailBlockNum = tailBlockNum;
    tiling->smallCoreDataNum = smallCoreDataNum;
    tiling->smallCoreTileNum = smallCoreTileNum;
    tiling->smallCoreTailDataNum = smallCoreTailDataNum;
    tiling->bigCoreDataNum = bigCoreDataNum;
    tiling->bigCoreTileNum = bigCoreTileNum;
    tiling->bigCoreTailDataNum = bigCoreTailDataNum;

    tiling->alpha = alpha;
    tiling->scale = scale;
    tiling->inputScale = inputScale;

    printf("[elu.tiling EluTiling] alpha=%f, scale=%f, inputScale=%f\n", alpha, scale, inputScale);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForElu([[maybe_unused]] gert::TilingParseContext* context)
{   
    auto compileInfoPtr = context->GetCompiledInfo<EluCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfoPtr);
    return ge::GRAPH_SUCCESS;
}

// tiling注册入口.
IMPL_OP_OPTILING(Elu).Tiling(EluTilingFunc).TilingParse<EluCompileInfo>(TilingParseForElu);
} // namespace optiling
