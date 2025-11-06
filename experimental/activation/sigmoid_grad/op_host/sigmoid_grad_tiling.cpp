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
 * \file sigmoid_grad_tiling.cpp
 * \brief
 */

#include "sigmoid_grad_tiling.h"
#include <vector>
#include <iostream>
#include "register/op_impl_registry.h"
#include "util/math_util.h"
#include "log/log.h"
#include "tiling/platform/platform_ascendc.h"
#include "platform/platform_infos_def.h"
#include "experimental/activation/sigmoid_grad/op_kernel/sigmoid_grad_tiling_data.h"
#include "experimental/activation/sigmoid_grad/op_kernel/sigmoid_grad_tiling_key.h"

namespace optiling {

constexpr int64_t MAX_ELEMENT_NUM_EACH_CORE = 8 * 1024;
constexpr int64_t SIZE_16 = 16;
constexpr int64_t LENGTH_1024 = 1024;

class SigmoidGradTiling
{
public:
    explicit SigmoidGradTiling(gert::TilingContext* context) : tilingContext(context) {};
    ge::graphStatus RunBigKernelTiling();

private:
    ge::DataType dataType = ge::DT_UNDEFINED;
    gert::TilingContext* tilingContext = nullptr;
    gert::Shape inputShape;
    SigmoidGradTilingData tilingData;
    int64_t inputShapeSize = 0;
    const int64_t workspaceSize_ = 0;  // kernel不需要额外workspace

    int64_t GetNeedCoreNum(const int64_t coreNumPlatform) const
    {
        int64_t needCoreNum = Ops::Base::CeilDiv(inputShapeSize, MAX_ELEMENT_NUM_EACH_CORE);
        if (needCoreNum == 0) {
            needCoreNum = 1;
        }
        if (needCoreNum >= coreNumPlatform) {
            return coreNumPlatform;
        } else {
            return needCoreNum;
        }
    }
};

ge::graphStatus SigmoidGradTiling::RunBigKernelTiling()
{
    // 获取输入矩阵 - grad_output
    auto gradOutputTensor = tilingContext->GetInputTensor(0);
    if (gradOutputTensor == nullptr) {
        OP_LOGE(tilingContext, "Failed to get grad_output tensor");
        return ge::GRAPH_FAILED;
    }

    // 获取输入矩阵 - output (sigmoid output)
    auto outputTensor = tilingContext->GetInputTensor(1);
    if (outputTensor == nullptr) {
        OP_LOGE(tilingContext, "Failed to get output tensor");
        return ge::GRAPH_FAILED;
    }

    // 获取数据类型
    auto inputDesc = tilingContext->GetInputDesc(0);
    if (inputDesc == nullptr) {
        OP_LOGE(tilingContext, "Failed to get input descriptor");
        return ge::GRAPH_FAILED;
    }
    dataType = inputDesc->GetDataType();

    // 设置tiling key
    uint64_t tilingKey = 0;
    if (dataType == ge::DT_FLOAT16) {
        tilingKey = SIGMOID_GRAD_TPL_SCH_MODE_FP16;
    } else if (dataType == ge::DT_FLOAT) {
        tilingKey = SIGMOID_GRAD_TPL_SCH_MODE_FP32;
    } else if (dataType == ge::DT_BF16) {
        tilingKey = SIGMOID_GRAD_TPL_SCH_MODE_BF16;
    } else {
        OP_LOGE(tilingContext, "Unsupported data type");
        return ge::GRAPH_FAILED;
    }
    tilingContext->SetTilingKey(tilingKey);

    // 获取输入的shape
    auto gradOutputShape = tilingContext->GetInputShape(0);
    if (gradOutputShape == nullptr) {
        OP_LOGE(tilingContext, "Failed to get grad_output shape");
        return ge::GRAPH_FAILED;
    }
    inputShape = gradOutputShape->GetOriginShape();
    inputShapeSize = inputShape.GetShapeSize();

    if (inputShapeSize == 0) {
        OP_LOGE(tilingContext, "Input shape size is 0");
        return ge::GRAPH_FAILED;
    }

    // 获取平台信息
    auto platformInfo = platform_ascendc::PlatformAscendC(tilingContext->GetPlatformInfo());
    uint64_t needCoreNum = GetNeedCoreNum(platformInfo.GetCoreNumAiv());

    // 设置workspace
    size_t* currentWorkspace = tilingContext->GetWorkspaceSizes(1);
    if (currentWorkspace == nullptr) {
        OP_LOGE(tilingContext, "Failed to get workspace sizes");
        return ge::GRAPH_FAILED;
    }
    currentWorkspace[0] = workspaceSize_;

    // 设置tiling data
    tilingData.set_elementNum(inputShapeSize);
    tilingData.set_needCoreNum(needCoreNum);

    // 保存tiling data
    tilingData.SaveToBuffer(
        tilingContext->GetRawTilingData()->GetData(), 
        tilingContext->GetRawTilingData()->GetCapacity());
    tilingContext->GetRawTilingData()->SetDataSize(tilingData.GetDataSize());

    // 设置block维度
    tilingContext->SetBlockDim(needCoreNum);

    OP_LOGD(tilingContext, "SigmoidGrad tiling success: elementNum=%ld, needCoreNum=%lu, tilingKey=%lu",
            inputShapeSize, needCoreNum, tilingKey);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingParse4SigmoidGrad([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Tiling4SigmoidGrad(gert::TilingContext* context)
{
    if (context == nullptr) {
        OP_LOGE("Tiling4SigmoidGrad", "Tiling context is nullptr");
        return ge::GRAPH_FAILED;
    }

    SigmoidGradTiling tilingObject(context);
    return tilingObject.RunBigKernelTiling();
}

IMPL_OP_OPTILING(SigmoidGrad)
    .Tiling(Tiling4SigmoidGrad)
    .TilingParse<SigmoidGradCompileInfo>(TilingParse4SigmoidGrad);

} // namespace optiling
