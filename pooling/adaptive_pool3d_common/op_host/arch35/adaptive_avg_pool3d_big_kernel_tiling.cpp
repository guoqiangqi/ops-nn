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
 * \file adaptive_avg_pool3d_tiling_big_kernel.cpp
 * \brief
 */

#include "adaptive_avg_pool3d_big_kernel_tiling.h"

namespace optiling {

static constexpr int64_t ADAPTIVE_AVG_POOL3D_BIG_KERNEL_THERSHOLD = 128;  // iscaptable
static constexpr int64_t BIG_KERNEL_B2_MAX_COUNT = 32640;                 // FloorAlign(max_int16, VRegSize/sizeof(int16_t) int16最大值对)向下对齐
static constexpr int64_t KERNEL_CALC_COUNT_THERSHOLD = 10000;
static constexpr int64_t BIG_KERNEL_TILING_KEY = 2000;
static constexpr int64_t UB_MAX_INDICES_USE_COUNT = 1024;
static constexpr int64_t BUFFER_NUM = 2;
static constexpr int64_t FLOAT16_BYTPES = 2;
static constexpr int64_t FLOAT32_BYTPES = 4;
static constexpr int64_t INT32_MAX_SUPPORT_VALUE = 2147483647UL;
static constexpr int64_t MULTI_NO_SPILT_COPY_FLAG = 1;

ge::graphStatus AdaptiveAvgPool3dBigKernelTiling::CheckOutputDtypeInfo()
{
    auto opNodeName = context_->GetNodeName();
    OP_LOGD(opNodeName, "CheckOutputDtypeInfo begin.");

    auto outputShape = context_->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, outputShape);
    auto outputDesc = context_->GetOutputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, outputDesc);
    auto outputDtype = outputDesc->GetDataType();
    OP_CHECK_IF((outputDtype != ge::DT_FLOAT && outputDtype != ge::DT_FLOAT16 && outputDtype != ge::DT_BF16),
        OP_LOGE(opNodeName, "output datatype only support only supports float, float16, bfloat16"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

bool AdaptiveAvgPool3dBigKernelTiling::IsCapable()
{
    // 按照搬运对齐的大小全载UB 和 kernelW<=16, 判断是否走当前模板
    OP_LOGD(context_->GetNodeName(), "AdaptiveAvgPool3dBigKernelTiling IsCapable check.");
    int64_t kernelDMax = CalKernelSize(input_.dIn, input_.dOut);
    int64_t kernelHMax = CalKernelSize(input_.hIn, input_.hOut);
    int64_t kernelWMax = CalKernelSize(input_.wIn, input_.wOut);
    avgBigKernelInfo.kernelMaxDHW = kernelDMax * kernelHMax * kernelWMax;
    bool isCapable = avgBigKernelInfo.kernelMaxDHW >= ADAPTIVE_AVG_POOL3D_BIG_KERNEL_THERSHOLD;
    OP_LOGD(context_->GetNodeName(), "AdaptiveAvgPool3dBigKernelTiling IsCapable check: %s", isCapable ? "true" : "false");
    return isCapable;
}

int64_t AdaptiveAvgPool3dBigKernelTiling::CalKernelSize(int64_t inSize, int64_t outSize)
{
    // 计算kernel的max值
    int64_t kernelSize = 1;
    outSize = outSize == 0 ? 1 : outSize;
    if (outSize > KERNEL_CALC_COUNT_THERSHOLD) {
        return (inSize + outSize - 1) / outSize + 1; // 防止计算时间过长
    }
    for (int64_t i = 0; i < outSize; i++) {
        auto kernelLeft = (i * inSize) / outSize; //floor
        auto kernelRight = ((i + 1) * inSize + outSize - 1) / outSize; //ceil
        auto kernelCurrent = kernelRight - kernelLeft;
        kernelSize = kernelCurrent > kernelSize ? kernelCurrent : kernelSize;
    }
    return kernelSize;
}

uint64_t AdaptiveAvgPool3dBigKernelTiling::GetTilingKey() const
{
    return GET_TPL_TILING_KEY(TPL_MODE_1, TPL_DYTPE_0, TPL_MULTI_MODE_0);
}

void AdaptiveAvgPool3dBigKernelTiling::DoBlockTiling()
{
    avgBigKernelInfo.totalIdx = input_.nIn * input_.cIn * input_.dOut * input_.hOut * input_.wOut;
    avgBigKernelInfo.blockFactor = avgBigKernelInfo.totalIdx / input_.coreNum;
    avgBigKernelInfo.blockTail = avgBigKernelInfo.totalIdx % input_.coreNum;

    if (avgBigKernelInfo.blockFactor == 0) {
        avgBigKernelInfo.coreNums = avgBigKernelInfo.totalIdx;
    } else {
        avgBigKernelInfo.coreNums = input_.coreNum;
    }

    int64_t vRegSize = Ops::Base::GetVRegSize(context_);
    auto xDtypeSize = input_.xDtype == ge::DT_FLOAT ? FLOAT32_BYTPES : FLOAT16_BYTPES;
    int64_t ubAvailable = input_.ubSize - xDtypeSize * UB_MAX_INDICES_USE_COUNT; 
    int64_t defaultMaxSize = Ops::Base::FloorAlign(ubAvailable / BUFFER_NUM, vRegSize);
    avgBigKernelInfo.maxCount = input_.xDtype == ge::DT_FLOAT16 ? std::min(defaultMaxSize / FLOAT16_BYTPES, BIG_KERNEL_B2_MAX_COUNT) : 
                                defaultMaxSize / FLOAT32_BYTPES;
    avgBigKernelInfo.batchCount = avgBigKernelInfo.maxCount / avgBigKernelInfo.kernelMaxDHW;
}

void AdaptiveAvgPool3dBigKernelTiling::PrintTilingData() const
{
    std::ostringstream info;
    info << "nc: " << input_.nIn * input_.cIn;
    info << ", dInDim: " << input_.dIn;
    info << ", hInDim: " << input_.hIn;
    info << ", wInDim: " << input_.wIn;
    info << ", dOutDim: " << input_.dOut;
    info << ", hOutDim: " << input_.hOut;
    info << ", wOutDim: " << input_.wOut;
    info << ", coreNums: " << avgBigKernelInfo.coreNums;
    info << ", blockFactor: " << avgBigKernelInfo.blockFactor;
    info << ", blockTail: " << avgBigKernelInfo.blockTail;
    info << ", totalIdx: " << avgBigKernelInfo.totalIdx;
    info << ", maxCount: " << avgBigKernelInfo.maxCount;
    info << ", batchCount: " << avgBigKernelInfo.batchCount;
    info << std::endl;

    OP_LOGI("AdaptiveMaxPool3dBigKernel", "%s", info.str().c_str());
}
void AdaptiveAvgPool3dBigKernelTiling::SetTilingData()
{
    AdaptivePool3DTiling::AdaptivePool3dBigKernelTilingData* tilingData = context_->GetTilingData<AdaptivePool3dBigKernelTilingData>();
    tilingData->nc = input_.nIn * input_.cIn;
    tilingData->dInDim = input_.dIn;
    tilingData->hInDim = input_.hIn;
    tilingData->wInDim = input_.wIn;
    tilingData->dOutDim = input_.dOut;
    tilingData->hOutDim = input_.hOut;
    tilingData->wOutDim = input_.wOut;
    tilingData->coreNums = avgBigKernelInfo.coreNums;
    tilingData->totalIdx = avgBigKernelInfo.totalIdx;
    tilingData->blockFactor = avgBigKernelInfo.blockFactor;
    tilingData->blockTail = avgBigKernelInfo.blockTail;
    tilingData->maxCount = avgBigKernelInfo.maxCount;
    tilingData->batchCount = avgBigKernelInfo.batchCount;
}

ge::graphStatus AdaptiveAvgPool3dBigKernelTiling::DoOpTiling()
{
    OP_LOGD(context_->GetNodeName(), "AdaptiveAvgPool3dBigKernelTiling DoOpTiling start.");
    OP_CHECK_IF(GetIndexDtypeInfo() != ge::GRAPH_SUCCESS,
        OP_LOGE(context_->GetNodeName(), "AdaptiveMaxPool3d indices dtype unexpected"), return ge::GRAPH_FAILED);
    DoBlockTiling();
    SetTilingData();
    PrintTilingData();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaptiveAvgPool3dBigKernelTiling::PostTiling()
{
    context_->SetBlockDim(avgBigKernelInfo.coreNums);
    return ge::GRAPH_SUCCESS;
}

REGISTER_OPS_TILING_TEMPLATE(AdaptiveAvgPool3d, AdaptiveAvgPool3dBigKernelTiling, 1);

}