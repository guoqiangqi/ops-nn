// /**
//  * Copyright (c) 2026 Huawei Technologies Co., Ltd.
//  * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
//  * CANN Open Software License Agreement Version 2.0 (the "License").
//  * Please refer to the License for details. You may not use this file except in compliance with the License.
//  * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
//  * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
//  * See LICENSE in the root of the software repository for the full text of the License.
//  */

// /*!
//  * \file max_pool_grad_small_kernel_tiling.cpp
//  * \brief
//  */
// #include "platform/platform_info.h"
// #include "op_host/tiling_templates_registry.h"
// #include "max_pool_grad_tiling.h"

// namespace optiling {
// static constexpr int64_t KSIZE_THRESHOLD = 4096;
// static constexpr int64_t FLOAT16_SIZE = 2;
// static constexpr int64_t FLOAT32_SIZE = 4;
// static constexpr int64_t INT32_SIZE = 4;
// static constexpr int64_t INT64_SIZE = 8;
// static constexpr int64_t DOUBLE_BUFFER = 2;
// static constexpr int64_t DOUBLE = 2;

// // Small kernel buffer calculation (includes inputBufferSize)
// void MaxPoolGradNCHWSmallKernelTilingCommon::DoBufferCalculate()
// {
//     int64_t hInputInner = Ops::Base::CeilDiv(splitData.hOutputInner + inputData->hKernel - 1, inputData->hStride);
//     int64_t wInputInner = Ops::Base::CeilDiv(splitData.wOutputInner + inputData->wKernel - 1, inputData->wStride);
//     int64_t wInputInnerAligned = Ops::Base::CeilAlign(wInputInner, baseData.maxDataNumInOneBlock);
//     int64_t wOutputInnerAligned = Ops::Base::CeilAlign(splitData.wOutputInner, baseData.maxDataNumInOneBlock);
//     int64_t wInputAligned = Ops::Base::CeilAlign(
//         splitData.wOutputInner + ((inputData->wKernel - KERNEL_OFFSET) * inputData->wDilation) * DOUBLE,
//         baseData.maxDataNumInOneBlock);

//     int64_t inputPlaneSizeHW = hInputInner * wInputInnerAligned;
//     int64_t outputPlaneSizeHW = splitData.hOutputInner * wOutputInnerAligned;

//     // Small kernel uses different input buffer size calculation
//     splitData.inputBufferSize =
//         splitData.highAxisInner *
//         (splitData.hOutputInner + ((inputData->hKernel - KERNEL_OFFSET) * inputData->hDilation) * DOUBLE) *
//         wInputAligned * baseData.inputBytes;
//     splitData.gradBufferSize = splitData.highAxisInner * inputPlaneSizeHW * baseData.inputBytes;
//     splitData.argmaxBufferSize = splitData.highAxisInner * inputPlaneSizeHW * baseData.indexBytes;
//     splitData.outputBufferSize = splitData.highAxisInner * outputPlaneSizeHW * FLOAT32_SIZE;

//     int64_t tmpTotalBufferSize =
//         splitData.inputBufferSize + splitData.outputBufferSize + splitData.gradBufferSize + splitData.argmaxBufferSize;
//     splitData.totalBufferSize = tmpTotalBufferSize * DOUBLE_BUFFER;
//     if (baseData.isPad == 1) {
//         splitData.totalBufferSize += splitData.inputBufferSize;
//     }
// }

// bool MaxPoolGradNCHWSmallKernelTiling::IsCapable()
// {
//     if (inputData.inputFormat != ge::Format::FORMAT_NCHW) {
//         OP_LOGI("IsCapable", "inputFormat error, expected NCHW");
//         return false;
//     }
//     if (inputData.hDilation != 1 || inputData.wDilation != 1) {
//         OP_LOGI("IsCapable", "hDilation:%ld, wDilation:%ld", inputData.hDilation, inputData.wDilation);
//         return false;
//     }
//     // Check kernel size threshold
//     bool ksizeCheck = inputData.hKernel * inputData.wKernel < KSIZE_THRESHOLD;
//     OP_LOGI("IsCapable", "ksizeCheck:%d, hKernel:%ld, wKernel:%ld", ksizeCheck, inputData.hKernel, inputData.wKernel);
//     if (!ksizeCheck) {
//         return false;
//     }
//     commonTiling.InitializationVars(context_, &hwInfo);
//     return commonTiling.CheckUBSize();
// }

// uint64_t MaxPoolGradNCHWSmallKernelTiling::GetTilingKey() const
// {
//     int64_t outDataCount = inputData.nX * inputData.cX * inputData.hX * inputData.wX;
//     uint32_t idxDtype = outDataCount <= static_cast<int64_t>(MAX_INT32) ? TPL_INT32 : TPL_INT64;
//     uint32_t isChannelLast = 0;
//     uint32_t isSimt = 0;
//     uint32_t isCheckRange = commonTiling.GetSplitData().isCheckRange;
//     uint32_t useINT64Index = inputData.isInt32Meet;
//     return GET_TPL_TILING_KEY(idxDtype, isSimt, isChannelLast, isCheckRange, useINT64Index, 0);
// }

// ge::graphStatus MaxPoolGradNCHWSmallKernelTiling::DoOpTiling()
// {
//     commonTiling.InitializationVars(context_, &hwInfo);
//     return commonTiling.DoOpTiling(context_, GetTilingKey());
// }

// ge::graphStatus MaxPoolGradNCHWSmallKernelTiling::PostTiling()
// {
//     return commonTiling.PostTiling(context_);
// }

// ge::graphStatus MaxPoolGradNCHWSmallKernelTiling::GetShapeAttrsInfo()
// {
//     // Call parent class GetShapeAttrsInfo first
//     auto ret = MaxPoolGradTilingBase::GetShapeAttrsInfo();
//     if (ret != ge::GRAPH_SUCCESS) {
//         return ret;
//     }

//     // Additional checks for NCHW small kernel
//     if (inputData.inputFormat != ge::Format::FORMAT_NCHW) {
//         OP_LOGI("GetShapeAttrsInfo", "inputFormat error, expected NCHW");
//         return ge::GRAPH_PARAM_INVALID;
//     }

//     return ge::GRAPH_SUCCESS;
// }

// ge::graphStatus MaxPoolGradNCHWSmallKernelTiling::GetPlatformInfo()
// {
//     auto platformPtr = context_->GetPlatformInfo();
//     if (platformPtr == nullptr) {
//         auto compileInfoPtr = static_cast<const MaxPoolGradWithArgmaxCompileInfo*>(context_->GetCompileInfo());
//         OP_CHECK_IF(
//             compileInfoPtr == nullptr, OP_LOGE(context_->GetNodeName(), "compile info is null"),
//             return ge::GRAPH_FAILED);
//         hwInfo.coreNum = compileInfoPtr->coreNum;
//         hwInfo.ubSize = compileInfoPtr->ubSize;
//     } else {
//         auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformPtr);
//         hwInfo.coreNum = ascendcPlatform.GetCoreNumAiv();

//         uint64_t ubSizePlatform;
//         ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatform);
//         hwInfo.ubSize = static_cast<int64_t>(ubSizePlatform);
//     }

//     OP_CHECK_IF(hwInfo.coreNum == 0, OP_LOGE(context_->GetNodeName(), "coreNum is 0"), return ge::GRAPH_FAILED);
//     coreNum_ = hwInfo.coreNum;
//     ubSize_ = hwInfo.ubSize;
//     return ge::GRAPH_SUCCESS;
// }

// ge::graphStatus MaxPoolGradNCHWSmallKernelTiling::GetWorkspaceSize()
// {
//     size_t* workspaceSize = context_->GetWorkspaceSizes(1);
//     workspaceSize[0] = 0;
//     return ge::GRAPH_SUCCESS;
// }

// ge::graphStatus MaxPoolGradNCHWSmallKernelTiling::DoLibApiTiling()
// {
//     return ge::GRAPH_SUCCESS;
// }

// REGISTER_TILING_TEMPLATE("MaxPoolGrad", MaxPoolGradNCHWSmallKernelTiling, 0);

// } // namespace optiling
