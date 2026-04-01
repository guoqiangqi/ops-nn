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
//  * \file max_pool_grad_nchw_big_kernel_tiling.cpp
//  * \brief Big Kernel Tiling实现，只切nc面
//  */

// #include "platform/platform_info.h"
// #include "op_host/tiling_templates_registry.h"
// #include "max_pool_grad_tiling.h"

// namespace optiling {

// static constexpr int64_t FLOAT32_SIZE = 4;
// static constexpr int64_t INT32_SIZE = 4;
// static constexpr int64_t INT64_SIZE = 8;
// static constexpr int64_t DOUBLE_BUFFER = 2;

// // Big kernel buffer计算（重载基类实现）
// void MaxPoolGradNCHWBigKernelTilingCommon::DoBufferCalculate()
// {
//     int64_t hInputInner = Ops::Base::CeilDiv(splitData.hOutputInner + inputData->hKernel - 1, inputData->hStride);
//     int64_t wInputInner = Ops::Base::CeilDiv(splitData.wOutputInner + inputData->wKernel - 1, inputData->wStride);
//     int64_t wInputInnerAligned = Ops::Base::CeilAlign(wInputInner, baseData.maxDataNumInOneBlock);
//     int64_t wOutputInnerAligned = Ops::Base::CeilAlign(splitData.wOutputInner, baseData.maxDataNumInOneBlock);

//     int64_t inputPlaneSize = splitData.highAxisInner * hInputInner * wInputInnerAligned;
//     int64_t outputPlaneSize = splitData.highAxisInner * splitData.hOutputInner * wOutputInnerAligned;

//     splitData.argmaxBufferSize = inputPlaneSize * baseData.indexBytes;
//     splitData.gradBufferSize = inputPlaneSize * baseData.inputBytes;
//     splitData.outputBufferSize = outputPlaneSize * FLOAT32_SIZE;
//     splitData.inputBufferSize = 0;

//     // argmaxBuf*2 + gradQue*2 + outputQue*2
//     splitData.totalBufferSize = (splitData.argmaxBufferSize + splitData.gradBufferSize +
//                                 splitData.outputBufferSize + ARGMAX_BUFFER_LIMIT) * DOUBLE_BUFFER ;
// }

// bool MaxPoolGradNCHWBigKernelTiling::IsCapable()
// {
//     if (!MaxPoolGradTilingBase::CheckInputValid()) {
//         return false;
//     }
//     if (inputData.hDilation != 1 || inputData.wDilation != 1) {
//         return false;
//     }
//     if (inputData.inputFormat != ge::Format::FORMAT_NCHW) {
//         return false;
//     }

//     int64_t indexBytes = inputData.indexDtype == ge::DT_INT32 ? INT32_SIZE : INT64_SIZE;
//     if (inputData.hGrad * inputData.wGrad * indexBytes > ARGMAX_BUFFER_LIMIT) {
//         return false;
//     }

//     return true;
// }

// uint64_t MaxPoolGradNCHWBigKernelTiling::GetTilingKey() const
// {
//     return GET_TPL_TILING_KEY(0, 0, 0, 0, inputData.isInt32Meet, 1);
// }

// ge::graphStatus MaxPoolGradNCHWBigKernelTiling::GetPlatformInfo()
// {
//     auto platformPtr = context_->GetPlatformInfo();
//     if (platformPtr == nullptr) {
//         auto compileInfoPtr = static_cast<const MaxPoolGradWithArgmaxCompileInfo*>(context_->GetCompileInfo());
//         OP_CHECK_IF(
//             compileInfoPtr == nullptr, OP_LOGE(context_->GetNodeName(), "compile info is null"),
//             return ge::GRAPH_FAILED);
//         hwInfo_.coreNum = compileInfoPtr->coreNum;
//         hwInfo_.ubSize = compileInfoPtr->ubSize;
//     } else {
//         auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformPtr);
//         hwInfo_.coreNum = ascendcPlatform.GetCoreNumAiv();
//         uint64_t ubSizePlatform;
//         ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatform);
//         hwInfo_.ubSize = static_cast<int64_t>(ubSizePlatform);
//     }

//     OP_CHECK_IF(hwInfo_.coreNum == 0, OP_LOGE(context_->GetNodeName(), "coreNum is 0"), return ge::GRAPH_FAILED);
//     coreNum_ = hwInfo_.coreNum;
//     ubSize_ = hwInfo_.ubSize;
//     return ge::GRAPH_SUCCESS;
// }

// // 二分查找最优切分
// int64_t MaxPoolGradNCHWBigKernelTiling::BinarySearchBestSplit(
//     int64_t dim, bool isH, int64_t availableUb, MaxPoolGradNCHWSplitInfo& splitData)
// {
//     int64_t left = 1;
//     int64_t right = dim;
//     int64_t best = 1;

//     while (left <= right) {
//         int64_t mid = left + (right - left) / 2;
//         if (isH) {
//             splitData.hOutputInner = mid;
//         } else {
//             splitData.wOutputInner = mid;
//         }
//         commonTiling.DoBufferCalculate();
//         if (splitData.totalBufferSize <= availableUb) {
//             best = mid;
//             left = mid + 1;
//         } else {
//             right = mid - 1;
//         }
//     }

//     return best;
// }

// ge::graphStatus MaxPoolGradNCHWBigKernelTiling::DoOpTiling()
// {
//     int64_t hArgmax = inputData.hGrad;
//     int64_t wArgmax = inputData.wGrad;
//     int64_t inputNCSize = inputData.nX * inputData.cX;

//     commonTiling.InitializationVars(context_, &hwInfo_);
//     MaxPoolGradNCHWSplitInfo& splitData = commonTiling.GetSplitData();
//     MaxPoolGradNCHWBaseInfo& baseData = commonTiling.GetBaseData();

//     // 阶段1：多核分配
//     int64_t ncPerCore = Ops::Base::CeilDiv(inputNCSize, coreNum_);
//     int64_t usedCoreNum = Ops::Base::CeilDiv(inputNCSize, ncPerCore);

//     // 阶段2：计算NC的inner和outer
//     splitData.hOutputInner = hArgmax;
//     splitData.wOutputInner = wArgmax;
//     splitData.highAxisInner = 1;
//     commonTiling.DoBufferCalculate();

//     int64_t availableUb = baseData.availableUb;
//     int64_t ncPerUb = std::min(std::max(availableUb / splitData.totalBufferSize, (int64_t)1), ncPerCore);
//     int64_t ncOuter = Ops::Base::CeilDiv(ncPerCore, ncPerUb);
//     int64_t ncTail = ncPerCore - (ncOuter - 1) * ncPerUb;

//     // 阶段3：固定NC，计算H/W的inner和outer
//     splitData.highAxisInner = ncPerUb;

//     // 二分查找最优H切分
//     if (hArgmax * wArgmax > ARGMAX_BUFFER_LIMIT / baseData.indexBytes) {
//         splitData.wOutputInner = wArgmax;
//         splitData.hOutputInner = BinarySearchBestSplit(hArgmax, true, availableUb, splitData);
//         splitData.wOutputInner = BinarySearchBestSplit(wArgmax, false, availableUb, splitData);
//     }

//     splitData.hOutputOuter = Ops::Base::CeilDiv(hArgmax, splitData.hOutputInner);
//     splitData.hOutputTail = hArgmax - (splitData.hOutputOuter - 1) * splitData.hOutputInner;
//     splitData.wOutputOuter = Ops::Base::CeilDiv(wArgmax, splitData.wOutputInner);
//     splitData.wOutputTail = wArgmax - (splitData.wOutputOuter - 1) * splitData.wOutputInner;

//     commonTiling.DoBufferCalculate();

//     // 阶段4：设置tiling数据
//     bigKernelTilingData_.common = {
//         hArgmax,
//         wArgmax,
//         inputData.hX,
//         inputData.wX,
//         inputData.hKernel,
//         inputData.wKernel,
//         inputData.hStride,
//         inputData.wStride,
//         inputData.hPad,
//         inputData.wPad,
//         inputData.hDilation,
//         inputData.wDilation,
//         ncPerUb,
//         ncTail,
//         ncOuter,
//         splitData.hOutputInner,
//         splitData.hOutputTail,
//         splitData.hOutputOuter,
//         splitData.wOutputInner,
//         splitData.wOutputTail,
//         splitData.wOutputOuter,
//         ncPerCore,
//         ncPerCore - (usedCoreNum - 1) * ncPerCore,
//         usedCoreNum,
//         splitData.inputBufferSize,
//         splitData.outputBufferSize,
//         splitData.gradBufferSize,
//         splitData.argmaxBufferSize,
//         splitData.hOutputInner,
//         splitData.wOutputInner,
//         0};

//     bigKernelTilingData_.ncPerCore = ncPerCore;
//     bigKernelTilingData_.ncPerUb = ncPerUb;
//     bigKernelTilingData_.ncOuter = ncOuter;

//     OP_LOGI(
//         context_,
//         "[MaxPoolGradNCHWBigKernel] hArgmax:%ld wArgmax:%ld ncPerCore:%ld ncPerUb:%ld "
//         "hOutputInner:%ld wOutputInner:%ld argmaxBufferSize:%ld",
//         hArgmax, wArgmax, ncPerCore, ncPerUb, splitData.hOutputInner, splitData.wOutputInner,
//         bigKernelTilingData_.common.argmaxBufferSize);

//     return ge::GRAPH_SUCCESS;
// }

// ge::graphStatus MaxPoolGradNCHWBigKernelTiling::PostTiling()
// {
//     auto* tilingData = context_->GetTilingData<MaxPoolGradNCHWBigKernelTilingData>();
//     if (tilingData != nullptr) {
//         *tilingData = bigKernelTilingData_;
//     }
//     context_->SetTilingKey(bigKernelTilingData_.common.tilingKey);
//     context_->SetBlockDim(bigKernelTilingData_.common.usedCoreNum);
//     return ge::GRAPH_SUCCESS;
// }

// ge::graphStatus MaxPoolGradNCHWBigKernelTiling::GetWorkspaceSize()
// {
//     size_t* workspaceSize = context_->GetWorkspaceSizes(1);
//     workspaceSize[0] = 0;
//     return ge::GRAPH_SUCCESS;
// }

// REGISTER_TILING_TEMPLATE("MaxPoolGrad", MaxPoolGradNCHWBigKernelTiling, 10);

// } // namespace optiling
