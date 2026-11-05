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
 * \file max_pool_v3_grad_nchw_tiling.cpp
 * \brief NCHW small-kernel tiling template for MaxPoolV3Grad.
 */

#include <algorithm>

#include "op_host/tiling_templates_registry.h"
#include "max_pool_v3_grad_nchw_tiling.h"

namespace optiling {

void MaxPoolV3GradNCHWTilingHelper::DoBufferCalculate()
{
    // 统一tiling模板: 按ksize元素数分流大小核两套缓冲公式, 与kernel入口的运行时分发阈值一致。
    // 大核(ksize元素数达阈值): 前向按窗口重算argmax, 缓冲按argmax tile组织;
    // 小核: 整窗装载布局。
    if (inputData->hKernel * inputData->wKernel >= KSIZE_THRESHOLD) {
        const int64_t hArgmaxInner = std::min<int64_t>(
            inputData->hGrad, Ops::Base::CeilDiv(splitData.hOutputInner + inputData->hKernel - 1, inputData->hStride));
        const int64_t wArgmaxInner = std::min<int64_t>(
            inputData->wGrad, Ops::Base::CeilDiv(splitData.wOutputInner + inputData->wKernel - 1, inputData->wStride));

        const int64_t wArgmaxInnerAligned = Ops::Base::CeilAlign(wArgmaxInner, baseData.maxDataNumInOneBlock);
        const int64_t wOutputInnerAligned = Ops::Base::CeilAlign(splitData.wOutputInner, baseData.maxDataNumInOneBlock);

        const int64_t gradPlaneSizeHW = hArgmaxInner * wArgmaxInnerAligned;
        const int64_t argmaxPlaneSizeHW = hArgmaxInner * wArgmaxInner;
        const int64_t outputPlaneSizeHW = splitData.hOutputInner * wOutputInnerAligned;

        splitData.gradBufferSize = splitData.highAxisInner * gradPlaneSizeHW * baseData.inputBytes;
        splitData.argmaxBufferSize = splitData.highAxisInner * argmaxPlaneSizeHW * baseData.indexBytes;
        // kernel侧整型按原dtype位宽累加(等价int64累加+截断), float按float累加
        const bool isFpCompute = inputData->inputDtype == ge::DT_FLOAT || inputData->inputDtype == ge::DT_FLOAT16 ||
                                 inputData->inputDtype == ge::DT_BF16;
        const int64_t outputBytes = isFpCompute ? FLOAT32_SIZE : baseData.inputBytes;
        splitData.outputBufferSize = splitData.highAxisInner * outputPlaneSizeHW * outputBytes;

        const int64_t fullKernelBytes = inputData->hKernel * inputData->wKernel * baseData.inputBytes;
        const int64_t forwardInputAvailableBytes = std::max<int64_t>(
            0, baseData.availableUb - splitData.argmaxBufferSize - BIG_MERGE_BUF_ALIGN);

        if (fullKernelBytes <= forwardInputAvailableBytes) {
            splitData.inputBufferSize = fullKernelBytes;
        } else {
            // 整窗放不下需分块加载: 前向stage为inputBufferSize双缓冲, 若按全部可用UB取值
            // 则totalBufferSize(约2倍可用UB)必然超UB, CheckUBSize恒失败、split路径不可达。
            // 故按双缓冲约束取半, 使前向stage恒不超过可用UB。
            const int64_t stageAvailBytes =
                std::max<int64_t>(0, (forwardInputAvailableBytes - BIG_MERGE_BUF_ALIGN) / BIG_DOUBLE_BUFFER);
            const int64_t maxLoadCount = std::max<int64_t>(1, stageAvailBytes / baseData.inputBytes);
            splitData.inputBufferSize = maxLoadCount * baseData.inputBytes;
        }

        const int64_t forwardStageBufferSize = splitData.inputBufferSize * BIG_DOUBLE_BUFFER + BIG_MERGE_BUF_ALIGN;
        const int64_t backwardStageBufferSize = splitData.gradBufferSize * BIG_DOUBLE_BUFFER +
                                                splitData.outputBufferSize * BIG_DOUBLE_BUFFER;

        splitData.totalBufferSize = splitData.argmaxBufferSize +
                                    std::max<int64_t>(forwardStageBufferSize, backwardStageBufferSize);
        return;
    }

    int64_t hInputInner = Ops::Base::CeilDiv(splitData.hOutputInner + inputData->hKernel - 1, inputData->hStride);
    int64_t wInputInner = Ops::Base::CeilDiv(splitData.wOutputInner + inputData->wKernel - 1, inputData->wStride);
    int64_t wInputInnerAligned = Ops::Base::CeilAlign(wInputInner, baseData.maxDataNumInOneBlock);
    int64_t wOutputInnerAligned = Ops::Base::CeilAlign(splitData.wOutputInner, baseData.maxDataNumInOneBlock);
    int64_t wInputAligned = Ops::Base::CeilAlign(
        splitData.wOutputInner + ((inputData->wKernel - KERNEL_OFFSET) * inputData->wDilation) * DOUBLE,
        baseData.maxDataNumInOneBlock);

    int64_t inputPlaneSizeHW = hInputInner * wInputInnerAligned;
    int64_t outputPlaneSizeHW = splitData.hOutputInner * wOutputInnerAligned;

    splitData.inputBufferSize = splitData.highAxisInner *
                                (splitData.hOutputInner +
                                 ((inputData->hKernel - KERNEL_OFFSET) * inputData->hDilation) * DOUBLE) *
                                wInputAligned * baseData.inputBytes;
    splitData.gradBufferSize = splitData.highAxisInner * inputPlaneSizeHW * baseData.inputBytes;
    splitData.argmaxBufferSize = splitData.highAxisInner * inputPlaneSizeHW *
                                 (inputData->isInt32Meet ? INT64_SIZE : INT32_SIZE);
    const bool isFpCompute = inputData->inputDtype == ge::DT_FLOAT || inputData->inputDtype == ge::DT_FLOAT16 ||
                             inputData->inputDtype == ge::DT_BF16;
    const int64_t outputBytes = isFpCompute ? FLOAT32_SIZE : baseData.inputBytes;
    splitData.outputBufferSize = splitData.highAxisInner * outputPlaneSizeHW * outputBytes;

    int64_t tmpTotalBufferSize = splitData.inputBufferSize + splitData.outputBufferSize + splitData.gradBufferSize;
    splitData.totalBufferSize = tmpTotalBufferSize * DOUBLE_BUFFER + splitData.argmaxBufferSize;
    if (baseData.isPad == 1) {
        splitData.totalBufferSize += splitData.inputBufferSize;
    }
}

bool MaxPoolV3GradNCHWTiling::IsCapable()
{
    if (inputData.inputFormat != ge::Format::FORMAT_NCHW || inputData.hDilation != 1 || inputData.wDilation != 1 ||
        inputData.isInt32Meet != 0) {
        return false;
    }
    // 统一模板承接全部ksize: 大小核实现由kernel入口按tiling数据中的ksize运行时分发
    if (inputData.nX <= 0 || inputData.cX <= 0 || inputData.hX <= 0 || inputData.wX <= 0 || inputData.hGrad <= 0 ||
        inputData.wGrad <= 0) {
        return false;
    }

    hwInfo.coreNum = coreNum_;
    hwInfo.ubSize = ubSize_;
    commonTiling.InitializationVars(context_, &hwInfo);
    return commonTiling.CheckUBSize();
}

ge::graphStatus MaxPoolV3GradNCHWTiling::DoOpTiling()
{
    hwInfo.coreNum = coreNum_;
    hwInfo.ubSize = ubSize_;
    commonTiling.InitializationVars(context_, &hwInfo);
    return commonTiling.DoOpTiling(context_, GetTilingKey());
}

uint64_t MaxPoolV3GradNCHWTiling::GetTilingKey() const
{
    return GET_TPL_TILING_KEY(TPL_NCHW_SMALL_KERNEL, TPL_NCHW_FORMAT, TPL_INT32,
                              static_cast<uint64_t>(commonTiling.GetSplitData().isCheckRange));
}

ge::graphStatus MaxPoolV3GradNCHWTiling::GetWorkspaceSize()
{
    size_t* workspaceSizes = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaceSizes);
    workspaceSizes[0] = 0;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaxPoolV3GradNCHWTiling::PostTiling() { return commonTiling.PostTiling(context_); }

REGISTER_TILING_TEMPLATE("MaxPoolV3Grad", MaxPoolV3GradNCHWTiling, 0);

} // namespace optiling
