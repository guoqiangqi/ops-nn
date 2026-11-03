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
 * \file max_pool_v3_grad_nchw_big_kernel_tiling.cpp
 * \brief NCHW big-kernel tiling template for MaxPoolV3Grad,
 *        与小核模板对称: 仅承接ksize元素数达到阈值的场景, 独立注册(priority 1)。
 */

#include <algorithm>

#include "op_host/tiling_templates_registry.h"
#include "max_pool_v3_grad_nchw_big_kernel_tiling.h"

namespace optiling {

void MaxPoolV3GradNCHWBigKernelTilingHelper::DoBufferCalculate()
{
    // 大核分支: 前向按窗口重算argmax, 缓冲按argmax tile组织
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

    const int64_t fullKernelCount = inputData->hKernel * inputData->wKernel;
    const int64_t fullKernelBytes = fullKernelCount * baseData.inputBytes;
    const int64_t forwardInputAvailableBytes = std::max<int64_t>(
        0, baseData.availableUb - splitData.argmaxBufferSize - BIG_MERGE_BUF_ALIGN);
    const int64_t maxLoadCount = std::max<int64_t>(1, forwardInputAvailableBytes / baseData.inputBytes);

    if (fullKernelBytes <= forwardInputAvailableBytes) {
        splitData.inputBufferSize = fullKernelBytes;
    } else {
        // 整窗放不下需分块加载: 前向stage为inputBufferSize双缓冲, 若按全部可用UB取值
        // 则totalBufferSize(≈2×可用UB)必然超UB, CheckUBSize恒失败、split路径不可达。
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
}

bool MaxPoolV3GradNCHWBigKernelTiling::IsCapable()
{
    if (inputData.inputFormat != ge::Format::FORMAT_NCHW || inputData.hDilation != 1 || inputData.wDilation != 1 ||
        inputData.isInt32Meet != 0) {
        return false;
    }
    // 大核模板仅承接ksize元素数达到阈值的场景, 小ksize由小核模板(priority 0)承接
    if (inputData.hKernel * inputData.wKernel < KSIZE_THRESHOLD) {
        return false;
    }
    if (inputData.nX <= 0 || inputData.cX <= 0 || inputData.hX <= 0 || inputData.wX <= 0 || inputData.hGrad <= 0 ||
        inputData.wGrad <= 0) {
        return false;
    }

    hwInfo.coreNum = coreNum_;
    hwInfo.ubSize = ubSize_;
    commonTiling.InitializationVars(context_, &hwInfo);
    return commonTiling.CheckUBSize();
}

ge::graphStatus MaxPoolV3GradNCHWBigKernelTiling::DoOpTiling()
{
    hwInfo.coreNum = coreNum_;
    hwInfo.ubSize = ubSize_;
    commonTiling.InitializationVars(context_, &hwInfo);
    return commonTiling.DoOpTiling(context_, GetTilingKey());
}

uint64_t MaxPoolV3GradNCHWBigKernelTiling::GetTilingKey() const
{
    return GET_TPL_TILING_KEY(TPL_NCHW_BIG_KERNEL, TPL_NCHW_FORMAT, TPL_INT32,
                              static_cast<uint64_t>(commonTiling.GetSplitData().isCheckRange));
}

ge::graphStatus MaxPoolV3GradNCHWBigKernelTiling::GetWorkspaceSize()
{
    size_t* workspaceSizes = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaceSizes);
    // NCHW模板不消费workspace
    workspaceSizes[0] = 0;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaxPoolV3GradNCHWBigKernelTiling::PostTiling() { return commonTiling.PostTiling(context_); }

REGISTER_TILING_TEMPLATE("MaxPoolV3Grad", MaxPoolV3GradNCHWBigKernelTiling, 1);

} // namespace optiling
