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
 * \file max_pool3d_grad_with_argmax_simd_base.h
 * \brief MaxPool3DGradWithArgmaxNCDHWKernel/FullLoadKernel 共用的队列字段与 Init 流程。
 */

#ifndef MAX_POOL3D_GRAD_WITH_ARGMAX_SIMD_BASE_H_
#define MAX_POOL3D_GRAD_WITH_ARGMAX_SIMD_BASE_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "../inc/platform.h"
#include "max_pool3d_grad_with_argmax_struct.h"
#include "../../pool_3d_common/arch35/pool_3d_grad_kernel_base.h"

using namespace AscendC;
constexpr uint32_t BUFFER_NUM = 2;

namespace MaxPool3DGradWithArgmaxNCDHWNameSpace {

/*
 * 功能：3D 最大池化反向（带 argmax）NCDHW SIMD kernel 共用基类。
 * 说明：收编两个 kernel 类逐行一致的 pipe/队列成员与 Init 主体；GM tensor 与
 *       sizeof(T)/sizeof(T2) 相关常量依赖派生类模板参数，保留在派生类中声明。
 */
class MaxPool3DGradWithArgmaxNcdhwKernelBase : public Pool3DGradCommon::Pool3DGradNcdhwKernelBase {
public:
    __aicore__ inline MaxPool3DGradWithArgmaxNcdhwKernelBase(void){};

    /*
     * 功能：共用的 Init 主体：tiling 解析、核号处理与队列初始化。
     * 说明：GM tensor 依赖派生类模板参数，由派生类以引用方式注入。
     */
    template <typename T1, typename T2, typename TilingT>
    __aicore__ inline void InitKernel(GM_ADDR grad, GM_ADDR argmax, GM_ADDR y, TPipe& pipeIn,
                                      AscendC::GlobalTensor<T1>& gradGm, AscendC::GlobalTensor<T1>& yGm,
                                      AscendC::GlobalTensor<T2>& argmaxGm, const TilingT& tilingData)
    {
        ParseTilingData(tilingData);

        blockIdx_ = GetBlockIdx();
        argmaxPlaneSize_ = dArgmax_ * hArgmax_ * wArgmax_;
        if (blockIdx_ >= usedCoreNum_) {
            return;
        }

        curCoreProcessNum_ = (blockIdx_ + 1 == usedCoreNum_) ? tailCoreProcessNum_ : normalCoreProcessNum_;
        gradGm.SetGlobalBuffer((__gm__ T1*)grad);
        argmaxGm.SetGlobalBuffer((__gm__ T2*)argmax);
        yGm.SetGlobalBuffer((__gm__ T1*)y);

        pipe_ = pipeIn;
        pipe_.InitBuffer(outputQue_, BUFFER_NUM, outputBufferSize_);
        pipe_.InitBuffer(gradQue_, BUFFER_NUM, gradBufferSize_);
        pipe_.InitBuffer(argmaxQue_, BUFFER_NUM, argmaxBufferSize_);
    }

    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> gradQue_;
    TQue<QuePosition::VECIN, BUFFER_NUM> argmaxQue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQue_;

    constexpr static int32_t BLOCK_SIZE = platform::GetUbBlockSize();
    constexpr static int32_t V_REG_SIZE = platform::GetVRegSize();
};

} // namespace MaxPool3DGradWithArgmaxNCDHWNameSpace

#endif // MAX_POOL3D_GRAD_WITH_ARGMAX_SIMD_BASE_H_
