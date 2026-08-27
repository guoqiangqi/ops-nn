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
 * \file max_pool3d_grad_normal_common.h
 * \brief AdaptiveMaxPool3DGrad/MaxPool3DGradWithArgmax normal 模板共用的 workspace 回读、类型转换与结果搬出接口。
 */

#ifndef POOL_UTILS_COMPUTE_MAX_POOL3D_GRAD_NORMAL_COMMON_H_
#define POOL_UTILS_COMPUTE_MAX_POOL3D_GRAD_NORMAL_COMMON_H_

#include <cstdint>
#include <type_traits>

#include "kernel_operator.h"

namespace PoolUtils {
namespace Compute {

/*
 * 功能：把 workspace 中 float32 的中间结果按 calcNum 个元素搬入 UB。
 */
__aicore__ inline void CopyInWorkspace(AscendC::TQue<AscendC::QuePosition::VECIN, 1>& wsQue,
                                       const AscendC::GlobalTensor<float>& workspaceGm, uint64_t gmOffset,
                                       uint64_t calcNum)
{
    AscendC::LocalTensor<float> fp32Ub = wsQue.AllocTensor<float>();

    AscendC::DataCopyExtParams copyParamsWs;
    copyParamsWs.blockCount = 1;
    copyParamsWs.blockLen = calcNum * sizeof(float);
    copyParamsWs.srcStride = 0;
    copyParamsWs.dstStride = 0;
    AscendC::DataCopyPadExtParams<float> padWs{false, 0, 0, 0};
    AscendC::DataCopyPad(fp32Ub, workspaceGm[gmOffset], copyParamsWs, padWs);

    wsQue.EnQue(fp32Ub);
}

/*
 * 功能：把 UB 中的 float32 中间结果 cast 成输出类型 TY。
 */
template <typename TY>
__aicore__ inline void ComputeCast(AscendC::TQue<AscendC::QuePosition::VECIN, 1>& wsQue,
                                   AscendC::TQue<AscendC::QuePosition::VECOUT, 1>& yQue, uint64_t calcNum)
{
    AscendC::LocalTensor<float> fp32Ub = wsQue.DeQue<float>();
    AscendC::LocalTensor<TY> b16Ub = yQue.AllocTensor<TY>();
    if constexpr (std::is_same<TY, half>::value) {
        AscendC::Cast(b16Ub, fp32Ub, AscendC::RoundMode::CAST_NONE, calcNum); // 也可以只cast valid
    } else if constexpr (std::is_same<TY, bfloat16_t>::value) {
        AscendC::Cast(b16Ub, fp32Ub, AscendC::RoundMode::CAST_RINT, calcNum);
    }
    wsQue.FreeTensor(fp32Ub);
    yQue.EnQue(b16Ub);
}

/*
 * 功能：把 cast 后的输出按 calcNum 个元素搬出到 GM。
 */
template <typename TY>
__aicore__ inline void CopyOutCast(AscendC::TQue<AscendC::QuePosition::VECOUT, 1>& yQue,
                                   const AscendC::GlobalTensor<TY>& yGm, uint64_t gmOffset, uint64_t calcNum)
{
    AscendC::LocalTensor<TY> yUb = yQue.DeQue<TY>();
    AscendC::DataCopyExtParams copyParamsY;
    copyParamsY.blockCount = 1;
    copyParamsY.blockLen = calcNum * sizeof(TY);
    copyParamsY.srcStride = 0;
    copyParamsY.dstStride = 0;
    AscendC::DataCopyPad(yGm[gmOffset], yUb, copyParamsY);
    yQue.FreeTensor(yUb);
}

} // namespace Compute
} // namespace PoolUtils

#endif // POOL_UTILS_COMPUTE_MAX_POOL3D_GRAD_NORMAL_COMMON_H_
