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
 * \file mat_mul_base_fixpipe_kernel.h
 * \brief Intermediate base class for fixpipe-based matmul kernels with AIC+AIV cooperation.
 *        Extracts common code from MatmulBaseVectorNz2NdKernel and MatmulBaseUnalignedNKernel.
 */
#ifndef __OP_KERNEL_MATMUL_V3_BASE_FIXPIPE_KERNEL_H__
#define __OP_KERNEL_MATMUL_V3_BASE_FIXPIPE_KERNEL_H__

#include "mat_mul_base_kernel.h"
#include "mat_mul_nz2nd.h"

using namespace AscendC;
using namespace matmul;

template <class A_TYPE, class B_TYPE, class C_TYPE, class BIAS_TYPE, class BLOCK_TYPE = MatmulBaseBlock,
    const MatmulConfig &MM_CFG = MM_CFG_NO_PRELOAD, class MM_CB = MatmulCallBackFunc<nullptr, nullptr, nullptr>>
class MatmulBaseFixPipeKernel : public MatmulBaseKernel<A_TYPE, B_TYPE, C_TYPE, BIAS_TYPE, BLOCK_TYPE, MM_CFG, MM_CB> {
public:
    using C_T = typename C_TYPE::T;
    __aicore__ inline MatmulBaseFixPipeKernel() {}

    __aicore__ inline void AicProcess(GlobalTensor<C_T>& cTensor, uint8_t enAtomic, bool aicNeedWaitAiv,
        uint8_t pingPongId);
    __aicore__ inline void UpdateOffsetC(bool isNd);

protected:
    GlobalTensor<C_T> tempCGlobal_;
    GatherMaskParams params_;
    uint64_t baseSize_ = 0UL;
    uint64_t alignedN_ = 0UL;
    uint64_t c0Size_ = BLOCK_SIZE;
};

template <class A_TYPE, class B_TYPE, class C_TYPE, class BIAS_TYPE, class BLOCK_TYPE, const MatmulConfig &MM_CFG,
    class MM_CB>
__aicore__ inline void MatmulBaseFixPipeKernel<A_TYPE, B_TYPE, C_TYPE, BIAS_TYPE, BLOCK_TYPE, MM_CFG, MM_CB>::AicProcess(
    GlobalTensor<typename C_TYPE::T>& cTensor, uint8_t enAtomic, bool aicNeedWaitAiv, uint8_t pingPongId)
{
    if ASCEND_IS_AIC {
        this->mm_.SetSingleShape(this->block_.params_.singleCoreM, this->block_.params_.singleCoreN,
                                 this->block_.matmulTilingData_->matmulTiling.singleCoreK);
        this->mm_.SetTensorA(this->aGlobal_[this->block_.offset_.offsetA], A_TYPE::isTrans);
        this->mm_.SetTensorB(this->bGlobal_[this->block_.offset_.offsetB], B_TYPE::isTrans);
        if (this->block_.matmulTilingData_->matmulTiling.isBias) {
            this->mm_.SetBias(this->biasGlobal_[this->block_.offset_.offsetBias]);
        }
        this->mm_.Iterate();
        if (aicNeedWaitAiv) {
            CrossCoreWaitFlag(AIC_SYNC_AIV_FLAG + pingPongId);
        }
        this->mm_.GetTensorC(cTensor, enAtomic);
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 220
        CrossCoreSetFlag<0x2, PIPE_FIX>(AIV_SYNC_AIC_FLAG + pingPongId);
#endif
    }
}

template <class A_TYPE, class B_TYPE, class C_TYPE, class BIAS_TYPE, class BLOCK_TYPE, const MatmulConfig &MM_CFG,
    class MM_CB>
__aicore__ inline void MatmulBaseFixPipeKernel<A_TYPE, B_TYPE, C_TYPE, BIAS_TYPE, BLOCK_TYPE, MM_CFG, MM_CB>::UpdateOffsetC(
    bool isNd)
{
    Nz2NdUpdateOffsetC(this->block_.params_, this->block_.offset_, this->block_.matmulTilingData_, isNd);
}

#endif
