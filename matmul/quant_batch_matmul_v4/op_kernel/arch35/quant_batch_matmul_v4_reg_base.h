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
 * \file quant_batch_matmul_v4_reg_base.h
 * \brief
 */

#ifndef QUANT_BATCH_MATMUL_V4_REG_BASE_H
#define QUANT_BATCH_MATMUL_V4_REG_BASE_H

#include "quant_batch_matmul_v4_reg_base_common.h"

namespace QuantBatchMatmulV4 {

template <typename xType, typename wType, typename biasType, typename yType, bool aTrans, bool bTrans,
          bool hasAntiQuantOffset, QuantType antiQuantType, typename scaleType, typename inputXType,
          typename inputWType, bool weightNz = false>
class QuantBatchMatmulV4RegBaseKernel
    : public QuantBatchMatmulV4RegBaseCommonKernel<xType, wType, biasType, yType, aTrans, bTrans,
                                                         hasAntiQuantOffset, antiQuantType, scaleType, inputXType,
                                                         inputWType, weightNz> {
public:
    static constexpr uint64_t QUADRUPLE_BUFFER = 4;
    __aicore__ inline QuantBatchMatmulV4RegBaseKernel(){};
    __aicore__ inline void Process();
};

/*
 * 该函数作用为通过 IterMatmulOut 每次移动一个 baseM 或 baseN，并循环遍历 KL1，
 * 计算好 AL1 和 BL1 的搬运时刻和 index 后，调用 compute 进行计算
 */
template <typename xType, typename wType, typename biasType, typename yType, bool aTrans, bool bTrans,
          bool hasAntiQuantOffset, QuantType antiQuantType, typename scaleType, typename inputXType,
          typename inputWType, bool weightNz>
__aicore__ inline void QuantBatchMatmulV4RegBaseKernel<xType, wType, biasType, yType, aTrans, bTrans,
                                                             hasAntiQuantOffset, antiQuantType, scaleType, inputXType,
                                                             inputWType, weightNz>::Process()
{
    uint64_t usedCoreNum = this->tiling_->cubeBlockDimM * this->tiling_->cubeBlockDimN;
    if ((this->curBlockIdx_) >= usedCoreNum) {
        return;
    }
    AscendC::TEventID eventIdsMte1ToMte2[MAX_AL1_BUF_NUM];
    this->InitSync(eventIdsMte1ToMte2);

    while (this->IterMatmulOut()) {
        for (int32_t kFactorIdx = 0; kFactorIdx < this->kSingleCoreIterNum_; kFactorIdx++) {
            this->GetAL1(kFactorIdx, eventIdsMte1ToMte2);
            this->GetBL1(kFactorIdx);
            this->IterateMatmul(kFactorIdx);
            this->PostProcess(kFactorIdx, eventIdsMte1ToMte2);
        }
        if ASCEND_IS_AIC {
            uint64_t outOffset =
                (this->mBlockOffset_ + this->curML0Idx_ * this->tiling_->matmulTiling.baseM) * this->tiling_->nSize +
                this->nBlockOffset_ + this->curNL0Idx_ * this->tiling_->matmulTiling.baseN;
#ifndef __CCE_KT_TEST__
            this->mmObj_.GetTensorC(this->yGlobal_[outOffset]);
#endif
        }
    }
    this->EndSync(eventIdsMte1ToMte2);
}
}  // namespace QuantBatchMatmulV4
#endif  // QUANT_BATCH_MATMUL_V4_REG_BASE_H
