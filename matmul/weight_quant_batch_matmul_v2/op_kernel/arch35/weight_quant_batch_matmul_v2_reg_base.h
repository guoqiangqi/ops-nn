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
 * \file weight_quant_batch_matmul_v2_reg_base.h
 * \brief
 */

#pragma once

#include "weight_quant_batch_matmul_v2_reg_base_common.h"
#if defined(WQBMMV2_S4) && defined(WEIGHT_ND)
#include "weight_quant_batch_matmul_v2_reg_base_blaze_w4.h"
#endif

namespace WeightQuantBatchMatmulV2::Arch35 {

template <typename xType, typename wType, typename biasType, typename yType, bool aTrans, bool bTrans,
          bool hasAntiQuantOffset, QuantType antiQuantType, bool weightNz = false>
class WeightQuantBatchMatmulV2RegBaseKernel
    : public WeightQuantBatchMatmulV2RegBaseCommonKernel<xType, wType, biasType, yType, aTrans, bTrans,
                                                         hasAntiQuantOffset, antiQuantType, weightNz> {
public:
    __aicore__ inline WeightQuantBatchMatmulV2RegBaseKernel(){};
    __aicore__ inline void Process();
};

#if defined(WQBMMV2_S4) && defined(WEIGHT_ND)
template <typename xType, typename biasType, bool bTrans, bool hasAntiQuantOffset>
class WeightQuantBatchMatmulV2RegBaseKernel<
    xType, AscendC::int4b_t, biasType, xType, false, bTrans, hasAntiQuantOffset, QuantType::PER_GROUP, false> {
public:
    using BlazeKernel = WeightQuantBatchMatmulV2RegBaseBlazeW4Kernel<
        xType, AscendC::int4b_t, biasType, xType, false, bTrans, hasAntiQuantOffset, QuantType::PER_GROUP, false>;

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR weight, GM_ADDR antiquantScale, GM_ADDR antiquantOffset, GM_ADDR quantScale,
        GM_ADDR quantOffset, GM_ADDR bias, GM_ADDR y, GM_ADDR workspace,
        const wqbmmv2_tiling::WeightQuantBatchMatmulV2RegBaseTilingDataParams* tilingData, AscendC::TPipe* pipe)
    {
        (void)pipe;
        kernel_.Init(
            x, weight, antiquantScale, antiquantOffset, quantScale, quantOffset, bias, y, workspace, tilingData);
    }

    __aicore__ inline void Process() const
    {
        kernel_.Process();
    }

private:
    BlazeKernel kernel_;
};
#endif

/*
 * 该函数作用为通过 IterMatmulOut 每次移动一个 baseM 或 baseN，并循环遍历 KL1，
 * 计算好 AL1 和 BL1 的搬运时刻和 index 后，调用 compute 进行计算
 */
template <typename xType, typename wType, typename biasType, typename yType, bool aTrans, bool bTrans,
          bool hasAntiQuantOffset, QuantType antiQuantType, bool weightNz>
__aicore__ inline void WeightQuantBatchMatmulV2RegBaseKernel<xType, wType, biasType, yType, aTrans, bTrans,
                                                             hasAntiQuantOffset, antiQuantType, weightNz>::Process()
{
    uint16_t usedCoreNum = this->tiling_->cubeNumBlocksM * this->tiling_->cubeNumBlocksN;
    if ((this->curBlockIdx_) >= usedCoreNum) {
        return;
    }

    AscendC::TEventID eventIdsMte1ToMte2[MAX_AL1_BUF_NUM];
    AscendC::TEventID biasEventIdsMte1ToMte2[DOUBLE_BUFFER];
    this->InitSync(eventIdsMte1ToMte2, biasEventIdsMte1ToMte2);
    while (this->IterMatmulOut()) {
        for (int32_t kFactorIdx = 0; kFactorIdx < this->kSingleCoreIterNum_; kFactorIdx++) {
            this->GetAL1(kFactorIdx, eventIdsMte1ToMte2);
            this->GetBL1(kFactorIdx);
            this->GetBiasL1(kFactorIdx, biasEventIdsMte1ToMte2);
            this->IterateMatmul(kFactorIdx);
            this->PostProcess(kFactorIdx, eventIdsMte1ToMte2, biasEventIdsMte1ToMte2);
        }
        this->GetTensorC();
    }
    this->EndSync(eventIdsMte1ToMte2, biasEventIdsMte1ToMte2);
}
} // namespace WeightQuantBatchMatmulV2::Arch35
