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
 * \file quant_batch_matmul_v4_mx.h
 * \brief
 */

#ifndef QUANT_BATCH_MATMUL_V4_MX_H
#define QUANT_BATCH_MATMUL_V4_MX_H

#include "quant_batch_matmul_v4_reg_base_common.h"
#include "matmul_custom_impl.h"

using matmul::MatmulCallBackFunc;
using matmul::MatmulImpl;

namespace QuantBatchMatmulV4
{

template <typename xType, typename wType, typename biasType, typename yType, bool aTrans, bool bTrans,
          bool hasAntiQuantOffset, QuantType antiQuantType, typename scaleType, typename inputXType,
          typename inputWType, bool weightNz = false>
class QuantBatchMatmulV4MxKernel
    : public QuantBatchMatmulV4RegBaseCommonKernel<xType, wType, biasType, yType, aTrans, bTrans, hasAntiQuantOffset,
                                                   antiQuantType, scaleType, inputXType, inputWType, weightNz>
{
public:
    __aicore__ inline QuantBatchMatmulV4MxKernel(){};
    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR bias, GM_ADDR x1_scale, GM_ADDR x2_scale,
                                GM_ADDR y_scale, GM_ADDR x1_offset, GM_ADDR x2_offset, GM_ADDR y_offset, GM_ADDR y,
                                GM_ADDR workspace, const QuantBatchMatmulV4TilingData* tilingData, TPipe* tPipe);
    __aicore__ inline void CopyND2NZ(int aL1Idx);
    __aicore__ inline void GetAL1(int64_t kFactorIdx, AscendC::TEventID eventIdsMte1ToMte2[MAX_AL1_BUF_NUM]);
    __aicore__ inline void GetBL1(int64_t kFactorIdx);
    __aicore__ inline void IterateMatmul(int64_t kFactorIdx);
    __aicore__ inline void Process();
    __aicore__ inline void CopyScaleB2L1();
    __aicore__ inline void CopyBias2L1();
    __aicore__ inline void SetBias();
    __aicore__ inline void CopyScaleDn2Nz(const LocalTensor<scaleType>& dst, const GlobalTensor<scaleType>& src,
                                          const int row, const int col, const int height, const int width,
                                          const int gScaleCol);

    MatmulCustomImpl<xType, wType, biasType, yType, scaleType, aTrans, bTrans, inputWType> mmObj_;
};

template <typename xType, typename wType, typename biasType, typename yType, bool aTrans, bool bTrans,
          bool hasAntiQuantOffset, QuantType antiQuantType, typename scaleType, typename inputXType,
          typename inputWType, bool weightNz>
__aicore__ inline void
QuantBatchMatmulV4MxKernel<xType, wType, biasType, yType, aTrans, bTrans, hasAntiQuantOffset, antiQuantType, scaleType,
                           inputXType, inputWType, weightNz>::Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR bias, GM_ADDR x1_scale,
                                                         GM_ADDR x2_scale, GM_ADDR y_scale, GM_ADDR x1_offset,
                                                         GM_ADDR x2_offset, GM_ADDR y_offset, GM_ADDR y,
                                                         GM_ADDR workspace,
                                                         const QuantBatchMatmulV4TilingData* tilingData, TPipe* tPipe)
{
    this->tiling_ = tilingData;
    this->pipe_ = tPipe;

    if ASCEND_IS_AIV {
        this->curBlockIdx_ = GetBlockIdx() / GetTaskRation();
    } else {
        this->curBlockIdx_ = GetBlockIdx();
    }
    this->nDimIdx_ = this->curBlockIdx_ / this->tiling_->cubeBlockDimM;
    this->mDimIdx_ = this->curBlockIdx_ % this->tiling_->cubeBlockDimM;

    this->InitTilingData();

    this->InitInputs(x1, x2, x1_scale, x2_scale, x2_offset, y_scale, y_offset, bias, y, workspace);
    this->l1Local_ = this->l1Tbuf_.template Get<xType>();

    if ASCEND_IS_AIC {
        uint64_t l1BufOffsetPart1 = 0;
        uint64_t l1BufOffsetPart2 = this->L1_BUFFER_HALF_SIZE;
        this->bL1LocalBuf0_ = this->l1Tbuf_.template GetWithOffset<xType>(this->bL1DataSize_, l1BufOffsetPart1);
        l1BufOffsetPart1 += this->bL1DataSize_ * sizeof(xType);
        if (this->tiling_->BL1Pingpong == this->DOUBLE_BUFFER) {
            this->bL1LocalBuf1_ = this->l1Tbuf_.template GetWithOffset<xType>(this->bL1DataSize_, l1BufOffsetPart2);
            l1BufOffsetPart2 += this->bL1DataSize_ * sizeof(xType);
        } else if (this->tiling_->BL1Pingpong == this->QUADRUPLE_BUFFER) {
            this->bL1LocalBuf1_ = this->l1Tbuf_.template GetWithOffset<xType>(this->bL1DataSize_, l1BufOffsetPart2);
            l1BufOffsetPart2 += this->bL1DataSize_ * sizeof(xType);
            this->bL1LocalBuf2_ = this->l1Tbuf_.template GetWithOffset<xType>(this->bL1DataSize_, l1BufOffsetPart1);
            l1BufOffsetPart1 += this->bL1DataSize_ * sizeof(xType);
            this->bL1LocalBuf3_ = this->l1Tbuf_.template GetWithOffset<xType>(this->bL1DataSize_, l1BufOffsetPart2);
            l1BufOffsetPart2 += this->bL1DataSize_ * sizeof(xType);
        }

        this->aL1LocalBuf0_ = this->l1Tbuf_.template GetWithOffset<xType>(this->aL1DataSize_, l1BufOffsetPart1);
        l1BufOffsetPart1 += this->aL1DataSize_ * sizeof(xType);
        if (this->tiling_->AL1Pingpong == this->DOUBLE_BUFFER) {
            this->aL1LocalBuf1_ = this->l1Tbuf_.template GetWithOffset<xType>(this->aL1DataSize_, l1BufOffsetPart2);
            l1BufOffsetPart2 += this->aL1DataSize_ * sizeof(xType);
        } else if (this->tiling_->AL1Pingpong == this->QUADRUPLE_BUFFER) {
            this->aL1LocalBuf1_ = this->l1Tbuf_.template GetWithOffset<xType>(this->aL1DataSize_, l1BufOffsetPart2);
            l1BufOffsetPart2 += this->aL1DataSize_ * sizeof(xType);
            this->aL1LocalBuf2_ = this->l1Tbuf_.template GetWithOffset<xType>(this->aL1DataSize_, l1BufOffsetPart1);
            l1BufOffsetPart1 += this->aL1DataSize_ * sizeof(xType);
            this->aL1LocalBuf3_ = this->l1Tbuf_.template GetWithOffset<xType>(this->aL1DataSize_, l1BufOffsetPart2);
            l1BufOffsetPart2 += this->aL1DataSize_ * sizeof(xType);
        }

        this->scaleBL1Buf0_ =
            this->l1Tbuf_.template GetWithOffset<scaleType>(this->scaleBL1DataSize_, l1BufOffsetPart1);
        l1BufOffsetPart1 += this->scaleBL1DataSize_ * sizeof(scaleType);
        this->scaleBL1Buf1_ =
            this->l1Tbuf_.template GetWithOffset<scaleType>(this->scaleBL1DataSize_, l1BufOffsetPart2);
        l1BufOffsetPart2 += this->scaleBL1DataSize_ * sizeof(scaleType);

        this->scaleAL1Buf0_ =
            this->l1Tbuf_.template GetWithOffset<scaleType>(this->scaleAL1DataSize_, l1BufOffsetPart1);
        l1BufOffsetPart1 += this->scaleAL1DataSize_ * sizeof(scaleType);
        this->scaleAL1Buf1_ =
            this->l1Tbuf_.template GetWithOffset<scaleType>(this->scaleAL1DataSize_, l1BufOffsetPart2);
        l1BufOffsetPart2 += this->scaleAL1DataSize_ * sizeof(scaleType);

        if (this->tiling_->matmulTiling.isBias) {
            this->biasL1Buf0_ = this->l1Tbuf_.template GetWithOffset<biasType>(this->nBL1Size_, l1BufOffsetPart1);
            l1BufOffsetPart1 += this->nBL1Size_ * sizeof(biasType);
            if (this->biasPingPong_ > 1) {
                this->biasL1Buf1_ = this->l1Tbuf_.template GetWithOffset<biasType>(this->nBL1Size_, l1BufOffsetPart2);
                l1BufOffsetPart2 += this->nBL1Size_ * sizeof(biasType);
            }
        }

        mmObj_.Init(&this->tiling_->matmulTiling, tPipe);
    } else {
        this->weightInUb_ = this->vecQueWeight_.template Get<wType>();
        this->scaleInUb_ = this->vecQueScale_.template Get<scaleType>();
        this->weightOutUb_ = this->vecQueWeightOut_.template Get<xType>();
        if constexpr (hasAntiQuantOffset) {
            this->offsetInUb_ = this->vecQueOffset_.template Get<xType>();
        }
    }
}

template <typename xType, typename wType, typename biasType, typename yType, bool aTrans, bool bTrans,
          bool hasAntiQuantOffset, QuantType antiQuantType, typename scaleType, typename inputXType,
          typename inputWType, bool weightNz>
__aicore__ inline void
QuantBatchMatmulV4MxKernel<xType, wType, biasType, yType, aTrans, bTrans, hasAntiQuantOffset, antiQuantType, scaleType,
                           inputXType, inputWType, weightNz>::CopyND2NZ(int aL1Idx)
{
    AscendC::Nd2NzParams nd2nzParams;
    nd2nzParams.ndNum = 1;
    if constexpr (aTrans) {
        nd2nzParams.nValue = this->kAL1Len_;
        nd2nzParams.dValue = this->mAL1Len_;
        nd2nzParams.srcDValue = this->tiling_->matmulTiling.M;
    } else {
        nd2nzParams.nValue = this->mAL1Len_;
        nd2nzParams.dValue = this->kAL1Len_;
        nd2nzParams.srcDValue = this->tiling_->matmulTiling.Ka;
    }
    nd2nzParams.srcNdMatrixStride = 0;
    nd2nzParams.dstNzC0Stride = this->CeilAlign(nd2nzParams.nValue, BLOCK_CUBE);
    nd2nzParams.dstNzNStride = 1;
    nd2nzParams.dstNzMatrixStride = 0;
    if (aL1Idx == IDX_0) {
        DataCopy(this->aL1LocalBuf0_, this->xGlobal_[this->aGmOffset_], nd2nzParams);
    } else if (aL1Idx == IDX_1) {
        DataCopy(this->aL1LocalBuf1_, this->xGlobal_[this->aGmOffset_], nd2nzParams);
    } else if (aL1Idx == IDX_2) {
        DataCopy(this->aL1LocalBuf2_, this->xGlobal_[this->aGmOffset_], nd2nzParams);
    } else if (aL1Idx == IDX_3) {
        DataCopy(this->aL1LocalBuf3_, this->xGlobal_[this->aGmOffset_], nd2nzParams);
    }
    SetFlag<HardEvent::MTE2_MTE1>(aL1Idx);
    WaitFlag<HardEvent::MTE2_MTE1>(aL1Idx);
}

template <typename xType, typename wType, typename biasType, typename yType, bool aTrans, bool bTrans,
          bool hasAntiQuantOffset, QuantType antiQuantType, typename scaleType, typename inputXType,
          typename inputWType, bool weightNz>
__aicore__ inline void
QuantBatchMatmulV4MxKernel<xType, wType, biasType, yType, aTrans, bTrans, hasAntiQuantOffset, antiQuantType, scaleType,
                           inputXType, inputWType, weightNz>::GetAL1(int64_t kFactorIdx,
                                                           AscendC::TEventID eventIdsMte1ToMte2[MAX_AL1_BUF_NUM])
{
    if ASCEND_IS_AIC {
        this->kAL1Offset_ = kFactorIdx / this->kAl1Factor_ * this->kAL1Size_;
        this->kAL1Len_ = this->Min(this->tiling_->kSize - this->kAL1Offset_, this->kAL1Size_);
        if (kFactorIdx % this->kAl1Factor_ != 0) {
            return;
        }

        // 等待目标buffer可用
        WaitFlag<HardEvent::MTE1_MTE2>(eventIdsMte1ToMte2[this->curAL1BufIdx_]);
        this->aGmOffset_ = this->mBlockOffset_ + this->curML0Idx_ * this->tiling_->matmulTiling.baseM;
        this->scaleAGmOffset_ = this->mBlockOffset_ + this->curML0Idx_ * this->tiling_->matmulTiling.baseM;
        if constexpr (!aTrans) {
            this->aGmOffset_ *= this->tiling_->matmulTiling.Ka;
            this->aGmOffset_ += (kFactorIdx / this->kAl1Factor_) * this->kAL1Size_;
            this->scaleAGmOffset_ *= (this->tiling_->matmulTiling.Ka / GROUP_SIZE_32);
            this->scaleAGmOffset_ +=
                this->kAL1Size_ * this->scaleAFactor_ * (kFactorIdx / this->scaleAFactor_) / GROUP_SIZE_32;
        } else {
            this->aGmOffset_ += (kFactorIdx / this->kAl1Factor_) * this->tiling_->mSize;
        }
        if (kFactorIdx % this->scaleAFactor_ == 0) {
            WaitFlag<HardEvent::MTE1_MTE2>(this->eventIdsScaleAMte1ToMte2_[this->scaleAIdx_]);
            int64_t scaleKAL1Size = this->kAL1Size_ * this->scaleAFactor_;
            if (this->kAL1Offset_ + scaleKAL1Size > this->tiling_->kSize) {
                scaleKAL1Size = this->tiling_->kSize - this->kAL1Offset_;
            }
            if (this->scaleAIdx_ == 0) {
                CopyScaleDn2Nz(this->scaleAL1Buf0_, this->x1ScaleGlobal_[this->scaleAGmOffset_], 0,
                               this->kAL1Size_ * this->scaleAFactor_ / GROUP_SIZE_32, this->mAL1Len_,
                               scaleKAL1Size / GROUP_SIZE_32, this->tiling_->matmulTiling.Ka / GROUP_SIZE_32);
            } else {
                CopyScaleDn2Nz(this->scaleAL1Buf1_, this->x1ScaleGlobal_[this->scaleAGmOffset_], 0,
                               this->kAL1Size_ * this->scaleAFactor_ / GROUP_SIZE_32, this->mAL1Len_,
                               scaleKAL1Size / GROUP_SIZE_32, this->tiling_->matmulTiling.Ka / GROUP_SIZE_32);
            }
        }
        // CopyND2NZ 函数内部包含 SetFlag<MTE2_MTE1> / WaitFlag<MTE2_MTE1> 等同步指令
        CopyND2NZ(this->curAL1BufIdx_);
    }
}

/*
 * 该函数作用为通过 IterMatmulOut 每次移动一个 baseM 或 baseN，并循环遍历 KL1，
 * 计算好 AL1 和 BL1 的搬运时刻和 index 后，调用 compute 进行计算
 */
template <typename xType, typename wType, typename biasType, typename yType, bool aTrans, bool bTrans,
          bool hasAntiQuantOffset, QuantType antiQuantType, typename scaleType, typename inputXType,
          typename inputWType, bool weightNz>
__aicore__ inline void QuantBatchMatmulV4MxKernel<xType, wType, biasType, yType, aTrans, bTrans, hasAntiQuantOffset,
                                                  antiQuantType, scaleType, inputXType, inputWType, weightNz>::Process()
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
            mmObj_.GetTensorC(this->yGlobal_[outOffset]);
#endif
        }
    }
    if ASCEND_IS_AIC {
        mmObj_.End();
    }
    this->EndSync(eventIdsMte1ToMte2);
}

template <typename xType, typename wType, typename biasType, typename yType, bool aTrans, bool bTrans,
          bool hasAntiQuantOffset, QuantType antiQuantType, typename scaleType, typename inputXType,
          typename inputWType, bool weightNz>
__aicore__ inline void
QuantBatchMatmulV4MxKernel<xType, wType, biasType, yType, aTrans, bTrans, hasAntiQuantOffset, antiQuantType, scaleType,
                           inputXType, inputWType, weightNz>::GetBL1(int64_t kFactorIdx)
{
    this->kBL1Offset_ = kFactorIdx / this->kBl1Factor_ * this->kBL1Size_;
    this->kBL1Len_ = this->Min(this->tiling_->kSize - this->kBL1Offset_, this->kBL1Size_);
    this->nBL1Offset_ = this->nBlockOffset_ + this->curNL1Idx_ * this->tiling_->matmulTiling.baseN;
    if (kFactorIdx % this->kBl1Factor_ != 0) {
        return;
    }

    if ASCEND_IS_AIV {
        // WaitForCube在CopyUb2L1内
        this->CopyUb2L1();
        // NotifyCube在CopyUb2L1内
    } else {
        if (this->tiling_->matmulTiling.isBias && kFactorIdx == 0) {
            CopyBias2L1();
        }

        if (kFactorIdx % this->scaleBFactor_ == 0) {
            this->scaleBGmOffset_ =
                this->nBL1Offset_ * (this->tiling_->matmulTiling.Kb / GROUP_SIZE_32) +
                this->kBL1Size_ * this->scaleBFactor_ * (kFactorIdx / this->scaleBFactor_) / GROUP_SIZE_32;
            WaitFlag<HardEvent::MTE1_MTE2>(this->eventIdsScaleBMte1ToMte2_[this->scaleBIdx_]);
            CopyScaleB2L1();
        }
        this->WaitForVector(this->curBL1BufIdx_);
    }
}

template <typename xType, typename wType, typename biasType, typename yType, bool aTrans, bool bTrans,
          bool hasAntiQuantOffset, QuantType antiQuantType, typename scaleType, typename inputXType,
          typename inputWType, bool weightNz>
__aicore__ inline void QuantBatchMatmulV4MxKernel<xType, wType, biasType, yType, aTrans, bTrans, hasAntiQuantOffset,
                                                  antiQuantType, scaleType, inputXType, inputWType, weightNz>::SetBias()
{
    if (this->biasIdx_ == IDX_0) {
        mmObj_.SetBias(this->biasL1Buf0_);
    } else {
        mmObj_.SetBias(this->biasL1Buf1_);
    }
}

template <typename xType, typename wType, typename biasType, typename yType, bool aTrans, bool bTrans,
          bool hasAntiQuantOffset, QuantType antiQuantType, typename scaleType, typename inputXType,
          typename inputWType, bool weightNz>
__aicore__ inline void
QuantBatchMatmulV4MxKernel<xType, wType, biasType, yType, aTrans, bTrans, hasAntiQuantOffset, antiQuantType, scaleType,
                           inputXType, inputWType, weightNz>::IterateMatmul(int64_t kFactorIdx)
{
    if ASCEND_IS_AIC {
        // 一次载入gm到L1载入，多次使用，需要有偏移
        if constexpr (aTrans) {
            // (m1,k1,k0,m0), offsetK(kBL1Size_肯定是16的倍数，所以不需要对齐) + offsetM
            this->aL1Offset_ = (kFactorIdx % this->kAl1Factor_) * this->kBL1Size_ * BLOCK_CUBE +
                               (this->curML0Idx_ % this->tiling_->matmulTiling.stepM) *
                                   this->tiling_->matmulTiling.baseM * this->CeilAlign(this->kAL1Len_, BLOCK_CUBE);
        } else {
            // (k1,m1,m0,k0), offsetM + offsetK
            this->aL1Offset_ =
                (this->curML0Idx_ % this->tiling_->matmulTiling.stepM) * this->tiling_->matmulTiling.baseM *
                    BLOCK_CUBE +
                (kFactorIdx % this->kAl1Factor_) * this->kBL1Size_ * this->CeilAlign(this->mAL1Len_, BLOCK_CUBE);
        }
        if constexpr (aTrans) {
            if constexpr (bTrans) {
                mmObj_.SetOrgShape(this->mAL1Len_, this->CeilAlign(this->nBL1Len_, BLOCK_CUBE),
                                         this->CeilAlign(this->kAL1Len_, BLOCK_CUBE), this->kBL1Len_,
                                         this->tiling_->nSize);
            } else {
                mmObj_.SetOrgShape(this->mAL1Len_, this->nBL1Len_, this->CeilAlign(this->kAL1Len_, BLOCK_CUBE),
                                         this->CeilAlign(this->kBL1Len_, BLOCK_CUBE), this->tiling_->nSize);
            }
        } else {
            if constexpr (bTrans) {
                mmObj_.SetOrgShape(this->CeilAlign(this->mAL1Len_, BLOCK_CUBE),
                                         this->CeilAlign(this->nBL1Len_, BLOCK_CUBE), this->kAL1Len_, this->kBL1Len_,
                                         this->tiling_->nSize);
            } else {
                mmObj_.SetOrgShape(this->CeilAlign(this->mAL1Len_, BLOCK_CUBE), this->nBL1Len_, this->kAL1Len_,
                                         this->CeilAlign(this->kBL1Len_, BLOCK_CUBE), this->tiling_->nSize);
            }
        }
        if (this->curAL1BufIdx_ == IDX_0) {
            mmObj_.SetTensorA(this->aL1LocalBuf0_[this->aL1Offset_]);
        } else if (this->curAL1BufIdx_ == IDX_1) {
            mmObj_.SetTensorA(this->aL1LocalBuf1_[this->aL1Offset_]);
        } else if (this->curAL1BufIdx_ == IDX_2) {
            mmObj_.SetTensorA(this->aL1LocalBuf2_[this->aL1Offset_]);
        } else {
            mmObj_.SetTensorA(this->aL1LocalBuf3_[this->aL1Offset_]);
        }
        if constexpr (bTrans) {
            // (k1,n1,n0,k0), offsetN + offsetK
            this->bL1Offset_ =
                (this->curNL0Idx_ % this->tiling_->matmulTiling.stepN) * this->tiling_->matmulTiling.baseN *
                    BLOCK_CUBE +
                (kFactorIdx % this->kBl1Factor_) * this->kAL1Size_ * this->CeilAlign(this->nBL1Len_, BLOCK_CUBE);
        } else {
            // (n1,k1,k0,n0), offsetK + offsetN
            this->bL1Offset_ = (kFactorIdx % this->kBl1Factor_) * this->kAL1Size_ * BLOCK_CUBE +
                               (this->curNL0Idx_ % this->tiling_->matmulTiling.stepN) *
                                   this->tiling_->matmulTiling.baseN * this->CeilAlign(this->kBL1Len_, BLOCK_CUBE);
        }
        if (this->curBL1BufIdx_ == IDX_0) {
            mmObj_.SetTensorB(this->bL1LocalBuf0_[this->bL1Offset_]);
        } else if (this->curBL1BufIdx_ == IDX_1) {
            mmObj_.SetTensorB(this->bL1LocalBuf1_[this->bL1Offset_]);
        } else if (this->curBL1BufIdx_ == IDX_2) {
            mmObj_.SetTensorB(this->bL1LocalBuf2_[this->bL1Offset_]);
        } else {
            mmObj_.SetTensorB(this->bL1LocalBuf3_[this->bL1Offset_]);
        }
        if constexpr (IsSameType<scaleType, AscendC::fp8_e8m0_t>::value) {
            if (this->tiling_->hasX1Scale) {
                if (this->scaleAIdx_ == IDX_0) {
                    mmObj_.SetTensorScaleA(
                        this->scaleAL1Buf0_[(this->kAL1Offset_ - (this->scaleAFactor_ * this->kAL1Size_) *
                                                                     (kFactorIdx / this->scaleAFactor_)) / 2]);
                } else {
                    mmObj_.SetTensorScaleA(
                        this->scaleAL1Buf1_[(this->kAL1Offset_ - (this->scaleAFactor_ * this->kAL1Size_) *
                                                                     (kFactorIdx / this->scaleAFactor_)) / 2]);
                }
            }
            if (this->tiling_->hasX2Scale) {
                if (this->scaleBIdx_ == IDX_0) {
                    mmObj_.SetTensorScaleB(
                        this->scaleBL1Buf0_[(this->kBL1Offset_ - (this->scaleBFactor_ * this->kBL1Size_) *
                                                                     (kFactorIdx / this->scaleBFactor_)) / 2]);
                } else {
                    mmObj_.SetTensorScaleB(
                        this->scaleBL1Buf1_[(this->kBL1Offset_ - (this->scaleBFactor_ * this->kBL1Size_) *
                                                                     (kFactorIdx / this->scaleBFactor_)) / 2]);
                }
            }
        }
        if (this->tiling_->matmulTiling.isBias) {
            SetBias();
        }
        mmObj_.SetTail(this->baseUseM_, this->baseUseN_, this->Min(this->kAL1Len_, this->kBL1Len_));
        mmObj_.Iterate(kFactorIdx != 0);
    }
}

template <typename xType, typename wType, typename biasType, typename yType, bool aTrans, bool bTrans,
          bool hasAntiQuantOffset, QuantType antiQuantType, typename scaleType, typename inputXType,
          typename inputWType, bool weightNz>
__aicore__ inline void
QuantBatchMatmulV4MxKernel<xType, wType, biasType, yType, aTrans, bTrans, hasAntiQuantOffset, antiQuantType, scaleType,
                           inputXType, inputWType, weightNz>::CopyBias2L1()
{
    AscendC::DataCopyParams dataCopyParams = {1, static_cast<uint16_t>(this->baseUseN_ * sizeof(biasType)), 0, 0};
    AscendC::DataCopyPadParams dataCopyPadParams;
    if (this->biasIdx_ == IDX_0) {
        AscendC::DataCopyPad(
            this->biasL1Buf0_,
            this->biasGlobal_[this->curNL0Idx_ * this->tiling_->matmulTiling.baseN + this->nBlockOffset_],
            dataCopyParams, dataCopyPadParams);
    } else {
        AscendC::DataCopyPad(
            this->biasL1Buf1_,
            this->biasGlobal_[this->curNL0Idx_ * this->tiling_->matmulTiling.baseN + this->nBlockOffset_],
            dataCopyParams, dataCopyPadParams);
    }
}

template <typename xType, typename wType, typename biasType, typename yType, bool aTrans, bool bTrans,
          bool hasAntiQuantOffset, QuantType antiQuantType, typename scaleType, typename inputXType,
          typename inputWType, bool weightNz>
__aicore__ inline void
QuantBatchMatmulV4MxKernel<xType, wType, biasType, yType, aTrans, bTrans, hasAntiQuantOffset, antiQuantType, scaleType,
                           inputXType, inputWType, weightNz>::CopyScaleB2L1()
{
    int64_t scaleKBL1Size = this->kBL1Size_ * this->scaleBFactor_;
    if (this->kBL1Offset_ + scaleKBL1Size > this->tiling_->kSize) {
        scaleKBL1Size = this->tiling_->kSize - this->kBL1Offset_;
    }
    if (this->scaleBIdx_ == IDX_0) {
        CopyScaleDn2Nz(this->scaleBL1Buf0_, this->x2ScaleGlobal_[this->scaleBGmOffset_], 0,
                       this->kBL1Size_ * this->scaleBFactor_ / GROUP_SIZE_32, this->nBL1Len_,
                       scaleKBL1Size / GROUP_SIZE_32, this->tiling_->matmulTiling.Kb / GROUP_SIZE_32);
    } else {
        CopyScaleDn2Nz(this->scaleBL1Buf1_, this->x2ScaleGlobal_[this->scaleBGmOffset_], 0,
                       this->kBL1Size_ * this->scaleBFactor_ / GROUP_SIZE_32, this->nBL1Len_,
                       scaleKBL1Size / GROUP_SIZE_32, this->tiling_->matmulTiling.Kb / GROUP_SIZE_32);
    }
    SetFlag<HardEvent::MTE2_MTE1>(this->curBL1BufIdx_);
    WaitFlag<HardEvent::MTE2_MTE1>(this->curBL1BufIdx_);
}

template <typename xType, typename wType, typename biasType, typename yType, bool aTrans, bool bTrans,
          bool hasAntiQuantOffset, QuantType antiQuantType, typename scaleType, typename inputXType,
          typename inputWType, bool weightNz>
__aicore__ inline void
QuantBatchMatmulV4MxKernel<xType, wType, biasType, yType, aTrans, bTrans, hasAntiQuantOffset, antiQuantType, scaleType,
                           inputXType, inputWType, weightNz>::CopyScaleDn2Nz(const LocalTensor<scaleType>& dst,
                                                                   const GlobalTensor<scaleType>& src, const int row,
                                                                   const int col, const int height, const int width,
                                                                   const int gScaleCol)
{
    Dn2NzParams dn2NzParams;
    dn2NzParams.dnNum = 1;
    dn2NzParams.dValue = height;
    dn2NzParams.nValue = this->CeilDiv(width, SCALE_COPY_GROUP_SIZE);
    dn2NzParams.srcDnMatrixStride = SCALE_COPY_DEFAULT_STRIDE;
    dn2NzParams.srcDValue = gScaleCol / SCALE_COPY_GROUP_SIZE;
    dn2NzParams.dstNzC0Stride = this->CeilDiv(col, SCALE_COPY_GROUP_SIZE);
    dn2NzParams.dstNzNStride = SCALE_COPY_DEFAULT_NS_STRIDE;
    dn2NzParams.dstNzMatrixStride = SCALE_COPY_DEFAULT_STRIDE;
    GlobalTensor<half> bf16ScaleGlobal;
    bf16ScaleGlobal.SetGlobalBuffer(((__gm__ half*)(src.GetPhyAddr())), height * width / 2);
    auto bf16ScaleLocal = dst.template ReinterpretCast<half>();
    DataCopy(bf16ScaleLocal, bf16ScaleGlobal, dn2NzParams);
}
}  // namespace QuantBatchMatmulV4
#endif  // QUANT_BATCH_MATMUL_V4_MX_H