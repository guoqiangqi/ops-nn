/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file mat_mul_base_vector_nz2nd_kernel.h
 * \brief Matmul kernel with AIV-based NZ2ND conversion for half/bfloat16 output
 */
#ifndef __OP_KERNEL_MATMUL_V3_BASE_VECTOR_NZ2ND_KERNEL_H__
#define __OP_KERNEL_MATMUL_V3_BASE_VECTOR_NZ2ND_KERNEL_H__


#include "mat_mul_base_fixpipe_kernel.h"

using namespace AscendC;
using namespace matmul;

template <class A_TYPE, class B_TYPE, class C_TYPE, class BIAS_TYPE, class BLOCK_TYPE = MatmulBaseBlock,
    const MatmulConfig &MM_CFG = MM_CFG_NO_PRELOAD, class MM_CB = MatmulCallBackFunc<nullptr, nullptr, nullptr>>
class MatmulBaseVectorNz2NdKernel
    : public MatmulBaseFixPipeKernel<A_TYPE, B_TYPE, C_TYPE, BIAS_TYPE, BLOCK_TYPE, MM_CFG, MM_CB> {
public:
    using C_T = typename C_TYPE::T;
    __aicore__ inline MatmulBaseVectorNz2NdKernel() {}

    __aicore__ inline void Init(GM_ADDR aGM, GM_ADDR bGM, GM_ADDR cGM, GM_ADDR biasGM, GM_ADDR offsetWGM,
        GM_ADDR workspaceGM, const void *tilingData, TPipe *pipe);

    __aicore__ inline void AivNz2NdProcess(GlobalTensor<C_T> cNzGlobal, uint8_t pingPongId);

    __aicore__ inline void UpdateGlobalTensor(GM_ADDR aGM, GM_ADDR bGM, GM_ADDR cGM, GM_ADDR biasGM, GM_ADDR offsetWGM,
        GM_ADDR workspaceGM);

    __aicore__ inline void Process(uint64_t index = 0, uint8_t enAtomic = 0);
};

template <class A_TYPE, class B_TYPE, class C_TYPE, class BIAS_TYPE, class BLOCK_TYPE, const MatmulConfig &MM_CFG,
    class MM_CB>
__aicore__ inline void MatmulBaseVectorNz2NdKernel<A_TYPE, B_TYPE, C_TYPE, BIAS_TYPE, BLOCK_TYPE, MM_CFG, MM_CB>::Init(
    GM_ADDR aGM, GM_ADDR bGM, GM_ADDR cGM, GM_ADDR biasGM, GM_ADDR offsetWGM,
    GM_ADDR workspaceGM, const void *tilingData, TPipe *pipe)
{
    GetSizeC0<C_T>(this->c0Size_);
    this->block_.template Init<A_TYPE, B_TYPE, C_TYPE, BIAS_TYPE>(tilingData);
    this->pipe_ = pipe;
    this->InitInputs(aGM, bGM, cGM, biasGM);

    this->pipe_->InitBuffer(this->ubBuf_, TOTAL_UB_SIZE);

    int64_t originShapeM = this->block_.matmulTilingData_->matmulTiling.baseM;

    this->baseSize_ = this->block_.matmulTilingData_->matmulTiling.baseN *
        this->block_.matmulTilingData_->matmulTiling.baseM;

    this->tempCGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ C_T*>(workspaceGM),
                                this->baseSize_ * NUM_TWO * this->block_.matmulTilingData_->matmulTiling.usedCoreNum);

    this->mm_.SetSubBlockIdx(0);
    this->mm_.Init(&this->block_.matmulTilingData_->matmulTiling, pipe);
    this->mm_.SetUserDefInfo(reinterpret_cast<uint64_t>(tilingData));

    this->mm_.SetOrgShape(originShapeM, this->block_.params_.alignedOriN,
        this->block_.matmulTilingData_->matmulTiling.singleCoreK,
        this->block_.params_.alignedKbSize, this->block_.matmulTilingData_->matmulTiling.N);

    if (this->block_.params_.isHf32) {
        this->mm_.SetHF32(true, 1);
    } else {
        this->mm_.SetHF32(false, 0);
    }
}

template <class A_TYPE, class B_TYPE, class C_TYPE, class BIAS_TYPE, class BLOCK_TYPE, const MatmulConfig &MM_CFG,
    class MM_CB>
__aicore__ inline void MatmulBaseVectorNz2NdKernel<A_TYPE, B_TYPE, C_TYPE, BIAS_TYPE, BLOCK_TYPE, MM_CFG, MM_CB>::AivNz2NdProcess(
    GlobalTensor<C_T> cNzGlobal, uint8_t pingPongId)
{
    if ASCEND_IS_AIV {
        uint64_t mCntIndex = this->block_.params_.index / this->block_.params_.nCntUse;
        uint64_t nCntIndex = this->block_.params_.index % this->block_.params_.nCntUse;

        uint64_t mBlocks = this->block_.params_.singleCoreM;

        if (mCntIndex == this->block_.params_.mCntUse - 1) {
            mBlocks = this->block_.params_.mBaseTail;
        }

        uint64_t nBlocks = this->block_.matmulTilingData_->matmulTiling.baseN;
        this->alignedN_ = this->block_.matmulTilingData_->matmulTiling.baseN;
        if (nCntIndex == this->block_.params_.nCntUse - 1) {
            nBlocks = this->block_.params_.nBaseTail;
            this->alignedN_ = AlignUp(nBlocks, BLOCK_SIZE);
        }

        uint32_t vBlockIndex = GetBlockIdx();
        if (vBlockIndex >= (this->block_.matmulTilingData_->matmulTiling.usedCoreNum * NUM_TWO)) {
            return;
        }
        CrossCoreWaitFlag(AIV_SYNC_AIC_FLAG + pingPongId);
        LocalTensor<C_T> ubTensor = this->ubBuf_.template Get<C_T>();
        uint64_t cDtypeSize = sizeof(C_T);

        uint64_t ubProcessMNum = min(MMV3CeilAlign(mBlocks / NUM_TWO, this->c0Size_),
                static_cast<uint64_t>(mBlocks));

        int64_t subIdx = GetSubBlockIdx();
        uint64_t srcGmOffset = 0UL;
        uint64_t dstGmOffset = 0UL;

        if (subIdx == 1) {
            srcGmOffset = ubProcessMNum * ALIGNED_H;
            dstGmOffset = ubProcessMNum * this->block_.matmulTilingData_->matmulTiling.N;
            ubProcessMNum = mBlocks - ubProcessMNum;
        }

        if (ubProcessMNum == 0UL) {
            //补充同步信号
            WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(AIV_DB_SYNC_FLAG + pingPongId));
            CrossCoreSetFlag<0x2, PIPE_MTE2>(AIC_SYNC_AIV_FLAG + pingPongId);
            SetFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(AIV_DB_SYNC_FLAG + pingPongId));
            return;
        }
        uint64_t ndOffset = (TOTAL_UB_SIZE >> 2) / cDtypeSize;
        uint64_t pingpongOffset = (TOTAL_UB_SIZE >> 1) / cDtypeSize;

        LocalTensor<C_T> tensorNZ = ubTensor[pingPongId * pingpongOffset];
        LocalTensor<C_T> tensorND = ubTensor[pingPongId * pingpongOffset + ndOffset];

        WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(AIV_DB_SYNC_FLAG + pingPongId));
        if(std::is_same_v<C_T, bfloat16_t> || std::is_same_v<C_T, half>) {
            Nz2NdCopyInWithNz<C_T>(tensorNZ, cNzGlobal[srcGmOffset], ubProcessMNum, pingPongId,
                this->alignedN_, this->block_.matmulTilingData_->matmulTiling.baseM);
            CrossCoreSetFlag<0x2, PIPE_MTE2>(AIC_SYNC_AIV_FLAG + pingPongId);
            Nz2NdMulsAndGatherMask<C_T>(tensorND, tensorNZ, ubProcessMNum, pingPongId,
                this->alignedN_, this->c0Size_, nBlocks, this->params_);
            this->UpdateOffsetC(true);

            DataCopyExtParams dataCopyExtParams;
            dataCopyExtParams.blockCount = ubProcessMNum;
            dataCopyExtParams.blockLen = static_cast<uint32_t>(nBlocks * sizeof(C_T));
            dataCopyExtParams.srcStride = 0;
            dataCopyExtParams.dstStride = (this->block_.matmulTilingData_->matmulTiling.N - nBlocks) * sizeof(C_T);
            dataCopyExtParams.rsv = 0;
            DataCopyPad(this->cGlobal_[this->block_.offset_.offsetC + dstGmOffset], tensorND, dataCopyExtParams);
        }else{
            CrossCoreSetFlag<0x2, PIPE_MTE2>(AIC_SYNC_AIV_FLAG + pingPongId);
        }
        SetFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(AIV_DB_SYNC_FLAG + pingPongId));
    }
}


template <class A_TYPE, class B_TYPE, class C_TYPE, class BIAS_TYPE, class BLOCK_TYPE, const MatmulConfig &MM_CFG,
    class MM_CB>
__aicore__ inline void MatmulBaseVectorNz2NdKernel<A_TYPE, B_TYPE, C_TYPE, BIAS_TYPE, BLOCK_TYPE, MM_CFG,
    MM_CB>::UpdateGlobalTensor(GM_ADDR aGM, GM_ADDR bGM, GM_ADDR cGM, GM_ADDR biasGM, GM_ADDR offsetWGM,
    GM_ADDR workspaceGM)
{
    this->InitInputs(aGM, bGM, cGM, biasGM);
}


template <class A_TYPE, class B_TYPE, class C_TYPE, class BIAS_TYPE, class BLOCK_TYPE, const MatmulConfig &MM_CFG,
    class MM_CB>
__aicore__ inline void MatmulBaseVectorNz2NdKernel<A_TYPE, B_TYPE, C_TYPE, BIAS_TYPE, BLOCK_TYPE, MM_CFG, MM_CB>::Process(
    uint64_t index, uint8_t enAtomic)
{
    int8_t pingPongId = 0;
    bool aicNeedWaitAiv = false;

    GlobalTensor<C_T> tempCGlobal = this->tempCGlobal_;

    bool reverse = true;
    for (uint64_t mTileIndex = 0; mTileIndex < this->block_.params_.mTileCntL2; mTileIndex++) {
        reverse = !reverse;
        for (uint64_t nTileIndexTemp = 0; nTileIndexTemp < this->block_.params_.nTileCntL2; nTileIndexTemp++) {
            uint64_t nTileIndex = reverse ? (this->block_.params_.nTileCntL2 - nTileIndexTemp - 1) : nTileIndexTemp;
            this->block_.UpdateBlockCnt(mTileIndex, nTileIndex);
            this->block_.InitBlockIndex(index);
            SetFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(AIV_DB_SYNC_FLAG));
            SetFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(AIV_DB_SYNC_FLAG + 1));
            for (uint64_t j = 0; j < this->block_.params_.realRound; j++) {
                tempCGlobal = this->tempCGlobal_[this->baseSize_ * (GetCurrentBlockIdx() * 2 + pingPongId)];
                if (this->block_.params_.rowOrder == 0) {
                    this->block_.UpdateBasicIndex(j);
                }
                if (this->block_.params_.index < this->block_.params_.totalTileCnt) {
                    this->block_.UpdateBlockParams(mTileIndex, nTileIndex);

                    this->block_.template CalcGMOffset<A_TYPE, B_TYPE, C_TYPE, BIAS_TYPE>(mTileIndex, nTileIndex);
                    this->AicProcess(tempCGlobal, enAtomic, aicNeedWaitAiv, pingPongId);
                    AivNz2NdProcess(tempCGlobal, pingPongId);

                    aicNeedWaitAiv = aicNeedWaitAiv || bool(pingPongId);
                    pingPongId = (pingPongId + 1) & 1;

                }
                this->block_.UpdateBlockIndex();
            }
            WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(AIV_DB_SYNC_FLAG));
            WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(AIV_DB_SYNC_FLAG + 1));
        }
    }

    if (this->block_.params_.isHf32) {
        this->mm_.SetHF32(false, 0);
    }
    PipeBarrier<PIPE_ALL>();
    return;
}
#endif // __OP_KERNEL_MATMUL_V3_BASE_VECTOR_NZ2ND_KERNEL_H__
