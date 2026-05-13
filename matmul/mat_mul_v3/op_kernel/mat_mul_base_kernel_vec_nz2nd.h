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
 * \brief
 */
#ifndef __OP_KERNEL_MATMUL_V3_BASE_VECTOR_NZ2ND_KERNEL_H__
#define __OP_KERNEL_MATMUL_V3_BASE_VECTOR_NZ2ND_KERNEL_H__


#include "mat_mul_base_block.h"

using namespace AscendC;
using namespace matmul;

const uint8_t AIV_SYNC_FLAG = 0x2;

template <class A_TYPE, class B_TYPE, class C_TYPE, class BIAS_TYPE, class BLOCK_TYPE = MatmulBaseBlock,
    const MatmulConfig &MM_CFG = MM_CFG_NO_PRELOAD, class MM_CB = MatmulCallBackFunc<nullptr, nullptr, nullptr>>
class MatmulBaseVectorNz2NdKernel {
public:
    using C_T = typename C_TYPE::T;
    __aicore__ inline MatmulBaseVectorNz2NdKernel() {}

    __aicore__ inline void InitInputs(GM_ADDR aGM, GM_ADDR bGM, GM_ADDR cGM, GM_ADDR biasGM);
    __aicore__ inline void SetOrgShape();

    __aicore__ inline void Init(GM_ADDR aGM, GM_ADDR bGM, GM_ADDR cGM, GM_ADDR biasGM, GM_ADDR offsetWGM,
        GM_ADDR workspaceGM, const void *tilingData, TPipe *pipe);

    __aicore__ inline void AicProcess(GlobalTensor<C_T>& cTensor, uint8_t enAtomic, bool aicNeedWaitAiv,
        uint8_t pingPongId);
    
    __aicore__ inline void AivNz2NdProcess(GlobalTensor<C_T> cNzGlobal, uint8_t pingPongId);
    __aicore__ inline void CopyInWithNz(LocalTensor<C_T> tensorNz, GlobalTensor<C_T> cNzGlobal, uint64_t ubProcessM,
        uint8_t pingPongId, uint64_t mBlocks);

    __aicore__ inline void Nz2NdAndGatherMask(LocalTensor<C_T> tensorND, LocalTensor<C_T> tensorNZ, uint64_t ubProcessM,
                                              uint8_t pingPongId, uint64_t nBlocks);

    __aicore__ inline void UpdateOffsetC(bool isNd);

    __aicore__ inline void UpdateGlobalTensor(GM_ADDR aGM, GM_ADDR bGM, GM_ADDR cGM, GM_ADDR biasGM, GM_ADDR offsetWGM,
        GM_ADDR workspaceGM);

    __aicore__ inline void Process(uint64_t index = 0, uint8_t enAtomic = 0);
    __aicore__ inline void End()
    {
        mm_.End();
    }
    __aicore__ inline const BLOCK_TYPE GetBlock()
    {
        return block_;
    }

protected:
    BLOCK_TYPE block_;
#if (defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003 || __NPU_ARCH__ == 3113))
    using C_HALF_TYPE = MatmulType<AscendC::TPosition::VECIN, C_TYPE::format, half>;
    MatmulImpl<A_TYPE, B_TYPE, C_HALF_TYPE, BIAS_TYPE, MM_CFG, MM_CB> mm_;
    TQue<QuePosition::VECIN, 1> cLocalHalfQue;
    TQue<QuePosition::VECOUT, 1> cLocalFloatQue;
#else
    MatmulImpl<A_TYPE, B_TYPE, C_TYPE, BIAS_TYPE, MM_CFG, MM_CB> mm_;
#endif
    using A_T = typename A_TYPE::T;
    using B_T = typename B_TYPE::T;
    
    using BiasT = typename BIAS_TYPE::T;
    GlobalTensor<A_T> aGlobal_;
    GlobalTensor<B_T> bGlobal_;
    GlobalTensor<C_T> cGlobal_;
    GlobalTensor<BiasT> biasGlobal_;
    TPipe *pipe_;
    TBuf<> ubBuf_;

    GlobalTensor<C_T> tempCGlobal_;
    GatherMaskParams params_;
    uint64_t baseSize_ = 0UL;
    uint64_t alignedN_ = 0UL;
    uint64_t c0Size_ = BLOCK_SIZE;
};

template <class A_TYPE, class B_TYPE, class C_TYPE, class BIAS_TYPE, class BLOCK_TYPE, const MatmulConfig &MM_CFG,
    class MM_CB>
__aicore__ inline void MatmulBaseVectorNz2NdKernel<A_TYPE, B_TYPE, C_TYPE, BIAS_TYPE, BLOCK_TYPE, MM_CFG, MM_CB>::Init(GM_ADDR aGM,
    GM_ADDR bGM, GM_ADDR cGM, GM_ADDR biasGM, GM_ADDR offsetWGM, GM_ADDR workspaceGM, const void *tilingData,
    TPipe *pipe)
{
    GetSizeC0<C_T>(c0Size_);
    uint64_t cDtypeSize = sizeof(C_T);
    block_.template Init<A_TYPE, B_TYPE, C_TYPE, BIAS_TYPE>(tilingData);
    pipe_ = pipe;
    InitInputs(aGM, bGM, cGM, biasGM);

    pipe_->InitBuffer(ubBuf_, TOTAL_UB_SIZE);

    int64_t originShapeM = 0;

    originShapeM = block_.matmulTilingData_->matmulTiling.baseM;

    baseSize_ = block_.matmulTilingData_->matmulTiling.baseN * block_.matmulTilingData_->matmulTiling.baseM;

    tempCGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ C_T*>(workspaceGM),
                                baseSize_ * NUM_TWO * block_.matmulTilingData_->matmulTiling.usedCoreNum);

    mm_.SetSubBlockIdx(0);
    mm_.Init(&block_.matmulTilingData_->matmulTiling, pipe);
    mm_.SetUserDefInfo(reinterpret_cast<uint64_t>(tilingData));

    mm_.SetOrgShape(originShapeM, block_.params_.alignedOriN, block_.matmulTilingData_->matmulTiling.singleCoreK,
            block_.params_.alignedKbSize, block_.matmulTilingData_->matmulTiling.N);

    if (block_.params_.isHf32) {
        mm_.SetHF32(true, 1);
    } else {
        mm_.SetHF32(false, 0);
    }
}

template <class A_TYPE, class B_TYPE, class C_TYPE, class BIAS_TYPE, class BLOCK_TYPE, const MatmulConfig& MM_CFG,
          class MM_CB>
__aicore__ inline void MatmulBaseVectorNz2NdKernel<A_TYPE, B_TYPE, C_TYPE, BIAS_TYPE, BLOCK_TYPE, MM_CFG, MM_CB>::AicProcess(
    GlobalTensor<typename C_TYPE::T>& cTensor, uint8_t enAtomic, bool aicNeedWaitAiv, uint8_t pingPongId)
{
    if ASCEND_IS_AIC {
        mm_.SetSingleShape(block_.params_.singleCoreM, block_.params_.singleCoreN,
                           block_.matmulTilingData_->matmulTiling.singleCoreK);
        mm_.SetTensorA(aGlobal_[block_.offset_.offsetA], A_TYPE::isTrans);
        mm_.SetTensorB(bGlobal_[block_.offset_.offsetB], B_TYPE::isTrans);
        if (block_.matmulTilingData_->matmulTiling.isBias) {
            mm_.SetBias(biasGlobal_[block_.offset_.offsetBias]);
        }
        mm_.Iterate();
        if (aicNeedWaitAiv) {
            CrossCoreWaitFlag(0x6 + pingPongId);
        }
        
        mm_.GetTensorC(cTensor, enAtomic);

#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 220
        CrossCoreSetFlag<0x2, PIPE_FIX>(0x4 + pingPongId);
#endif
    }
}

template <class A_TYPE, class B_TYPE, class C_TYPE, class BIAS_TYPE, class BLOCK_TYPE, const MatmulConfig& MM_CFG,
          class MM_CB>
__aicore__ inline void MatmulBaseVectorNz2NdKernel<A_TYPE, B_TYPE, C_TYPE, BIAS_TYPE, BLOCK_TYPE, MM_CFG, MM_CB>::CopyInWithNz(
    LocalTensor<C_T> tensorNZ, GlobalTensor<C_T> cNzGlobal, uint64_t ubProcessM, uint8_t pingPongId, uint64_t mBlocks)
{
    // AIV cNzGlobal start address has updated
    size_t NfractualNum = alignedN_ / BLOCK_SIZE;

    DataCopyParams copyParams;
    copyParams.blockCount = NfractualNum;
    copyParams.blockLen = ubProcessM;
    copyParams.srcStride = block_.matmulTilingData_->matmulTiling.baseM - ubProcessM;
    copyParams.dstStride = 0;
    DataCopy(tensorNZ, cNzGlobal, copyParams);

    SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(pingPongId));
    WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(pingPongId));
}

template <class A_TYPE, class B_TYPE, class C_TYPE, class BIAS_TYPE, class BLOCK_TYPE, const MatmulConfig& MM_CFG,
          class MM_CB>
__aicore__ inline void MatmulBaseVectorNz2NdKernel<A_TYPE, B_TYPE, C_TYPE, BIAS_TYPE, BLOCK_TYPE, MM_CFG, MM_CB>::UpdateOffsetC(
    bool isNd)
{
    uint64_t mCntIndex = block_.params_.index / block_.params_.nCntUse;
    uint64_t nCntIndex = block_.params_.index % block_.params_.nCntUse;
    if (isNd) {
        block_.offset_.offsetC =
            (nCntIndex * block_.matmulTilingData_->matmulTiling.singleCoreN +
             mCntIndex * block_.matmulTilingData_->matmulTiling.singleCoreM *
                 block_.matmulTilingData_->matmulTiling.N +
             (block_.params_.mTileAddrOffset * block_.matmulTilingData_->matmulTiling.N +
              block_.params_.nTileAddrOffset));
    } else {
        block_.offset_.offsetC =
            (nCntIndex * block_.matmulTilingData_->matmulTiling.singleCoreN *
                 block_.matmulTilingData_->matmulTiling.M +
             mCntIndex * block_.matmulTilingData_->matmulTiling.singleCoreM * BLOCK_SIZE +
             (block_.params_.mTileAddrOffset * BLOCK_SIZE +
              block_.params_.nTileAddrOffset * block_.matmulTilingData_->matmulTiling.M));
    }
}

template <class A_TYPE, class B_TYPE, class C_TYPE, class BIAS_TYPE, class BLOCK_TYPE, const MatmulConfig& MM_CFG,
          class MM_CB>
__aicore__ inline void MatmulBaseVectorNz2NdKernel<A_TYPE, B_TYPE, C_TYPE, BIAS_TYPE, BLOCK_TYPE, MM_CFG, MM_CB>::Nz2NdAndGatherMask(
            LocalTensor<C_T> tensorND, LocalTensor<C_T> tensorNZ, uint64_t ubProcessM, uint8_t pingPongId, uint64_t nBlocks)
{
    size_t NfractalNum = alignedN_ / BLOCK_SIZE;
    uint8_t repeatTimes = MMV3DivCeil(ubProcessM, 8); // ub calc 8 row every repeat
    uint64_t mask[2] = {UINT64_MAX, UINT64_MAX};
    UnaryRepeatParams mulsRepeatParams;

    mulsRepeatParams.srcBlkStride = 1;
    mulsRepeatParams.dstBlkStride = alignedN_ / c0Size_;
    mulsRepeatParams.dstRepStride = alignedN_ / NUM_TWO;
    mulsRepeatParams.srcRepStride = 8;

    if constexpr (std::is_same_v<typename C_TYPE::T, half>) {
        for (size_t inLoop = 0; inLoop < NfractalNum; inLoop++) {
            Muls(tensorND[inLoop * BLOCK_SIZE], tensorNZ[inLoop * ubProcessM * BLOCK_SIZE], static_cast<half>(1.0), mask,
                repeatTimes, mulsRepeatParams);
        }
    } else if constexpr (std::is_same_v<typename C_TYPE::T, bfloat16_t>) {
        LocalTensor<half> tensorNDInterpretCast = tensorND.template ReinterpretCast<half>();
        LocalTensor<half> tensorNZInterpretCast = tensorNZ.template ReinterpretCast<half>();
        for (size_t inLoop = 0; inLoop < NfractalNum; inLoop++) {
            Muls(tensorNDInterpretCast[inLoop * BLOCK_SIZE], tensorNZInterpretCast[inLoop * ubProcessM * BLOCK_SIZE], static_cast<half>(1.0), mask,
                repeatTimes, mulsRepeatParams);
        }
    }

    PipeBarrier<PIPE_V>();
    // GatherMask
    uint64_t rsvdCnt = 0;
    params_.src0BlockStride = 1;
    params_.src0RepeatStride = alignedN_ / c0Size_;
    params_.src1RepeatStride = 0;

    params_.repeatTimes = ubProcessM;

    GatherMask(tensorND, tensorND, 7, true, nBlocks, params_, rsvdCnt);

    SetFlag<HardEvent::V_MTE3>(static_cast<event_t>(pingPongId));
    WaitFlag<HardEvent::V_MTE3>(static_cast<event_t>(pingPongId));
}

template <class A_TYPE, class B_TYPE, class C_TYPE, class BIAS_TYPE, class BLOCK_TYPE, const MatmulConfig& MM_CFG,
          class MM_CB>
__aicore__ inline void MatmulBaseVectorNz2NdKernel<A_TYPE, B_TYPE, C_TYPE, BIAS_TYPE, BLOCK_TYPE, MM_CFG, MM_CB>::AivNz2NdProcess(
    GlobalTensor<C_T> cNzGlobal, uint8_t pingPongId)
{
    if ASCEND_IS_AIV {
        uint64_t mCntIndex = block_.params_.index / block_.params_.nCntUse;
        uint64_t nCntIndex = block_.params_.index % block_.params_.nCntUse;

        uint64_t mBlocks = block_.params_.singleCoreM;

        if (mCntIndex == block_.params_.mCntUse - 1) {
            mBlocks = block_.matmulTilingData_->matmulTiling.M % block_.params_.singleCoreM == 0 ?
                block_.params_.singleCoreM :
                block_.params_.mBaseTail;
        }

        uint64_t nBlocks = block_.params_.singleCoreN;
        alignedN_ = block_.params_.singleCoreN;
        if (nCntIndex == block_.params_.nCntUse - 1) {
            nBlocks = block_.matmulTilingData_->matmulTiling.N % block_.params_.singleCoreN == 0 ?
                block_.params_.singleCoreN :
                block_.params_.nBaseTail;
            alignedN_ = AlignUp(nBlocks, BLOCK_SIZE);
        }

        uint32_t vBlockIndex = GetBlockIdx();
        if (vBlockIndex >= (block_.matmulTilingData_->matmulTiling.usedCoreNum * NUM_TWO)) {
            return;
        }
        CrossCoreWaitFlag(0x4 + pingPongId);
        LocalTensor<C_T> ubTensor = ubBuf_.template Get<C_T>();
        uint64_t cDtypeSize = sizeof(C_T);

        uint64_t ubProcessMNum = min(MMV3CeilAlign(mBlocks / NUM_TWO, c0Size_),
                static_cast<uint64_t>(mBlocks));


        int64_t subIdx = GetSubBlockIdx();
        uint64_t srcGmOffset = 0UL;
        uint64_t dstGmOffset = 0UL;

        if (subIdx == 1) {
            srcGmOffset = ubProcessMNum * ALIGNED_H; // for aiv 1 offset
            dstGmOffset = ubProcessMNum * block_.matmulTilingData_->matmulTiling.N;
            ubProcessMNum = block_.params_.singleCoreM - ubProcessMNum;
        }

        if (ubProcessMNum == 0UL) {
            return;
        }
        uint64_t ndOffset = (TOTAL_UB_SIZE >> 2) / cDtypeSize;
        uint64_t pingpongOffset = (TOTAL_UB_SIZE >> 1) / cDtypeSize;

        size_t NfractalNum = alignedN_ / ALIGNED_H;

        LocalTensor<C_T> tensorNZ = ubTensor[pingPongId * pingpongOffset];
        LocalTensor<C_T> tensorND = ubTensor[pingPongId * pingpongOffset + ndOffset];

        WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(AIV_SYNC_FLAG + pingPongId));
        if(std::is_same_v<typename C_TYPE::T, bfloat16_t> || std::is_same_v<typename C_TYPE::T, half>) {
            CopyInWithNz(tensorNZ, cNzGlobal[srcGmOffset], ubProcessMNum, pingPongId, mBlocks);
            CrossCoreSetFlag<0x2, PIPE_MTE2>(0x6 + pingPongId); // 通知AIC MTE2可进行搬运
            Nz2NdAndGatherMask(tensorND, tensorNZ, ubProcessMNum, pingPongId, nBlocks);
            UpdateOffsetC(true);

            DataCopyExtParams dataCopyExtParams;
            dataCopyExtParams.blockCount = ubProcessMNum;
            dataCopyExtParams.blockLen = static_cast<uint32_t>(nBlocks * sizeof(C_T));
            dataCopyExtParams.srcStride = 0;
            dataCopyExtParams.dstStride = (block_.matmulTilingData_->matmulTiling.N - nBlocks) * sizeof(C_T);
            dataCopyExtParams.rsv = 0;
            DataCopyPad(cGlobal_[block_.offset_.offsetC + dstGmOffset], tensorND, dataCopyExtParams);
        }
        SetFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(AIV_SYNC_FLAG + pingPongId));
    }
}


template <class A_TYPE, class B_TYPE, class C_TYPE, class BIAS_TYPE, class BLOCK_TYPE, const MatmulConfig &MM_CFG,
    class MM_CB>
__aicore__ inline void MatmulBaseVectorNz2NdKernel<A_TYPE, B_TYPE, C_TYPE, BIAS_TYPE, BLOCK_TYPE, MM_CFG, MM_CB>::InitInputs(
    GM_ADDR aGM, GM_ADDR bGM, GM_ADDR cGM, GM_ADDR biasGM)
{
    using A_T = typename A_TYPE::T;
    using B_T = typename B_TYPE::T;
    using C_T = typename C_TYPE::T;
    using BiasT = typename BIAS_TYPE::T;
    aGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ A_T *>(aGM),
        static_cast<uint64_t>(block_.matmulTilingData_->matmulTiling.M) * block_.matmulTilingData_->matmulTiling.Ka);
    bGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ B_T *>(bGM),
        static_cast<uint64_t>(block_.matmulTilingData_->matmulTiling.Kb) * block_.matmulTilingData_->matmulTiling.N);
    cGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ C_T *>(cGM),
        static_cast<uint64_t>(block_.matmulTilingData_->matmulTiling.M) * block_.matmulTilingData_->matmulTiling.N);
    biasGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ BiasT *>(biasGM), block_.matmulTilingData_->matmulTiling.N);
    SetL2CacheEnable(block_.matmulTilingData_->l2cacheUseInfo, aGlobal_, bGlobal_, cGlobal_, biasGlobal_);
}

template <class A_TYPE, class B_TYPE, class C_TYPE, class BIAS_TYPE, class BLOCK_TYPE, const MatmulConfig &MM_CFG,
    class MM_CB>
__aicore__ inline void MatmulBaseVectorNz2NdKernel<A_TYPE, B_TYPE, C_TYPE, BIAS_TYPE, BLOCK_TYPE, MM_CFG, MM_CB>::SetOrgShape()
{
    if constexpr (A_TYPE::format == CubeFormat::NZ && B_TYPE::format == CubeFormat::NZ) {
        mm_.SetOrgShape(block_.params_.alignedOriM, block_.params_.alignedOriN, block_.params_.alignedKaSize,
            block_.params_.alignedKbSize, block_.matmulTilingData_->matmulTiling.N);
    }
}


template <class A_TYPE, class B_TYPE, class C_TYPE, class BIAS_TYPE, class BLOCK_TYPE, const MatmulConfig &MM_CFG,
    class MM_CB>
__aicore__ inline void MatmulBaseVectorNz2NdKernel<A_TYPE, B_TYPE, C_TYPE, BIAS_TYPE, BLOCK_TYPE, MM_CFG,
    MM_CB>::UpdateGlobalTensor(GM_ADDR aGM, GM_ADDR bGM, GM_ADDR cGM, GM_ADDR biasGM, GM_ADDR offsetWGM,
    GM_ADDR workspaceGM)
{
    InitInputs(aGM, bGM, cGM, biasGM);
}


template <class A_TYPE, class B_TYPE, class C_TYPE, class BIAS_TYPE, class BLOCK_TYPE, const MatmulConfig &MM_CFG,
    class MM_CB>
__aicore__ inline void MatmulBaseVectorNz2NdKernel<A_TYPE, B_TYPE, C_TYPE, BIAS_TYPE, BLOCK_TYPE, MM_CFG, MM_CB>::Process(
    uint64_t index, uint8_t enAtomic)
{
    int8_t pingPongId = 0;
    bool aicNeedWaitAiv = false;
    
    GlobalTensor<C_T> tempCGlobal = tempCGlobal_;

    bool reverse = true;
    for (uint64_t mTileIndex = 0; mTileIndex < block_.params_.mTileCntL2; mTileIndex++) {
        reverse = !reverse;
        for (uint64_t nTileIndexTemp = 0; nTileIndexTemp < block_.params_.nTileCntL2; nTileIndexTemp++) {
            uint64_t nTileIndex = reverse ? (block_.params_.nTileCntL2 - nTileIndexTemp - 1) : nTileIndexTemp;
            block_.UpdateBlockCnt(mTileIndex, nTileIndex);
            block_.InitBlockIndex(index);
            SetFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(AIV_SYNC_FLAG));
            SetFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(AIV_SYNC_FLAG + 1));
            for (uint64_t j = 0; j < block_.params_.realRound; j++) {
                tempCGlobal = tempCGlobal_[baseSize_ * (GetCurrentBlockIdx() * 2 + pingPongId)];
                if (block_.params_.rowOrder == 0) {
                    block_.UpdateBasicIndex(j); // 使能错位分核更新Index
                }
                if (block_.params_.index < block_.params_.totalTileCnt) {
                    block_.UpdateBlockParams(mTileIndex, nTileIndex);

                    block_.template CalcGMOffset<A_TYPE, B_TYPE, C_TYPE, BIAS_TYPE>(mTileIndex, nTileIndex);
                    AicProcess(tempCGlobal, enAtomic, aicNeedWaitAiv, pingPongId);

                    AivNz2NdProcess(tempCGlobal, pingPongId);

                    aicNeedWaitAiv = aicNeedWaitAiv || bool(pingPongId);
                    pingPongId = (pingPongId + 1) & 1;

                }
                block_.UpdateBlockIndex();
            }
            WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(AIV_SYNC_FLAG));
            WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(AIV_SYNC_FLAG + 1));
        }
    }

    if (block_.params_.isHf32) {
        mm_.SetHF32(false, 0);
    }
    PipeBarrier<PIPE_ALL>();
    return;
}
#endif // __OP_KERNEL_MATMUL_V3_BASE_VECTOR_NZ2ND_KERNEL_H__
