/**
* Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
* This program is free software, you can redistribute it and/or modify it under the terms and conditions of
* CANN Open Software License Agreement Version 2.0 (the "License").
* Please refer to the License for details. You may not use this file except in compliance with the License.
* THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
* INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
* See LICENSE in the root of the software repository for the full text of the License.
*/

/*!
* \file mat_mul_sc_splitk_al1_fullload_kernel.h
* \brief Single core split K with AL1 full load kernel implementation
*/
#ifndef __OP_KERNEL_MATMUL_V3_SC_SPLITK_AL1_FULLLOAD_KERNEL_H__
#define __OP_KERNEL_MATMUL_V3_SC_SPLITK_AL1_FULLLOAD_KERNEL_H__

#include "mat_mul_sc_splitk_al1_fullload_block.h"
#include "mat_mul_base_block.h"

using namespace AscendC;
using namespace matmul;

template <class A_TYPE, class B_TYPE, class L0C_TYPE, class C_TYPE, class BIAS_TYPE,
    class BLOCK_TYPE = MatmulSingleCoreSplitKAL1FullLoadBlock,
    const MatmulConfig &MM_CFG = MM_CFG_NO_PRELOAD>
class MatMulBaseKernelSCSplitKAL1FullLoad {
public:
    __aicore__ inline MatMulBaseKernelSCSplitKAL1FullLoad() {}

    __aicore__ inline void Init(GM_ADDR aGM, GM_ADDR bGM, GM_ADDR workspaceGM, GM_ADDR biasGM,
        const MatmulTilingData *matmulTilingData, TPipe *pipe);

    __aicore__ inline void Process(GM_ADDR cGM, GM_ADDR srcAddr, TBuf<TPosition::VECCALC> &ubBuf);

    __aicore__ inline void End()
    {
        mm_.End();
    }

protected:
    BLOCK_TYPE block_;
    using A_T = typename A_TYPE::T;
    using B_T = typename B_TYPE::T;
    using C_T = typename C_TYPE::T;
    using BiasT = typename BIAS_TYPE::T;
    using A_TYPE_NEW = MatmulType<AscendC::TPosition::TSCM, A_TYPE::format, A_T, A_TYPE::isTrans>;
    MatmulImpl<A_TYPE_NEW, B_TYPE, L0C_TYPE, BIAS_TYPE, MM_CFG> mm_;

    TQue<QuePosition::A1, 1> inQueueAL1_;
    GlobalTensor<A_T> aGlobal_;
    GlobalTensor<B_T> bGlobal_;
    GlobalTensor<float> cTmpGlobal_;
    GlobalTensor<BiasT> biasGlobal_;
    TPipe *pipe_;

private:
    __aicore__ inline void InitInputs(GM_ADDR aGM, GM_ADDR bGM, GM_ADDR workspaceGM, GM_ADDR biasGM);
    __aicore__ inline void SetOrgShape();
    __aicore__ inline void CopyInAL1();
    __aicore__ inline void CastCurrentNBaseTile(GM_ADDR cGM, GM_ADDR srcAddr, TBuf<TPosition::VECCALC> &ubBuf);
    __aicore__ inline uint64_t GetInnerSingleCoreN(uint64_t innerNIndex);
    template <class B_TYPE_INNER>
    __aicore__ inline void UpdateInnerNOffset(uint64_t innerNIndex);
    __aicore__ inline void ProcessNInnerBlock(uint64_t kIndex, uint64_t innerNIndex, LocalTensor<A_T> &al1Local);
};

template <class A_TYPE, class B_TYPE, class L0C_TYPE, class C_TYPE, class BIAS_TYPE,
    class BLOCK_TYPE, const MatmulConfig &MM_CFG>
__aicore__ inline void MatMulBaseKernelSCSplitKAL1FullLoad<A_TYPE, B_TYPE, L0C_TYPE, C_TYPE, BIAS_TYPE,
    BLOCK_TYPE, MM_CFG>::Init(
    GM_ADDR aGM, GM_ADDR bGM, GM_ADDR workspaceGM, GM_ADDR biasGM,
    const MatmulTilingData *matmulTilingData, TPipe *pipe)
{
    block_.template Init<A_TYPE, B_TYPE, C_TYPE, BIAS_TYPE>(matmulTilingData);
    pipe_ = pipe;

    if ASCEND_IS_AIV {
        return;
    }

    SetAtomicNone();
    if (GetCurrentBlockIdx() >= block_.matmulTilingData_->matmulTiling.usedCoreNum) {
        return;
    }
    InitInputs(aGM, bGM, workspaceGM, biasGM);

    mm_.SetSubBlockIdx(0);
    mm_.Init(&block_.matmulTilingData_->matmulTiling, pipe_);
    SetOrgShape();

    const uint64_t innerAlignedBlock = BLOCK_BYTE_SIZE / sizeof(A_T);
    const uint64_t mDim = static_cast<uint64_t>(
        block_.matmulTilingData_->matmulTiling.baseM * block_.matmulTilingData_->matmulTiling.stepM);
    const uint64_t kAL1Dim = block_.params_.kAL1FullLoadSize;
    const uint64_t mAligned = A_TYPE::isTrans ?
        MMV3CeilAlign(mDim, innerAlignedBlock) :
        MMV3CeilAlign(mDim, static_cast<uint64_t>(BLOCK_SIZE));
    const uint64_t kAL1Aligned = A_TYPE::isTrans ?
        MMV3CeilAlign(kAL1Dim, static_cast<uint64_t>(BLOCK_SIZE)) :
        MMV3CeilAlign(kAL1Dim, innerAlignedBlock);
    pipe_->InitBuffer(inQueueAL1_, 1, mAligned * kAL1Aligned * sizeof(A_T));
}

template <class A_TYPE, class B_TYPE, class L0C_TYPE, class C_TYPE, class BIAS_TYPE,
    class BLOCK_TYPE, const MatmulConfig &MM_CFG>
__aicore__ inline void MatMulBaseKernelSCSplitKAL1FullLoad<A_TYPE, B_TYPE, L0C_TYPE, C_TYPE, BIAS_TYPE,
    BLOCK_TYPE, MM_CFG>::InitInputs(GM_ADDR aGM, GM_ADDR bGM, GM_ADDR workspaceGM, GM_ADDR biasGM)
{
    aGlobal_.SetGlobalBuffer((__gm__ A_T *)aGM,
        static_cast<uint64_t>(block_.matmulTilingData_->matmulTiling.M) *
        block_.matmulTilingData_->matmulTiling.Ka);
    bGlobal_.SetGlobalBuffer((__gm__ B_T *)bGM,
        static_cast<uint64_t>(block_.matmulTilingData_->matmulTiling.Kb) *
        block_.matmulTilingData_->matmulTiling.N);
    cTmpGlobal_.SetGlobalBuffer((__gm__ float *)workspaceGM,
        static_cast<uint64_t>(block_.matmulTilingData_->matmulTiling.M) *
        block_.matmulTilingData_->matmulTiling.N);
    biasGlobal_.SetGlobalBuffer((__gm__ BiasT *)biasGM,
        block_.matmulTilingData_->matmulTiling.N);
}

template <class A_TYPE, class B_TYPE, class L0C_TYPE, class C_TYPE, class BIAS_TYPE,
    class BLOCK_TYPE, const MatmulConfig &MM_CFG>
__aicore__ inline void MatMulBaseKernelSCSplitKAL1FullLoad<A_TYPE, B_TYPE, L0C_TYPE, C_TYPE, BIAS_TYPE,
    BLOCK_TYPE, MM_CFG>::SetOrgShape()
{
    if constexpr (A_TYPE::format == CubeFormat::NZ && B_TYPE::format == CubeFormat::NZ) {
        mm_.SetOrgShape(block_.params_.alignedOriM, block_.params_.alignedOriN,
            block_.params_.alignedKaSize, block_.params_.alignedKbSize, block_.params_.outNAlign);
    } else if constexpr (A_TYPE::format == CubeFormat::NZ) {
        mm_.SetOrgShape(block_.params_.alignedOriM, block_.matmulTilingData_->matmulTiling.N,
            block_.params_.alignedKaSize, block_.matmulTilingData_->matmulTiling.Kb,
            block_.params_.outNAlign);
    } else if constexpr (B_TYPE::format == CubeFormat::NZ) {
        mm_.SetOrgShape(block_.matmulTilingData_->matmulTiling.M, block_.params_.alignedOriN,
            block_.matmulTilingData_->matmulTiling.Ka, block_.params_.alignedKbSize,
            block_.params_.outNAlign);
    } else {
        mm_.SetOrgShape(block_.matmulTilingData_->matmulTiling.M,
            block_.matmulTilingData_->matmulTiling.N,
            block_.matmulTilingData_->matmulTiling.Ka,
            block_.matmulTilingData_->matmulTiling.Kb,
            block_.params_.outNAlign);
    }
}

template <class A_TYPE, class B_TYPE, class L0C_TYPE, class C_TYPE, class BIAS_TYPE,
    class BLOCK_TYPE, const MatmulConfig &MM_CFG>
__aicore__ inline void MatMulBaseKernelSCSplitKAL1FullLoad<A_TYPE, B_TYPE, L0C_TYPE, C_TYPE, BIAS_TYPE,
    BLOCK_TYPE, MM_CFG>::CopyInAL1()
{
    LocalTensor<A_T> al1Local = inQueueAL1_.AllocTensor<A_T>();

    uint64_t baseM = static_cast<uint64_t>(block_.matmulTilingData_->matmulTiling.baseM);
    uint64_t baseK = static_cast<uint64_t>(block_.matmulTilingData_->matmulTiling.baseK);
    uint64_t stepM = static_cast<uint64_t>(block_.matmulTilingData_->matmulTiling.stepM);

    Nd2NzParams nd2nzParams;
    nd2nzParams.ndNum = 1;
    uint64_t nDim = A_TYPE::isTrans ?
        static_cast<uint64_t>(block_.params_.currentKBlockSize) :
        baseM * stepM;
    uint64_t dDim = A_TYPE::isTrans ?
        baseM * stepM :
        static_cast<uint64_t>(block_.params_.currentKBlockSize);
    nd2nzParams.nValue = nDim;
    nd2nzParams.dValue = dDim;
    nd2nzParams.srcNdMatrixStride = 0;
    nd2nzParams.srcDValue = static_cast<uint64_t>(A_TYPE::isTrans ?
        block_.matmulTilingData_->matmulTiling.M :
        block_.matmulTilingData_->matmulTiling.Ka);
    nd2nzParams.dstNzC0Stride = MMV3CeilAlign(nDim, static_cast<uint64_t>(BLOCK_SIZE));
    nd2nzParams.dstNzNStride = 1;
    nd2nzParams.dstNzMatrixStride = 0;

    uint64_t gmOffset = block_.params_.currentKBlockStart;
    if constexpr (A_TYPE::format == CubeFormat::ND) {
        if constexpr(!A_TYPE::isTrans) {
            gmOffset = block_.params_.currentKBlockStart;
        } else {
            gmOffset = block_.params_.currentKBlockStart *
                static_cast<uint64_t>(block_.matmulTilingData_->matmulTiling.M);
        }
    }
    DataCopy(al1Local, aGlobal_[gmOffset], nd2nzParams);
    inQueueAL1_.EnQue(al1Local);
}

template <class A_TYPE, class B_TYPE, class L0C_TYPE, class C_TYPE, class BIAS_TYPE,
    class BLOCK_TYPE, const MatmulConfig &MM_CFG>
__aicore__ inline uint64_t MatMulBaseKernelSCSplitKAL1FullLoad<A_TYPE, B_TYPE, L0C_TYPE, C_TYPE, BIAS_TYPE,
    BLOCK_TYPE, MM_CFG>::GetInnerSingleCoreN(uint64_t innerNIndex)
{
    const uint64_t baseN = static_cast<uint64_t>(block_.matmulTilingData_->matmulTiling.baseN);
    const uint64_t fullN = static_cast<uint64_t>(block_.matmulTilingData_->matmulTiling.N);
    const uint64_t globalTileIdx = block_.params_.nBaseTileStartIdx + innerNIndex;
    if (globalTileIdx == block_.params_.nCnt - 1UL) {
        return fullN - (block_.params_.nCnt - 1UL) * baseN;
    }
    return baseN;
}

template <class A_TYPE, class B_TYPE, class L0C_TYPE, class C_TYPE, class BIAS_TYPE,
    class BLOCK_TYPE, const MatmulConfig &MM_CFG>
template <class B_TYPE_INNER>
__aicore__ inline void MatMulBaseKernelSCSplitKAL1FullLoad<A_TYPE, B_TYPE, L0C_TYPE, C_TYPE, BIAS_TYPE,
    BLOCK_TYPE, MM_CFG>::UpdateInnerNOffset(uint64_t innerNIndex)
{
    const uint64_t baseN = static_cast<uint64_t>(block_.matmulTilingData_->matmulTiling.baseN);
    const uint64_t nColOffset = block_.params_.coreOffsetN + innerNIndex * baseN;

    if constexpr (B_TYPE_INNER::format == CubeFormat::ND) {
        if (block_.params_.isTransposeB) {
            block_.offset_.offsetB =
                block_.params_.currentKBlockStart + nColOffset * block_.matmulTilingData_->matmulTiling.Kb;
        } else {
            block_.offset_.offsetB =
                block_.params_.currentKBlockStart * block_.matmulTilingData_->matmulTiling.N + nColOffset;
        }
    } else if constexpr (B_TYPE_INNER::format == CubeFormat::NZ) {
        if (block_.params_.isTransposeB) {
            block_.offset_.offsetB =
                block_.params_.currentKBlockStart * block_.params_.alignedOriN + nColOffset * block_.params_.c0Size;
        } else {
            block_.offset_.offsetB =
                block_.params_.currentKBlockStart * block_.params_.c0Size + nColOffset * block_.params_.alignedKbSize;
        }
    }
    block_.offset_.offsetC = nColOffset;
    block_.offset_.offsetBias = nColOffset;
}

template <class A_TYPE, class B_TYPE, class L0C_TYPE, class C_TYPE, class BIAS_TYPE,
    class BLOCK_TYPE, const MatmulConfig &MM_CFG>
__aicore__ inline void MatMulBaseKernelSCSplitKAL1FullLoad<A_TYPE, B_TYPE, L0C_TYPE, C_TYPE, BIAS_TYPE,
    BLOCK_TYPE, MM_CFG>::ProcessNInnerBlock(uint64_t kIndex, uint64_t innerNIndex, LocalTensor<A_T> &al1Local)
{
    if ASCEND_IS_AIC {
        const uint64_t innerSingleCoreN = GetInnerSingleCoreN(innerNIndex);
        mm_.SetSingleShape(block_.matmulTilingData_->matmulTiling.M,
            innerSingleCoreN,
            block_.params_.currentKBlockSize);
        mm_.SetTensorA(al1Local, block_.params_.isTransposeA);
        mm_.SetTensorB(bGlobal_[block_.offset_.offsetB], block_.params_.isTransposeB);
        if (kIndex == 0) {
            block_.params_.atomicAddFlag = false;
            if (block_.matmulTilingData_->matmulTiling.isBias) {
                mm_.SetBias(biasGlobal_[block_.offset_.offsetBias]);
            }
        } else {
            block_.params_.atomicAddFlag = true;
        }

        uint64_t actualOffsetC = block_.offset_.offsetC;
        if constexpr (sizeof(C_T) == sizeof(float)) {
            uint64_t alignedN = block_.params_.outNAlign;
            uint64_t realN = block_.matmulTilingData_->matmulTiling.N;
            if (alignedN != realN && alignedN != 0) {
                uint64_t nOff = actualOffsetC % alignedN;
                uint64_t mRow = actualOffsetC / alignedN;
                actualOffsetC = mRow * realN + nOff;
            }
        }
        mm_.IterateAll(cTmpGlobal_[actualOffsetC], block_.params_.atomicAddFlag);
        mm_.ClearBias();
    }
}

template <class A_TYPE, class B_TYPE, class L0C_TYPE, class C_TYPE, class BIAS_TYPE,
    class BLOCK_TYPE, const MatmulConfig &MM_CFG>
__aicore__ inline void MatMulBaseKernelSCSplitKAL1FullLoad<A_TYPE, B_TYPE, L0C_TYPE, C_TYPE, BIAS_TYPE,
    BLOCK_TYPE, MM_CFG>::CastCurrentNBaseTile(GM_ADDR cGM, GM_ADDR srcAddr, TBuf<TPosition::VECCALC> &ubBuf)
{
    uint64_t offset = block_.params_.coreOffsetN;
    uint64_t mRows = block_.matmulTilingData_->matmulTiling.M;
    uint64_t cols = block_.params_.curCoreN;
    uint64_t vMOffset = MMV3DivCeil(mRows, NUM_TWO);
    if (GetBlockIdx() % NUM_TWO == 1) {
        offset = offset + vMOffset * block_.matmulTilingData_->matmulTiling.N;
        vMOffset = mRows - vMOffset;
    }
    uint64_t singleSize = vMOffset * cols;
    Cast32to16V220(reinterpret_cast<__gm__ typename C_TYPE::T *>(cGM) + offset,
        reinterpret_cast<__gm__ float *>(srcAddr) + offset,
        singleSize,
        static_cast<uint32_t>(cols),
        block_.matmulTilingData_->matmulTiling.N,
        ubBuf);
    PipeBarrier<PIPE_ALL>();
}

template <class A_TYPE, class B_TYPE, class L0C_TYPE, class C_TYPE, class BIAS_TYPE,
    class BLOCK_TYPE, const MatmulConfig &MM_CFG>
__aicore__ inline void MatMulBaseKernelSCSplitKAL1FullLoad<A_TYPE, B_TYPE, L0C_TYPE, C_TYPE, BIAS_TYPE,
    BLOCK_TYPE, MM_CFG>::Process(GM_ADDR cGM, GM_ADDR srcAddr, TBuf<TPosition::VECCALC> &ubBuf)
{
    block_.InitBlockIndex();
    if ASCEND_IS_AIC {
        mm_.SetHF32(block_.params_.isHf32, 1);
    }

    if ASCEND_IS_AIC {
        for (uint64_t kIndex = 0; kIndex < block_.params_.kAL1LoopNum; ++kIndex) {
            block_.UpdateBlockParamsK(kIndex);
            CopyInAL1();
            LocalTensor<A_T> al1Local = inQueueAL1_.DeQue<A_T>();
            for (uint64_t innerNIndex = 0; innerNIndex < block_.params_.nBaseTileItersThisCore; ++innerNIndex) {
                UpdateInnerNOffset<B_TYPE>(innerNIndex);
                ProcessNInnerBlock(kIndex, innerNIndex, al1Local);
            }
            inQueueAL1_.FreeTensor(al1Local);
        }
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 220
        NotifyEvent<PIPE_FIX>(AIC_SYNC_AIV_FLAG);
#endif
        PipeBarrier<PIPE_ALL>();
    }

    if ASCEND_IS_AIV {
        WaitFlagDevLocal(AIC_SYNC_AIV_FLAG);
        CastCurrentNBaseTile(cGM, srcAddr, ubBuf);
    }

    PipeBarrier<PIPE_ALL>();
    SetAtomicNone();

    if ASCEND_IS_AIC {
        mm_.SetHF32(false, 0);
    }
}

template <class A_TYPE, class B_TYPE, class C_TYPE, class BIAS_TYPE,
    class BLOCK_TYPE = MatmulSingleCoreSplitKAL1FullLoadBlock,
    const MatmulConfig &MM_CFG = MM_CFG_NO_PRELOAD>
class MatMulSingleCoreSplitKAL1FullLoadKernel {
    struct InnerParams {
        GM_ADDR alignedworkspaceGM;
        GM_ADDR cGM;
        bool n128Align = false;
    };

public:
    __aicore__ inline MatMulSingleCoreSplitKAL1FullLoadKernel() {}
    __aicore__ inline void Init(GM_ADDR aGM, GM_ADDR bGM, GM_ADDR cGM, GM_ADDR biasGM,
        GM_ADDR offsetWGM, GM_ADDR workspaceGM, const MatmulTilingData *matmulTilingData,
        TPipe *pipe);
    __aicore__ inline void Process(uint8_t enAtomic = 0);
    __aicore__ inline void End()
    {
        mmcBaseKernel_.End();
    }

protected:
    using cType = MatmulType<C_TYPE::pos, C_TYPE::format, float, C_TYPE::isTrans>;
    MatMulBaseKernelSCSplitKAL1FullLoad<A_TYPE, B_TYPE, cType, C_TYPE, BIAS_TYPE, BLOCK_TYPE, MM_CFG> mmcBaseKernel_;

    TPipe *pipe_;
    TBuf<> ubBuf_;
    const MatmulTilingData *matmulTilingData_;
    InnerParams innerParams_;

private:
    __aicore__ inline void InitInputs(GM_ADDR aGM, GM_ADDR bGM, GM_ADDR cGM, GM_ADDR biasGM,
        GM_ADDR offsetWGM, GM_ADDR workspaceGM);
};

template <class A_TYPE, class B_TYPE, class C_TYPE, class BIAS_TYPE,
    class BLOCK_TYPE, const MatmulConfig &MM_CFG>
__aicore__ inline void MatMulSingleCoreSplitKAL1FullLoadKernel<A_TYPE, B_TYPE, C_TYPE, BIAS_TYPE,
    BLOCK_TYPE, MM_CFG>::Init(
    GM_ADDR aGM, GM_ADDR bGM, GM_ADDR cGM, GM_ADDR biasGM, GM_ADDR offsetWGM, GM_ADDR workspaceGM,
    const MatmulTilingData *matmulTilingData, TPipe *pipe)
{
    pipe_ = pipe;
    matmulTilingData_ = matmulTilingData;
    innerParams_.n128Align = (matmulTilingData_->matmulTiling.N % ALIGN_128_BYTE == 0);

    InitInputs(aGM, bGM, cGM, biasGM, offsetWGM, workspaceGM);

    if ASCEND_IS_AIV {
        using C_T = typename C_TYPE::T;
        if constexpr (sizeof(C_T) == sizeof(float)) {
            return;
        }
        if (GetBlockIdx() >= matmulTilingData_->matmulTiling.usedCoreNum * NUM_AIV_TO_AIC_RATIO) {
            return;
        }
        pipe_->InitBuffer(ubBuf_, TOTAL_UB_SIZE);
    }

    if ASCEND_IS_AIC {
        if (GetBlockIdx() >= matmulTilingData_->matmulTiling.usedCoreNum) {
            return;
        }
        using C_T = typename C_TYPE::T;
        if constexpr (sizeof(C_T) == sizeof(float)) {
            innerParams_.alignedworkspaceGM = innerParams_.cGM;
        }
    }

    mmcBaseKernel_.Init(aGM, bGM, innerParams_.alignedworkspaceGM, biasGM, matmulTilingData, pipe_);
}

template <class A_TYPE, class B_TYPE, class C_TYPE, class BIAS_TYPE,
    class BLOCK_TYPE, const MatmulConfig &MM_CFG>
__aicore__ inline void MatMulSingleCoreSplitKAL1FullLoadKernel<A_TYPE, B_TYPE, C_TYPE, BIAS_TYPE,
    BLOCK_TYPE, MM_CFG>::InitInputs(
    GM_ADDR aGM, GM_ADDR bGM, GM_ADDR cGM, GM_ADDR biasGM, GM_ADDR offsetWGM, GM_ADDR workspaceGM)
{
    innerParams_.alignedworkspaceGM = reinterpret_cast<GM_ADDR>(
        ((reinterpret_cast<uint64_t>(workspaceGM + MAX_BLOCK_NUM * DEFAULT_BLOCK_LEN * sizeof(int32_t)) + 511) / 512) * 512);
    innerParams_.cGM = cGM;
}

template <class A_TYPE, class B_TYPE, class C_TYPE, class BIAS_TYPE,
    class BLOCK_TYPE, const MatmulConfig &MM_CFG>
__aicore__ inline void MatMulSingleCoreSplitKAL1FullLoadKernel<A_TYPE, B_TYPE, C_TYPE, BIAS_TYPE,
    BLOCK_TYPE, MM_CFG>::Process(uint8_t enAtomic)
{
    using C_T = typename C_TYPE::T;
    if ASCEND_IS_AIV {
        if constexpr (sizeof(C_T) == sizeof(float)) {
            return;
        }
        if (GetBlockIdx() >= matmulTilingData_->matmulTiling.usedCoreNum * NUM_AIV_TO_AIC_RATIO) {
            return;
        }
        PipeBarrier<PIPE_ALL>();
    }

    if constexpr (sizeof(C_T) == sizeof(float)) {
        if ASCEND_IS_AIC {
            if (GetBlockIdx() >= matmulTilingData_->matmulTiling.usedCoreNum) {
                return;
            }
        }
        mmcBaseKernel_.Process(innerParams_.cGM, innerParams_.alignedworkspaceGM, ubBuf_);
        return;
    }

    if ASCEND_IS_AIC {
        if (GetBlockIdx() >= matmulTilingData_->matmulTiling.usedCoreNum) {
            return;
        }
    }

    mmcBaseKernel_.Process(innerParams_.cGM, innerParams_.alignedworkspaceGM, ubBuf_);
}

#endif // __OP_KERNEL_MATMUL_V3_SC_SPLITK_AL1_FULLLOAD_KERNEL_H__
