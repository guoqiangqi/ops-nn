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

template <class A_TYPE, class B_TYPE, class L0C_TYPE, class OUTPUT_TYPE, class BIAS_TYPE,
    class BLOCK_TYPE = MatmulSingleCoreSplitKAL1FullLoadBlock,
    const MatmulConfig &MM_CFG = MM_CFG_PRELOAD_MK>
class MatMulBaseKernelSCSplitKAL1FullLoad {
public:
    __aicore__ inline MatMulBaseKernelSCSplitKAL1FullLoad() {}

    __aicore__ inline void Init(GM_ADDR aGM, GM_ADDR bGM, GM_ADDR cGM, GM_ADDR biasGM,
        GM_ADDR offsetWGM, GM_ADDR workspaceGM, const MatmulTilingData *matmulTilingData,
        TPipe *pipe);

    __aicore__ inline void Process(GM_ADDR cGM, GM_ADDR srcAddr, TBuf<TPosition::VECCALC> &ubBuf);

    __aicore__ inline void End()
    {
        mm_.End();
    }

protected:
    BLOCK_TYPE block_;
    using A_T = typename A_TYPE::T;
    using B_T = typename B_TYPE::T;
    using C_T = typename L0C_TYPE::T;
    using BiasT = typename BIAS_TYPE::T;
    using A_TYPE_NEW = MatmulType<AscendC::TPosition::TSCM, A_TYPE::format, A_T, A_TYPE::isTrans>;
    MatmulImpl<A_TYPE_NEW, B_TYPE, L0C_TYPE, BIAS_TYPE, MM_CFG> mm_;

    TQue<QuePosition::A1, 1> InQueueAL1_;
    GlobalTensor<A_T> aGlobal_;
    GlobalTensor<B_T> bGlobal_;
    GlobalTensor<C_T> cGlobal_;
    GlobalTensor<BiasT> biasGlobal_;
    TPipe *pipe_;
    bool n128AlignFlag_ = false;

private:
    __aicore__ inline void InitInputs(GM_ADDR aGM, GM_ADDR bGM, GM_ADDR cGM, GM_ADDR biasGM,
        GM_ADDR workspaceGM);
    __aicore__ inline void SetOrgShape();
    __aicore__ inline void CopyInAL1(uint64_t kIndex);
    __aicore__ inline void ProcessKBlock(uint64_t kIndex, GM_ADDR cGM, GM_ADDR srcAddr,
        TBuf<TPosition::VECCALC> &ubBuf);
};

template <class A_TYPE, class B_TYPE, class L0C_TYPE, class OUTPUT_TYPE, class BIAS_TYPE,
    class BLOCK_TYPE, const MatmulConfig &MM_CFG>
__aicore__ inline void MatMulBaseKernelSCSplitKAL1FullLoad<A_TYPE, B_TYPE, L0C_TYPE, OUTPUT_TYPE,
    BIAS_TYPE, BLOCK_TYPE, MM_CFG>::Init(
    GM_ADDR aGM, GM_ADDR bGM, GM_ADDR cGM, GM_ADDR biasGM, GM_ADDR offsetWGM, GM_ADDR workspaceGM,
    const MatmulTilingData *matmulTilingData, TPipe *pipe)
{
    block_.template Init<A_TYPE, B_TYPE, L0C_TYPE, BIAS_TYPE>(matmulTilingData);
    n128AlignFlag_ = (block_.matmulTilingData_->matmulTiling.N % ALIGN_128_BYTE == 0);

    if ASCEND_IS_AIV {
        return;
    }
    SetAtomicNone();
    if (GetCurrentBlockIdx() >= block_.matmulTilingData_->matmulTiling.usedCoreNum) {
        return;
    }
    pipe_ = pipe;
    InitInputs(aGM, bGM, cGM, biasGM, workspaceGM);

    mm_.SetSubBlockIdx(0);
    PRELOAD(4);
    mm_.Init(&block_.matmulTilingData_->matmulTiling, pipe_);
    SetOrgShape();

    uint64_t innerAlignedBlock = BLOCK_BYTE_SIZE / sizeof(A_T);
    uint64_t mAligned = A_TYPE::isTrans ?
        MMV3CeilAlign(static_cast<uint64_t>(block_.matmulTilingData_->matmulTiling.M), innerAlignedBlock) :
        MMV3CeilAlign(static_cast<uint64_t>(block_.matmulTilingData_->matmulTiling.M), BLOCK_SIZE);
    uint64_t kAL1Aligned = A_TYPE::isTrans ?
        MMV3CeilAlign(static_cast<uint64_t>(block_.matmulTilingData_->matmulTiling.singleCoreK), BLOCK_SIZE) :
        MMV3CeilAlign(static_cast<uint64_t>(block_.matmulTilingData_->matmulTiling.singleCoreK), innerAlignedBlock);
    pipe_->InitBuffer(InQueueAL1_, 1, mAligned * kAL1Aligned * sizeof(A_T));
}

template <class A_TYPE, class B_TYPE, class L0C_TYPE, class OUTPUT_TYPE, class BIAS_TYPE,
    class BLOCK_TYPE, const MatmulConfig &MM_CFG>
__aicore__ inline void MatMulBaseKernelSCSplitKAL1FullLoad<A_TYPE, B_TYPE, L0C_TYPE, OUTPUT_TYPE,
    BIAS_TYPE, BLOCK_TYPE, MM_CFG>::InitInputs(
    GM_ADDR aGM, GM_ADDR bGM, GM_ADDR cGM, GM_ADDR biasGM, GM_ADDR workspaceGM)
{
    aGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ A_T *>(aGM),
        static_cast<uint64_t>(block_.matmulTilingData_->matmulTiling.M) *
        block_.matmulTilingData_->matmulTiling.Ka);
    bGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ B_T *>(bGM),
        static_cast<uint64_t>(block_.matmulTilingData_->matmulTiling.Kb) *
        block_.matmulTilingData_->matmulTiling.N);
    cGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ C_T *>(cGM),
        static_cast<uint64_t>(block_.matmulTilingData_->matmulTiling.M) *
        block_.matmulTilingData_->matmulTiling.N);
    biasGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ BiasT *>(biasGM),
        block_.matmulTilingData_->matmulTiling.N);
}

template <class A_TYPE, class B_TYPE, class L0C_TYPE, class OUTPUT_TYPE, class BIAS_TYPE,
    class BLOCK_TYPE, const MatmulConfig &MM_CFG>
__aicore__ inline void MatMulBaseKernelSCSplitKAL1FullLoad<A_TYPE, B_TYPE, L0C_TYPE, OUTPUT_TYPE,
    BIAS_TYPE, BLOCK_TYPE, MM_CFG>::SetOrgShape()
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
        if (n128AlignFlag_) {
            mm_.SetOrgShape(block_.matmulTilingData_->matmulTiling.M,
                block_.matmulTilingData_->matmulTiling.N,
                block_.matmulTilingData_->matmulTiling.Ka,
                block_.matmulTilingData_->matmulTiling.Kb,
                block_.matmulTilingData_->matmulTiling.N);
        } else {
            mm_.SetOrgShape(block_.matmulTilingData_->matmulTiling.M,
                block_.matmulTilingData_->matmulTiling.N,
                block_.matmulTilingData_->matmulTiling.Ka,
                block_.matmulTilingData_->matmulTiling.Kb,
                block_.params_.outNAlign);
        }
    }
}

template <class A_TYPE, class B_TYPE, class L0C_TYPE, class OUTPUT_TYPE, class BIAS_TYPE,
    class BLOCK_TYPE, const MatmulConfig &MM_CFG>
__aicore__ inline void MatMulBaseKernelSCSplitKAL1FullLoad<A_TYPE, B_TYPE, L0C_TYPE, OUTPUT_TYPE,
    BIAS_TYPE, BLOCK_TYPE, MM_CFG>::CopyInAL1(uint64_t kIndex)
{
    block_.template CalcAL1Offset<A_TYPE, B_TYPE, L0C_TYPE, BIAS_TYPE>(kIndex);

    LocalTensor<A_T> al1Local = InQueueAL1_.AllocTensor<A_T>();

    Nd2NzParams nd2nzParams;
    nd2nzParams.ndNum = 1;
    uint64_t nDim = A_TYPE::isTrans ?
        static_cast<uint64_t>(block_.params_.currentKBlockSize) :
        static_cast<uint64_t>(block_.matmulTilingData_->matmulTiling.M);
    uint64_t dDim = A_TYPE::isTrans ?
        static_cast<uint64_t>(block_.matmulTilingData_->matmulTiling.M) :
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
        if (!A_TYPE::isTrans) {
            gmOffset = block_.params_.currentKBlockStart;
        } else {
            gmOffset = block_.params_.currentKBlockStart *
                static_cast<uint64_t>(block_.matmulTilingData_->matmulTiling.M);
        }
    }

    DataCopy(al1Local, aGlobal_[gmOffset], nd2nzParams);
    InQueueAL1_.EnQue(al1Local);
}

template <class A_TYPE, class B_TYPE, class L0C_TYPE, class OUTPUT_TYPE, class BIAS_TYPE,
    class BLOCK_TYPE, const MatmulConfig &MM_CFG>
__aicore__ inline void MatMulBaseKernelSCSplitKAL1FullLoad<A_TYPE, B_TYPE, L0C_TYPE, OUTPUT_TYPE,
    BIAS_TYPE, BLOCK_TYPE, MM_CFG>::ProcessKBlock(
    uint64_t kIndex, GM_ADDR cGM, GM_ADDR srcAddr, TBuf<TPosition::VECCALC> &ubBuf)
{
    if ASCEND_IS_AIV {
        WaitFlagDevLocal(AIC_SYNC_AIV_FLAG);
        uint64_t offset = block_.params_.coreOffsetN;
        uint64_t totalSize = block_.params_.mCoreUse * block_.params_.nCoreUse;
        Cast32to16V220(reinterpret_cast<__gm__ typename OUTPUT_TYPE::T *>(cGM) + offset,
            reinterpret_cast<__gm__ float *>(srcAddr) + offset,
            totalSize, block_.params_.nCoreUse,
            block_.matmulTilingData_->matmulTiling.N, ubBuf);
        PipeBarrier<PIPE_ALL>();
    }

    if ASCEND_IS_AIC {
        CopyInAL1(kIndex);
        LocalTensor<A_T> al1Local = InQueueAL1_.DeQue<A_T>();

        block_.UpdateBlockParamsK(kIndex);

        for (uint64_t innerNIndex = 0; innerNIndex < block_.params_.innerLoopN; ++innerNIndex) {
            block_.UpdateBlockParamsN(innerNIndex);
            block_.template CalcGMOffset<A_TYPE, B_TYPE, L0C_TYPE, BIAS_TYPE>(kIndex, innerNIndex);

            mm_.SetSingleShape(block_.params_.mCoreUse, block_.params_.nCoreUse,
                block_.params_.kCoreUse);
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

            mm_.IterateAll(cGlobal_[block_.offset_.offsetC], block_.params_.atomicAddFlag);
            mm_.ClearBias();
        }

        InQueueAL1_.FreeTensor(al1Local);

#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 220
        NotifyEvent<PIPE_FIX>(AIC_SYNC_AIV_FLAG);
#endif
        PipeBarrier<PIPE_ALL>();
    }
}

template <class A_TYPE, class B_TYPE, class L0C_TYPE, class OUTPUT_TYPE, class BIAS_TYPE,
    class BLOCK_TYPE, const MatmulConfig &MM_CFG>
__aicore__ inline void MatMulBaseKernelSCSplitKAL1FullLoad<A_TYPE, B_TYPE, L0C_TYPE, OUTPUT_TYPE,
    BIAS_TYPE, BLOCK_TYPE, MM_CFG>::Process(
    GM_ADDR cGM, GM_ADDR srcAddr, TBuf<TPosition::VECCALC> &ubBuf)
{
    block_.InitBlockIndex();

    if ASCEND_IS_AIC {
        mm_.SetHF32(block_.params_.isHf32, 1);
    }

    for (uint64_t j = 0; j < block_.params_.realRound; ++j) {
        block_.UpdateBlockCnt();

        for (uint64_t kIndex = 0; kIndex < block_.params_.loopK; ++kIndex) {
            ProcessKBlock(kIndex, cGM, srcAddr, ubBuf);
        }

        block_.UpdateBlockIndex();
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
        uint64_t vIndex;
        uint64_t alignedN;
        uint64_t coreSizeNum;
        uint64_t offset;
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
    MatMulBaseKernelSCSplitKAL1FullLoad<A_TYPE, B_TYPE, cType, C_TYPE, BIAS_TYPE, BLOCK_TYPE, MM_CFG>
        mmcBaseKernel_;

    TPipe *pipe_;
    TBuf<> ubBuf_;
    const MatmulTilingData *matmulTilingData_;
    InnerParams innerParams_;
    GlobalTensor<float> cTmpGlobal_;
    GlobalTensor<float> matmulOutput_;
    GlobalTensor<typename C_TYPE::T> castCGm_;

private:
    __aicore__ inline void InitInputs(GM_ADDR aGM, GM_ADDR bGM, GM_ADDR cGM, GM_ADDR biasGM,
        GM_ADDR offsetWGM, GM_ADDR workspaceGM);
    __aicore__ inline void ProcessRemovePaddingImpl();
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

    if ASCEND_IS_AIC {
        if (GetBlockIdx() >= matmulTilingData_->matmulTiling.usedCoreNum) {
            return;
        }
        using C_T = typename C_TYPE::T;
        if constexpr (sizeof(C_T) == sizeof(float)) {
            innerParams_.alignedworkspaceGM = innerParams_.cGM;
        }
    }

    mmcBaseKernel_.Init(aGM, bGM, innerParams_.alignedworkspaceGM, biasGM, offsetWGM, workspaceGM,
        matmulTilingData, pipe_);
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

    if ASCEND_IS_AIV {
        using C_T = typename C_TYPE::T;
        if constexpr (sizeof(C_T) == sizeof(float)) {
            return;
        }
        innerParams_.vIndex = GetBlockIdx();
        if (innerParams_.vIndex >= (matmulTilingData_->matmulTiling.usedCoreNum * NUM_AIV_TO_AIC_RATIO)) {
            return;
        }
        uint64_t totalSize = static_cast<uint64_t>(matmulTilingData_->matmulTiling.M) *
            static_cast<uint64_t>(matmulTilingData_->matmulTiling.N);
        uint64_t coreSize = totalSize / (matmulTilingData_->matmulTiling.usedCoreNum * NUM_AIV_TO_AIC_RATIO);
        innerParams_.coreSizeNum = coreSize;
        innerParams_.offset = innerParams_.vIndex * coreSize;
        if (innerParams_.vIndex == matmulTilingData_->matmulTiling.usedCoreNum * NUM_AIV_TO_AIC_RATIO - 1) {
            innerParams_.coreSizeNum = totalSize -
                (matmulTilingData_->matmulTiling.usedCoreNum * NUM_AIV_TO_AIC_RATIO - 1) * coreSize;
        }
        cTmpGlobal_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(innerParams_.alignedworkspaceGM), totalSize);
        pipe_->InitBuffer(ubBuf_, TOTAL_UB_SIZE);
        if (matmulTilingData_->matmulTiling.N * DATA_SIZE_FP32 % ALIGN_BYTE != 0) {
            innerParams_.alignedN = MMV3DivCeil(matmulTilingData_->matmulTiling.N, 64) * 64;
            matmulOutput_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(innerParams_.alignedworkspaceGM),
                matmulTilingData_->matmulTiling.M * innerParams_.alignedN);
            castCGm_.SetGlobalBuffer(reinterpret_cast<__gm__ typename C_TYPE::T *>(cGM),
                matmulTilingData_->matmulTiling.M * matmulTilingData_->matmulTiling.N);
        }
    }
}

template <class A_TYPE, class B_TYPE, class C_TYPE, class BIAS_TYPE,
    class BLOCK_TYPE, const MatmulConfig &MM_CFG>
__aicore__ inline void MatMulSingleCoreSplitKAL1FullLoadKernel<A_TYPE, B_TYPE, C_TYPE, BIAS_TYPE,
    BLOCK_TYPE, MM_CFG>::ProcessRemovePaddingImpl()
{
    if (matmulTilingData_->matmulTiling.N * DATA_SIZE_FP32 % ALIGN_BYTE != 0) {
        uint64_t splitM = matmulTilingData_->matmulTiling.M /
            (matmulTilingData_->matmulTiling.usedCoreNum * NUM_AIV_TO_AIC_RATIO);
        uint64_t coreMSize = splitM;
        if (matmulTilingData_->matmulTiling.M <
            (matmulTilingData_->matmulTiling.usedCoreNum * NUM_AIV_TO_AIC_RATIO)) {
            splitM = 1;
            if (innerParams_.vIndex * splitM >= matmulTilingData_->matmulTiling.M) {
                PipeBarrier<PIPE_ALL>();
                return;
            }
            coreMSize = splitM;
        } else {
            if (innerParams_.vIndex ==
                matmulTilingData_->matmulTiling.usedCoreNum * NUM_AIV_TO_AIC_RATIO - 1) {
                coreMSize = matmulTilingData_->matmulTiling.M - coreMSize * innerParams_.vIndex;
            }
        }
        RemovePaddingImpl<float, typename C_TYPE::T>(
            castCGm_[innerParams_.vIndex * splitM * matmulTilingData_->matmulTiling.N],
            matmulOutput_[innerParams_.vIndex * splitM * innerParams_.alignedN],
            coreMSize, innerParams_.alignedN, matmulTilingData_->matmulTiling.N, ubBuf_);
    } else {
        UnAlignedCast32to16V220(
            reinterpret_cast<__gm__ typename C_TYPE::T *>(innerParams_.cGM) + innerParams_.offset,
            reinterpret_cast<__gm__ float *>(innerParams_.alignedworkspaceGM) + innerParams_.offset,
            0, innerParams_.coreSizeNum, ubBuf_);
    }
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
        mmcBaseKernel_.Process(innerParams_.cGM, innerParams_.cGM, ubBuf_);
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