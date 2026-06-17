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
* \file mat_mul_sc_splitk_al1_fullload_mixnd2nz_kernel.h
* \brief ScSplitK+AL1FullLoad with mix-core vector ND2NZ (inner axis > 65535)
*/
#ifndef __OP_KERNEL_MATMUL_V3_SC_SPLITK_AL1_FULLLOAD_MIXND2NZ_KERNEL_H__
#define __OP_KERNEL_MATMUL_V3_SC_SPLITK_AL1_FULLLOAD_MIXND2NZ_KERNEL_H__

#include "mat_mul_sc_splitk_al1_fullload_kernel.h"
#include "mat_mul_nd2nz.h"

using namespace AscendC;
using namespace matmul;

template <class A_TYPE, class B_TYPE, class C_TYPE, class BIAS_TYPE,
    class BLOCK_TYPE = MatmulSingleCoreSplitKAL1FullLoadBlock,
    const MatmulConfig &MM_CFG = MM_CFG_NO_PRELOAD>
class MatMulUnAlignedSingleCoreSplitKAL1FullLoadKernel {
    struct MixNd2NzParams {
        int32_t nd2nzFlag = 0;
        GM_ADDR nd2nzWorkspaceGM = nullptr;
        GM_ADDR matmulWorkspaceGM = nullptr;
        GM_ADDR aGM = nullptr;
        GM_ADDR bGM = nullptr;
        GM_ADDR cGM = nullptr;
        bool nd2nzA = false;
        bool nd2nzB = false;
        bool isTransposeAIn = false;
        bool isTransposeBIn = false;
        uint64_t inputDtypeSize = 0;
        uint64_t alignedOriM = 0;
        uint64_t alignedOriN = 0;
        uint64_t alignedKaSize = 0;
        uint64_t alignedKbSize = 0;
        uint64_t baseAN = 0;
        uint64_t baseAD = 0;
        uint64_t baseBN = 0;
        uint64_t baseBD = 0;
    };

public:
    __aicore__ inline MatMulUnAlignedSingleCoreSplitKAL1FullLoadKernel() {}

    __aicore__ inline void Init(GM_ADDR aGM, GM_ADDR bGM, GM_ADDR cGM, GM_ADDR biasGM, GM_ADDR offsetWGM,
        GM_ADDR workspaceGM, const MatmulTilingData *matmulTilingData, TPipe *pipe);

    __aicore__ inline void Process(uint8_t enAtomic = 0);

    __aicore__ inline void End()
    {
        if (mixParams_.nd2nzFlag == static_cast<int32_t>(ND2NZ_SELECT::ONLY_B)) {
            mmb_.End();
        } else if (mixParams_.nd2nzFlag == static_cast<int32_t>(ND2NZ_SELECT::ONLY_A)) {
            mma_.End();
        } else if (mixParams_.nd2nzFlag == static_cast<int32_t>(ND2NZ_SELECT::BOTH_AB)) {
            mmab_.End();
        }
    }

protected:
    using aNzType = MatmulType<A_TYPE::pos, CubeFormat::NZ, typename A_TYPE::T, A_TYPE::isTrans>;
    using bNzType = MatmulType<B_TYPE::pos, CubeFormat::NZ, typename B_TYPE::T, B_TYPE::isTrans>;

    MatMulSingleCoreSplitKAL1FullLoadKernel<aNzType, B_TYPE, C_TYPE, BIAS_TYPE, BLOCK_TYPE, MM_CFG> mma_;
    MatMulSingleCoreSplitKAL1FullLoadKernel<A_TYPE, bNzType, C_TYPE, BIAS_TYPE, BLOCK_TYPE, MM_CFG> mmb_;
    MatMulSingleCoreSplitKAL1FullLoadKernel<aNzType, bNzType, C_TYPE, BIAS_TYPE, BLOCK_TYPE, MM_CFG> mmab_;

    TPipe *pipe_;
    TBuf<> ubBuf_;
    const MatmulTilingData *matmulTilingData_;
    MixNd2NzParams mixParams_;

private:
    __aicore__ inline void InitMixLayout(GM_ADDR aGM, GM_ADDR bGM, GM_ADDR cGM, GM_ADDR workspaceGM);
    __aicore__ inline void ProcessNDtoNZ();
};

template <class A_TYPE, class B_TYPE, class C_TYPE, class BIAS_TYPE, class BLOCK_TYPE, const MatmulConfig &MM_CFG>
__aicore__ inline void MatMulUnAlignedSingleCoreSplitKAL1FullLoadKernel<A_TYPE, B_TYPE, C_TYPE, BIAS_TYPE,
    BLOCK_TYPE, MM_CFG>::InitMixLayout(GM_ADDR aGM, GM_ADDR bGM, GM_ADDR cGM, GM_ADDR workspaceGM)
{
    mixParams_.aGM = aGM;
    mixParams_.bGM = bGM;
    mixParams_.cGM = cGM;
    mixParams_.nd2nzWorkspaceGM = reinterpret_cast<GM_ADDR>(
        ((reinterpret_cast<uint64_t>(workspaceGM + MAX_BLOCK_NUM * DEFAULT_BLOCK_LEN * sizeof(int32_t)) + 511) / 512) * 512);
    mixParams_.matmulWorkspaceGM = mixParams_.nd2nzWorkspaceGM;

    if (mixParams_.nd2nzA && mixParams_.nd2nzB) {
        bool isAFullLoad = static_cast<uint64_t>(matmulTilingData_->matmulTiling.baseM) *
            matmulTilingData_->matmulTiling.baseK * matmulTilingData_->matmulTiling.depthA1 >=
            mixParams_.alignedOriM * mixParams_.alignedKaSize;
        bool isBFullLoad = static_cast<uint64_t>(matmulTilingData_->matmulTiling.baseN) *
            matmulTilingData_->matmulTiling.baseK * matmulTilingData_->matmulTiling.depthB1 >=
            mixParams_.alignedOriN * mixParams_.alignedKbSize;
        if (isAFullLoad) {
            mixParams_.nd2nzFlag = static_cast<int32_t>(ND2NZ_SELECT::ONLY_B);
            mixParams_.matmulWorkspaceGM = mixParams_.nd2nzWorkspaceGM +
                mixParams_.alignedKbSize * mixParams_.alignedOriN * mixParams_.inputDtypeSize;
        } else if (isBFullLoad) {
            mixParams_.nd2nzFlag = static_cast<int32_t>(ND2NZ_SELECT::ONLY_A);
            mixParams_.matmulWorkspaceGM = mixParams_.nd2nzWorkspaceGM +
                mixParams_.alignedOriM * mixParams_.alignedKaSize * mixParams_.inputDtypeSize;
        } else {
            mixParams_.nd2nzFlag = static_cast<int32_t>(ND2NZ_SELECT::BOTH_AB);
            mixParams_.matmulWorkspaceGM = mixParams_.nd2nzWorkspaceGM +
                (mixParams_.alignedOriM + mixParams_.alignedOriN) *
                mixParams_.alignedKaSize * mixParams_.inputDtypeSize;
        }
    } else if (mixParams_.nd2nzA) {
        mixParams_.nd2nzFlag = static_cast<int32_t>(ND2NZ_SELECT::ONLY_A);
        mixParams_.matmulWorkspaceGM = mixParams_.nd2nzWorkspaceGM +
            mixParams_.alignedOriM * mixParams_.alignedKaSize * mixParams_.inputDtypeSize;
    } else if (mixParams_.nd2nzB) {
        mixParams_.nd2nzFlag = static_cast<int32_t>(ND2NZ_SELECT::ONLY_B);
        mixParams_.matmulWorkspaceGM = mixParams_.nd2nzWorkspaceGM +
            mixParams_.alignedKbSize * mixParams_.alignedOriN * mixParams_.inputDtypeSize;
    }
}

template <class A_TYPE, class B_TYPE, class C_TYPE, class BIAS_TYPE, class BLOCK_TYPE, const MatmulConfig &MM_CFG>
__aicore__ inline void MatMulUnAlignedSingleCoreSplitKAL1FullLoadKernel<A_TYPE, B_TYPE, C_TYPE, BIAS_TYPE,
    BLOCK_TYPE, MM_CFG>::Init(GM_ADDR aGM, GM_ADDR bGM, GM_ADDR cGM, GM_ADDR biasGM, GM_ADDR offsetWGM,
    GM_ADDR workspaceGM, const MatmulTilingData *matmulTilingData, TPipe *pipe)
{
    matmulTilingData_ = matmulTilingData;
    pipe_ = pipe;
    mixParams_.isTransposeAIn = matmulTilingData_->matmulRunInfo.transA;
    mixParams_.isTransposeBIn = matmulTilingData_->matmulRunInfo.transB;
    mixParams_.nd2nzA = matmulTilingData_->matmulRunInfo.nd2nzA;
    mixParams_.nd2nzB = matmulTilingData_->matmulRunInfo.nd2nzB;
    mixParams_.baseAN = matmulTilingData_->baseAN;
    mixParams_.baseAD = matmulTilingData_->baseAD;
    mixParams_.baseBN = matmulTilingData_->baseBN;
    mixParams_.baseBD = matmulTilingData_->baseBD;
    mixParams_.inputDtypeSize = sizeof(typename A_TYPE::T);

    uint64_t c0Size = 0;
    GetSizeC0<typename A_TYPE::T>(c0Size);
    mixParams_.alignedOriM = MMV3DivCeil(matmulTilingData_->matmulTiling.M, ALIGNED_H) * ALIGNED_H;
    mixParams_.alignedOriN = MMV3DivCeil(matmulTilingData_->matmulTiling.N, c0Size) * c0Size;
    mixParams_.alignedKaSize = MMV3DivCeil(matmulTilingData_->matmulTiling.Ka, c0Size) * c0Size;
    mixParams_.alignedKbSize = MMV3DivCeil(matmulTilingData_->matmulTiling.Kb, ALIGNED_H) * ALIGNED_H;

    InitMixLayout(aGM, bGM, cGM, workspaceGM);

    if ASCEND_IS_AIV {
        pipe_->InitBuffer(ubBuf_, TOTAL_UB_SIZE);
    }

    if (mixParams_.nd2nzFlag == static_cast<int32_t>(ND2NZ_SELECT::ONLY_B)) {
        mmb_.InitWithMatmulWorkspace(aGM, mixParams_.nd2nzWorkspaceGM, cGM, biasGM, offsetWGM,
            workspaceGM, mixParams_.matmulWorkspaceGM, matmulTilingData, pipe);
    } else if (mixParams_.nd2nzFlag == static_cast<int32_t>(ND2NZ_SELECT::ONLY_A)) {
        mma_.InitWithMatmulWorkspace(mixParams_.nd2nzWorkspaceGM, bGM, cGM, biasGM, offsetWGM,
            workspaceGM, mixParams_.matmulWorkspaceGM, matmulTilingData, pipe);
    } else if (mixParams_.nd2nzFlag == static_cast<int32_t>(ND2NZ_SELECT::BOTH_AB)) {
        mmab_.InitWithMatmulWorkspace(mixParams_.nd2nzWorkspaceGM,
            mixParams_.nd2nzWorkspaceGM +
            mixParams_.alignedOriM * mixParams_.alignedKaSize * mixParams_.inputDtypeSize,
            cGM, biasGM, offsetWGM, workspaceGM, mixParams_.matmulWorkspaceGM, matmulTilingData, pipe);
    }
}

template <class A_TYPE, class B_TYPE, class C_TYPE, class BIAS_TYPE, class BLOCK_TYPE, const MatmulConfig &MM_CFG>
__aicore__ inline void MatMulUnAlignedSingleCoreSplitKAL1FullLoadKernel<A_TYPE, B_TYPE, C_TYPE, BIAS_TYPE,
    BLOCK_TYPE, MM_CFG>::ProcessNDtoNZ()
{
    if (mixParams_.nd2nzFlag == static_cast<int32_t>(ND2NZ_SELECT::ONLY_B)) {
        MatrixBtoNZV2<typename B_TYPE::T>(mixParams_.nd2nzWorkspaceGM, mixParams_.bGM,
            matmulTilingData_->matmulTiling, mixParams_.isTransposeBIn, ubBuf_,
            mixParams_.baseBN, mixParams_.baseBD);
    } else if (mixParams_.nd2nzFlag == static_cast<int32_t>(ND2NZ_SELECT::ONLY_A)) {
        MatrixAtoNZV2<typename A_TYPE::T>(mixParams_.nd2nzWorkspaceGM, mixParams_.aGM,
            matmulTilingData_->matmulTiling, mixParams_.isTransposeAIn, ubBuf_,
            mixParams_.baseAN, mixParams_.baseAD);
    } else if (mixParams_.nd2nzFlag == static_cast<int32_t>(ND2NZ_SELECT::BOTH_AB)) {
        MatrixAtoNZV2<typename A_TYPE::T>(mixParams_.nd2nzWorkspaceGM, mixParams_.aGM,
            matmulTilingData_->matmulTiling, mixParams_.isTransposeAIn, ubBuf_,
            mixParams_.baseAN, mixParams_.baseAD);
        event_t eventMTE3MTE2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));
        SetFlag<HardEvent::MTE3_MTE2>(eventMTE3MTE2);
        WaitFlag<HardEvent::MTE3_MTE2>(eventMTE3MTE2);
        MatrixBtoNZV2<typename B_TYPE::T>(mixParams_.nd2nzWorkspaceGM +
            mixParams_.alignedOriM * mixParams_.alignedKaSize * mixParams_.inputDtypeSize,
            mixParams_.bGM, matmulTilingData_->matmulTiling, mixParams_.isTransposeBIn, ubBuf_,
            mixParams_.baseBN, mixParams_.baseBD);
    }
}

template <class A_TYPE, class B_TYPE, class C_TYPE, class BIAS_TYPE, class BLOCK_TYPE, const MatmulConfig &MM_CFG>
__aicore__ inline void MatMulUnAlignedSingleCoreSplitKAL1FullLoadKernel<A_TYPE, B_TYPE, C_TYPE, BIAS_TYPE,
    BLOCK_TYPE, MM_CFG>::Process(uint8_t enAtomic)
{
    (void)enAtomic;
    if ASCEND_IS_AIV {
        if (GetBlockIdx() < matmulTilingData_->matmulTiling.usedCoreNum * NUM_AIV_TO_AIC_RATIO) {
            ProcessNDtoNZ();
        }
        SyncAll();
        NotifyEvent<PIPE_MTE3>(6);
        PipeBarrier<PIPE_ALL>();
    }

    if ASCEND_IS_AIC {
        WaitFlagDevLocal(6);
    }

    if (mixParams_.nd2nzFlag == static_cast<int32_t>(ND2NZ_SELECT::ONLY_B)) {
        mmb_.Process(enAtomic);
    } else if (mixParams_.nd2nzFlag == static_cast<int32_t>(ND2NZ_SELECT::ONLY_A)) {
        mma_.Process(enAtomic);
    } else if (mixParams_.nd2nzFlag == static_cast<int32_t>(ND2NZ_SELECT::BOTH_AB)) {
        mmab_.Process(enAtomic);
    }
}

#endif // __OP_KERNEL_MATMUL_V3_SC_SPLITK_AL1_FULLLOAD_MIXND2NZ_KERNEL_H__
