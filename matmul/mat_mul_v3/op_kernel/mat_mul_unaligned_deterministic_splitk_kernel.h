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
 * \file mat_mul_unaligned_deterministic_splitk_kernel.h
 */

#ifndef __OP_KERNEL_MATMUL_V3_UNALIGNED_DETERMINISTIC_SPLITK_KERNEL_H__
#define __OP_KERNEL_MATMUL_V3_UNALIGNED_DETERMINISTIC_SPLITK_KERNEL_H__

#include "mat_mul_nd2nz.h"
#include "mat_mul_deterministic_splitk_kernel.h"

// ============================================================================
// 辅助结构体：UnAligned 版本的公共参数计算
// ============================================================================

template <FIXPIPE_OPT_SELECT FIXPIPE_OPT>
struct UnAlignedDeterministicSplitKComputeParams {
    bool orderNMFlag;
    bool orderFlag;
    bool isL2cacheSplit;
    uint64_t singleSize;
    uint64_t coreSize;
    uint64_t mCnt;
    uint64_t nCnt;
    uint64_t cnt;
    uint64_t alignedSingleCoreM;
    uint64_t alignedM;
    uint64_t alignedN;
    uint64_t c0Size;
    uint64_t alignedOriM;
    uint64_t alignedOriN;
    uint64_t alignedKaSize;
    uint64_t alignedKbSize;
    uint64_t originM;

    __aicore__ inline UnAlignedDeterministicSplitKComputeParams(const TCubeTiling& tiling, bool transA, bool transB)
        : orderNMFlag(tiling.iterateOrder)
        , orderFlag(!tiling.iterateOrder)
        , isL2cacheSplit(orderFlag ? tiling.M != tiling.singleCoreM : tiling.N != tiling.singleCoreN)
        , mCnt(MMV3DivCeil(tiling.M, tiling.singleCoreM))
        , nCnt(MMV3DivCeil(tiling.N, tiling.singleCoreN))
        , alignedSingleCoreM(MMV3CeilAlign(tiling.singleCoreM, 16))
        , alignedM(MMV3CeilAlign(tiling.M, 16))
        , alignedN(MMV3CeilAlign(tiling.N, 16))
        , c0Size(8)
        , alignedOriM(MMV3CeilAlign(tiling.M, ALIGNED_H))
        , alignedOriN(MMV3CeilAlign(tiling.N, c0Size))
        , alignedKaSize(MMV3CeilAlign(tiling.Ka, c0Size))
        , alignedKbSize(MMV3CeilAlign(tiling.Kb, ALIGNED_H))
        , originM(tiling.M)
        , singleSize(0)
        , coreSize(0)
        , cnt(0)
    {
        alignedM = alignedM > static_cast<uint64_t>(tiling.singleCoreM) ? 
                   alignedM : static_cast<uint64_t>(tiling.singleCoreM);
        alignedN = alignedN > static_cast<uint64_t>(tiling.singleCoreN) ? 
                   alignedN : static_cast<uint64_t>(tiling.singleCoreN);

        singleSize = alignedM * alignedN;

        if (isL2cacheSplit) {
            if constexpr (FIXPIPE_OPT == FIXPIPE_OPT_SELECT::BASE) {
                singleSize = static_cast<uint64_t>(tiling.singleCoreM) * 
                             static_cast<uint64_t>(tiling.singleCoreN);
            }
            coreSize = MMV3DivCeil(tiling.singleCoreM, 
                                  static_cast<uint64_t>(tiling.usedCoreNum) * NUM_TWO) * 
                       tiling.singleCoreN; // 无论MK还是NK都按照M方向进行分AIV核
        } else { // 不切L2cache
            if (orderFlag) {
                if constexpr (FIXPIPE_OPT == FIXPIPE_OPT_SELECT::BASE) {
                    singleSize = static_cast<uint64_t>(tiling.singleCoreN) * 
                                 static_cast<uint64_t>(tiling.M);
                }
                coreSize = MMV3DivCeil(tiling.M, 
                                      static_cast<uint64_t>(tiling.usedCoreNum) * NUM_TWO) * 
                           tiling.singleCoreN;
                cnt = nCnt;
            } else {
                if constexpr (FIXPIPE_OPT == FIXPIPE_OPT_SELECT::BASE) {
                    singleSize = static_cast<uint64_t>(tiling.singleCoreM) * 
                                 static_cast<uint64_t>(tiling.N);
                }
                coreSize = MMV3DivCeil(singleSize, 
                                      static_cast<uint64_t>(tiling.usedCoreNum) * NUM_TWO);
                cnt = mCnt;
            }
        }

        if (transA) {
            alignedOriM = MMV3CeilAlign(tiling.M, c0Size);
            alignedKaSize = MMV3CeilAlign(tiling.Ka, ALIGNED_H);
        }
        if (transB) {
            alignedOriN = MMV3CeilAlign(tiling.N, ALIGNED_H);
            alignedKbSize = MMV3CeilAlign(tiling.Kb, c0Size);
        }
    }
};

// ============================================================================
// AIV 核处理：公共逻辑
// ============================================================================

template <class A_TYPE, class B_TYPE, class C_TYPE, FIXPIPE_OPT_SELECT FIXPIPE_OPT>
__aicore__ inline void ProcessUnAlignedDeterministicSplitK_AIV(
    GM_ADDR aGM, GM_ADDR bGM, GM_ADDR cGM, GM_ADDR mmGM, 
    const MatmulTilingData& matmulTilingData,
    const UnAlignedDeterministicSplitKComputeParams<FIXPIPE_OPT>& params,
    TPipe& que, uint8_t enAtomic, GM_ADDR alignedworkspaceGM)
{
    const TCubeTiling& tiling = matmulTilingData.matmulTiling;
    
    if (GetBlockIdx() >= (tiling.usedCoreNum * NUM_TWO)) {
        NotifyEvent<PIPE_MTE3>(ND2NZ_AIV_SYNC_AIC_FLAG);
        PipeBarrier<PIPE_ALL>();
        return;
    }
    uint64_t totalSize = params.singleSize * static_cast<uint64_t>(tiling.usedCoreNum);
    uint64_t outSize = static_cast<uint64_t>(tiling.M) * static_cast<uint64_t>(tiling.N);
    TBuf<TPosition::VECCALC> tmpBuf;
    que.InitBuffer(tmpBuf, TOTAL_UB_SIZE);
    PipeBarrier<PIPE_ALL>();
    
    // ND2NZ
    GM_ADDR workspaceGMInUsing = alignedworkspaceGM;
    if (matmulTilingData.matmulRunInfo.nd2nzA) {
        MatrixAtoNZV2<typename A_TYPE::T>(workspaceGMInUsing, aGM, tiling, matmulTilingData.matmulRunInfo.transA,
                                          tmpBuf, matmulTilingData.baseAN, matmulTilingData.baseAD);
        workspaceGMInUsing = reinterpret_cast<GM_ADDR>(workspaceGMInUsing +
                                                       params.alignedOriM * params.alignedKaSize * sizeof(typename A_TYPE::T));
    }
    event_t event_mte3_mte2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));
    SetFlag<HardEvent::MTE3_MTE2>(event_mte3_mte2);
    WaitFlag<HardEvent::MTE3_MTE2>(event_mte3_mte2);
    if (matmulTilingData.matmulRunInfo.nd2nzB) {
        MatrixBtoNZV2<typename B_TYPE::T>(workspaceGMInUsing, bGM, tiling, matmulTilingData.matmulRunInfo.transB,
                                          tmpBuf, matmulTilingData.baseBN, matmulTilingData.baseBD);
    }

    SyncAll();
    NotifyEvent<PIPE_MTE3>(ND2NZ_AIV_SYNC_AIC_FLAG);
    PipeBarrier<PIPE_ALL>();
    if (enAtomic) {
        SetAtomicAdd<float>();
    }
    if (params.isL2cacheSplit) {
        if constexpr (FIXPIPE_OPT == FIXPIPE_OPT_SELECT::VEC_NZ2ND_UNALIGNOUT) {
            ReduceKInUbNzL2cache<C_TYPE>(cGM, mmGM, params.coreSize, params.singleSize, 
                                       totalSize, outSize, params.mCnt, params.nCnt, 
                                       tiling.singleCoreN, tiling.N, tmpBuf, 
                                       params.orderNMFlag, tiling, params.originM);
        } else {
            ReduceKInUbL2cache<C_TYPE>(cGM, mmGM, params.coreSize, params.singleSize, 
                                      totalSize, outSize, params.mCnt, params.nCnt, 
                                      tiling.singleCoreN, tiling.N, tmpBuf, 
                                      params.orderNMFlag, tiling);
        }
    } else {
        if constexpr (FIXPIPE_OPT == FIXPIPE_OPT_SELECT::VEC_NZ2ND_UNALIGNOUT) {
            ReduceKNzInUb<C_TYPE>(cGM, mmGM, params.coreSize, params.singleSize, 
                                 totalSize, outSize, params.cnt, tiling.singleCoreN, 
                                 tiling.N, tmpBuf, params.orderFlag, tiling, 
                                 params.mCnt, params.nCnt, params.originM);
        } else {
            ReduceKInUb<C_TYPE>(cGM, mmGM, params.coreSize, params.singleSize, 
                               totalSize, outSize, params.cnt, tiling.singleCoreN, 
                               tiling.N, tmpBuf, params.orderFlag, tiling);
        }
    }
    if (enAtomic) {
        SetAtomicNone();
    }
    PipeBarrier<PIPE_ALL>();
}

// ============================================================================
// Kernel 1: 仅 A 矩阵 ND2NZ 转换 (nd2nzA=true, nd2nzB=false)
// ============================================================================

/**
 * @brief 仅 A 矩阵 ND2NZ 转换的 UnAligned DeterministicSplitK Kernel
 * @description 
 *   - A 矩阵需要 ND→NZ 转换，B 矩阵不需要
 *   - A 数据来自 alignedworkspaceGM，B 数据来自原始地址 bGM
 *   - 根据 isNzB 选择 B 的最终格式（A 已经是 NZ）
 */
template <class A_TYPE, class B_TYPE, class C_TYPE, class BIAS_TYPE, FIXPIPE_OPT_SELECT FIXPIPE_OPT = FIXPIPE_OPT_SELECT::BASE>
__aicore__ inline void MatMulUnAlignedKernelDeterministicSplitK_ND2NZ_A(
    GM_ADDR aGM, GM_ADDR bGM, GM_ADDR cGM, GM_ADDR biasGM,
    const MatmulTilingData& matmulTilingData, GM_ADDR workspaceGM, 
    uint8_t enAtomic = 0)
{
    const TCubeTiling& tiling = matmulTilingData.matmulTiling;
    TPipe que;

    UnAlignedDeterministicSplitKComputeParams<FIXPIPE_OPT> params(tiling, 
        matmulTilingData.matmulRunInfo.transA, matmulTilingData.matmulRunInfo.transB);
    
    GM_ADDR mmGM = workspaceGM;
    GM_ADDR mmOffsetGM = reinterpret_cast<GM_ADDR>(mmGM + GetBlockIdx() * 
                                                   params.singleSize * NUM_TWO * sizeof(float));
    GM_ADDR alignedworkspaceGM = reinterpret_cast<GM_ADDR>(mmGM +
                                 tiling.usedCoreNum * params.singleSize * NUM_TWO * sizeof(float));

    if ASCEND_IS_AIV {
        ProcessUnAlignedDeterministicSplitK_AIV<A_TYPE, B_TYPE, C_TYPE, FIXPIPE_OPT>(
            aGM, bGM, cGM, mmGM, matmulTilingData, params, que, enAtomic, alignedworkspaceGM);
        return;
    }

    if ASCEND_IS_AIC {
        WaitEvent(ND2NZ_AIV_SYNC_AIC_FLAG);
        if (GetBlockIdx() >= tiling.usedCoreNum) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
            NotifyEvent<PIPE_FIX>(AIC_SYNC_AIV_FLAG + FLAG_ID_MAX);
            NotifyEvent<PIPE_FIX>(AIC_SYNC_AIV_FLAG);
#elif defined(__CCE_AICORE__) && __CCE_AICORE__ == 220
            NotifyEvent<PIPE_FIX>(AIC_SYNC_AIV_FLAG);
#endif
            PipeBarrier<PIPE_ALL>();
            return;
        }
        using cType = MatmulType<C_TYPE::pos, C_TYPE::format, float, C_TYPE::isTrans>;
        using aType = MatmulType<A_TYPE::pos, CubeFormat::NZ, typename A_TYPE::T, A_TYPE::isTrans>;
        
        // A 数据来自 alignedworkspaceGM（已转换为 NZ）
        GM_ADDR aActualGM = alignedworkspaceGM;
        
        // 根据 isNzB 选择 B 的格式
        if (matmulTilingData.matmulRunInfo.isNzB) {
            // NZ + NZ
            using bType = MatmulType<B_TYPE::pos, CubeFormat::NZ, typename B_TYPE::T, B_TYPE::isTrans>;
            CallMatMulFunc<aType, bType, cType, BIAS_TYPE>(
                aActualGM, bGM, biasGM, mmOffsetGM, params.singleSize,
                matmulTilingData.matmulRunInfo.isHf32,
                &que, tiling, tiling.isBias, params.isL2cacheSplit);
        } else {
            // NZ + ND
            CallMatMulFunc<aType, B_TYPE, cType, BIAS_TYPE>(
                aActualGM, bGM, biasGM, mmOffsetGM, params.singleSize,
                matmulTilingData.matmulRunInfo.isHf32,
                &que, tiling, tiling.isBias, params.isL2cacheSplit);
        }
        return;
    }
}

// ============================================================================
// Kernel 2: 仅 B 矩阵 ND2NZ 转换 (nd2nzA=false, nd2nzB=true)
// ============================================================================

/**
 * @brief 仅 B 矩阵 ND2NZ 转换的 UnAligned DeterministicSplitK Kernel
 * @description 
 *   - B 矩阵需要 ND→NZ 转换，A 矩阵不需要
 *   - A 数据来自原始地址 aGM，B 数据来自 alignedworkspaceGM
 *   - 根据 isNzA 选择 A 的最终格式（B 已经是 NZ）
 */
template <class A_TYPE, class B_TYPE, class C_TYPE, class BIAS_TYPE, FIXPIPE_OPT_SELECT FIXPIPE_OPT = FIXPIPE_OPT_SELECT::BASE>
__aicore__ inline void MatMulUnAlignedKernelDeterministicSplitK_ND2NZ_B(
    GM_ADDR aGM, GM_ADDR bGM, GM_ADDR cGM, GM_ADDR biasGM,
    const MatmulTilingData& matmulTilingData, GM_ADDR workspaceGM, 
    uint8_t enAtomic = 0)
{
    const TCubeTiling& tiling = matmulTilingData.matmulTiling;
    TPipe que;

    UnAlignedDeterministicSplitKComputeParams<FIXPIPE_OPT> params(tiling, 
        matmulTilingData.matmulRunInfo.transA, matmulTilingData.matmulRunInfo.transB);
    
    GM_ADDR mmGM = workspaceGM;
    GM_ADDR mmOffsetGM = reinterpret_cast<GM_ADDR>(mmGM + GetBlockIdx() * 
                                                   params.singleSize * NUM_TWO * sizeof(float));
    GM_ADDR alignedworkspaceGM = reinterpret_cast<GM_ADDR>(mmGM +
                                 tiling.usedCoreNum * params.singleSize * NUM_TWO * sizeof(float));

    if ASCEND_IS_AIV {
        ProcessUnAlignedDeterministicSplitK_AIV<A_TYPE, B_TYPE, C_TYPE, FIXPIPE_OPT>(
            aGM, bGM, cGM, mmGM, matmulTilingData, params, que, enAtomic, alignedworkspaceGM);
        return;
    }

    if ASCEND_IS_AIC {
        WaitEvent(ND2NZ_AIV_SYNC_AIC_FLAG);
        if (GetBlockIdx() >= tiling.usedCoreNum) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
            NotifyEvent<PIPE_FIX>(AIC_SYNC_AIV_FLAG + FLAG_ID_MAX);
            NotifyEvent<PIPE_FIX>(AIC_SYNC_AIV_FLAG);
#elif defined(__CCE_AICORE__) && __CCE_AICORE__ == 220
            NotifyEvent<PIPE_FIX>(AIC_SYNC_AIV_FLAG);
#endif
            PipeBarrier<PIPE_ALL>();
            return;
        }
        using cType = MatmulType<C_TYPE::pos, C_TYPE::format, float, C_TYPE::isTrans>;
        using bType = MatmulType<B_TYPE::pos, CubeFormat::NZ, typename B_TYPE::T, B_TYPE::isTrans>;
        
        // B 数据来自 alignedworkspaceGM（已转换为 NZ）
        GM_ADDR bActualGM = alignedworkspaceGM;
        
        // 根据 isNzA 选择 A 的格式
        if (matmulTilingData.matmulRunInfo.isNzA) {
            // NZ + NZ
            using aType = MatmulType<A_TYPE::pos, CubeFormat::NZ, typename A_TYPE::T, A_TYPE::isTrans>;
            CallMatMulFunc<aType, bType, cType, BIAS_TYPE>(
                aGM, bActualGM, biasGM, mmOffsetGM, params.singleSize,
                matmulTilingData.matmulRunInfo.isHf32,
                &que, tiling, tiling.isBias, params.isL2cacheSplit);
        } else {
            // ND + NZ
            CallMatMulFunc<A_TYPE, bType, cType, BIAS_TYPE>(
                aGM, bActualGM, biasGM, mmOffsetGM, params.singleSize,
                matmulTilingData.matmulRunInfo.isHf32,
                &que, tiling, tiling.isBias, params.isL2cacheSplit);
        }
        return;
    }
}

// ============================================================================
// Kernel 3: A 和 B 都 ND2NZ 转换 (nd2nzA=true, nd2nzB=true)
// ============================================================================

/**
 * @brief A 和 B 都 ND2NZ 转换的 UnAligned DeterministicSplitK Kernel
 * @description 
 *   - A 和 B 矩阵都需要 ND→NZ 转换
 *   - A 数据来自 alignedworkspaceGM
 *   - B 数据来自 alignedworkspaceGM + alignedOriM * alignedKaSize * sizeof(A_T)
 *   - 最终格式都是 NZ
 */
template <class A_TYPE, class B_TYPE, class C_TYPE, class BIAS_TYPE, FIXPIPE_OPT_SELECT FIXPIPE_OPT = FIXPIPE_OPT_SELECT::BASE>
__aicore__ inline void MatMulUnAlignedKernelDeterministicSplitK_ND2NZ_AB(
    GM_ADDR aGM, GM_ADDR bGM, GM_ADDR cGM, GM_ADDR biasGM,
    const MatmulTilingData& matmulTilingData, GM_ADDR workspaceGM, 
    uint8_t enAtomic = 0)
{
    const TCubeTiling& tiling = matmulTilingData.matmulTiling;
    TPipe que;

    UnAlignedDeterministicSplitKComputeParams<FIXPIPE_OPT> params(tiling, 
        matmulTilingData.matmulRunInfo.transA, matmulTilingData.matmulRunInfo.transB);
    
    GM_ADDR mmGM = workspaceGM;
    GM_ADDR mmOffsetGM = reinterpret_cast<GM_ADDR>(mmGM + GetBlockIdx() * 
                                                   params.singleSize * NUM_TWO * sizeof(float));
    GM_ADDR alignedworkspaceGM = reinterpret_cast<GM_ADDR>(mmGM +
                                 tiling.usedCoreNum * params.singleSize * NUM_TWO * sizeof(float));

    if ASCEND_IS_AIV {
        ProcessUnAlignedDeterministicSplitK_AIV<A_TYPE, B_TYPE, C_TYPE, FIXPIPE_OPT>(
            aGM, bGM, cGM, mmGM, matmulTilingData, params, que, enAtomic, alignedworkspaceGM);
        return;
    }

    if ASCEND_IS_AIC {
        WaitEvent(ND2NZ_AIV_SYNC_AIC_FLAG);
        if (GetBlockIdx() >= tiling.usedCoreNum) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
            NotifyEvent<PIPE_FIX>(AIC_SYNC_AIV_FLAG + FLAG_ID_MAX);
            NotifyEvent<PIPE_FIX>(AIC_SYNC_AIV_FLAG);
#elif defined(__CCE_AICORE__) && __CCE_AICORE__ == 220
            NotifyEvent<PIPE_FIX>(AIC_SYNC_AIV_FLAG);
#endif
            PipeBarrier<PIPE_ALL>();
            return;
        }
        using cType = MatmulType<C_TYPE::pos, C_TYPE::format, float, C_TYPE::isTrans>;
        using aType = MatmulType<A_TYPE::pos, CubeFormat::NZ, typename A_TYPE::T, A_TYPE::isTrans>;
        using bType = MatmulType<B_TYPE::pos, CubeFormat::NZ, typename B_TYPE::T, B_TYPE::isTrans>;
        
        // A 和 B 数据都来自 alignedworkspaceGM（已转换为 NZ）
        GM_ADDR aActualGM = alignedworkspaceGM;
        GM_ADDR bActualGM = alignedworkspaceGM + params.alignedOriM * params.alignedKaSize * sizeof(typename A_TYPE::T);
        
        // 最终格式都是 NZ + NZ
        CallMatMulFunc<aType, bType, cType, BIAS_TYPE>(
            aActualGM, bActualGM, biasGM, mmOffsetGM, params.singleSize,
            matmulTilingData.matmulRunInfo.isHf32,
            &que, tiling, tiling.isBias, params.isL2cacheSplit);
        return;
    }
}
#endif // __OP_KERNEL_MATMUL_V3_UNALIGNED_DETERMINISTIC_SPLITK_KERNEL_H__
