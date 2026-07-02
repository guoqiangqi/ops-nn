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
 * \file pp_matmul_kernel.h
 * \brief
 */
#ifndef PP_MATMUL_KERNEL_H
#define PP_MATMUL_KERNEL_H

namespace AscendC {

#ifdef __CCE_KT_TEST__
#define AICORE_ATTR
#else
#define AICORE_ATTR [aicore]
#endif
#include "kernel_operator.h"
#include "../../transpose_batch_mat_mul/utils/common.h"
#include "../../transpose_batch_mat_mul/utils/mem.h"
#include "../../transpose_batch_mat_mul/utils/iterator.h"
#include "../../transpose_batch_mat_mul/utils/mma.h"
#include "../../transpose_batch_mat_mul/utils/utils.h"
#include "../../transpose_batch_mat_mul/utils/simd.h"
#include "../../transpose_batch_mat_mul/transpose_batch_mat_mul_tiling_data.h"

namespace {
constexpr uint32_t L0AB_PINGPONG_BUFFER_LEN_INT8 = 32768;
constexpr uint32_t BLOCK_SIZE_16 = 16;
constexpr uint32_t BLOCK_SIZE_32 = 32;
constexpr uint32_t CUBE_MATRIX_SIZE_256 = 256;
constexpr uint32_t CUBE_MATRIX_SIZE_512 = 16 * 32;
constexpr uint32_t L1_PINGPONG_BUFFER_LEN_INT8 = 131072;
constexpr uint32_t L1_DESCALE_BUFFER_LEN = 40960;
constexpr uint32_t L1_BIAS_BUFFER_LEN = 20480;
constexpr uint32_t CONST_1 = 1;
constexpr uint32_t CONST_4 = 4;
constexpr uint32_t CONST_32 = 32;
constexpr uint32_t CONST_64 = 64;
constexpr uint32_t CONST_128 = 128;
constexpr uint32_t CONST_256 = 256;
#if __CCE_AICORE__ == 100
constexpr uint32_t MAX_NUMEL_INST_B32 = 255 * 64;
constexpr uint32_t UB_SCALE_BLOCK_SIZE = 8;
#else
constexpr uint32_t UB_SCALE_BLOCK_SIZE = 4;
#endif
}  // namespace

using namespace PpMatMulNS;
AICORE_ATTR FORCE_INLINE uint32_t CeilDiv(const uint32_t dividend, const uint32_t divisor)
{
    if (divisor == 0) {
        return UINT32_MAX;
    }
    return (dividend + divisor - 1) / divisor;
}

AICORE_ATTR FORCE_INLINE uint32_t RoundUp(const uint32_t val, const uint32_t align)
{
    if (align == 0) {
        return UINT32_MAX;
    }
    return (val + align - 1) / align * align;
}

AICORE_ATTR FORCE_INLINE uint32_t Min(const uint32_t a, const uint32_t b)
{
    return a < b ? a : b;
}

#if defined(__DAV_C100__) || defined(__DAV_M200__)
template <uint32_t SWIZZL_DIR, bool TRANSPOSE_A, bool TRANSPOSE_B, bool SPLIT_K = false, typename IN_DTYPE = int8_t,
          typename DESCALE_TYPE = uint64_t, typename BIAS_TYPE = int32_t, typename OUT_TYPE = half>
class PpMatmul {
public:
    AICORE_ATTR explicit PpMatmul()
    {
        SetPadding<uint64_t>((uint64_t)0x0);
        SetAtomicnone();
        SetMasknorm();
    };

    AICORE_ATTR FORCE_INLINE void Init(__gm__ uint8_t *__restrict__ A, __gm__ uint8_t *__restrict__ B,
                                          __gm__ uint8_t *__restrict__ bias, __gm__ uint8_t *__restrict__ scale,
                                          __gm__ uint8_t *__restrict__ C, PpMatmulTilingData *tiling_data)
    {
        gm_a.SetGlobalBuffer(reinterpret_cast<__gm__ IN_DTYPE *>(A));
        gm_b.SetGlobalBuffer(reinterpret_cast<__gm__ IN_DTYPE *>(B));
        gm_c.SetGlobalBuffer(reinterpret_cast<__gm__ OUT_TYPE *>(C));
        gm_bias.SetGlobalBuffer(reinterpret_cast<__gm__ BIAS_TYPE *>(bias));
        gm_scale.SetGlobalBuffer(reinterpret_cast<__gm__ DESCALE_TYPE *>(scale));

        b_ = tiling_data->batch;
        m_ = tiling_data->m;
        k_ = tiling_data->k;
        n_ = tiling_data->n;
        m0_ = tiling_data->m0;
        k0_ = tiling_data->k0;
        n0_ = tiling_data->n0;
        m_loop_ = tiling_data->mLoop;
        k_loop_ = tiling_data->kLoop;
        n_loop_ = tiling_data->nLoop;
        core_loop_ = tiling_data->coreLoop;
        swizzle_cnt_ = tiling_data->swizzleCount;

        l1_a_ping = buf.GetBuffer<BufferType::ASCEND_CB, IN_DTYPE>(0);
        l1_a_pong = buf.GetBuffer<BufferType::ASCEND_CB, IN_DTYPE>(L1_PINGPONG_BUFFER_LEN_INT8);
        l1_b_ping = buf.GetBuffer<BufferType::ASCEND_CB, IN_DTYPE>(L1_PINGPONG_BUFFER_LEN_INT8 * 2);
        l1_b_pong = buf.GetBuffer<BufferType::ASCEND_CB, IN_DTYPE>(L1_PINGPONG_BUFFER_LEN_INT8 * 3);
        l0_a_ping = buf.GetBuffer<BufferType::ASCEND_L0A, IN_DTYPE>(0);
        l0_a_pong = buf.GetBuffer<BufferType::ASCEND_L0A, IN_DTYPE>(L0AB_PINGPONG_BUFFER_LEN_INT8);
        l0_b_ping = buf.GetBuffer<BufferType::ASCEND_L0B, IN_DTYPE>(0);
        l0_b_pong = buf.GetBuffer<BufferType::ASCEND_L0B, IN_DTYPE>(L0AB_PINGPONG_BUFFER_LEN_INT8);

        /*
         * ubSize 分配 前8k用于dequant
         * 后面196k 用于做Matmul输出以及类型转换
         * 剩余空间给bias
         * */
        ub_scale = buf.GetBuffer<BufferType::ASCEND_UB, DESCALE_TYPE>(0);
        ub_c = buf.GetBuffer<BufferType::ASCEND_UB, half>(0 + 8 * 1024);
#if __CCE_AICORE__ == 100
        ub_c_i32 = buf.GetBuffer<BufferType::ASCEND_UB, int32_t>(8 * 1024 + 64 * 1024);
        ub_c_fp32 = buf.GetBuffer<BufferType::ASCEND_UB, float>(8 * 1024 + 64 * 1024);
        ub_bias = buf.GetBuffer<BufferType::ASCEND_UB, BIAS_TYPE>(8 * 1024 + 192 * 1024);
#else
        ub_bias = buf.GetBuffer<BufferType::ASCEND_UB, BIAS_TYPE>(8 * 1024 + 128 * 1024);
#endif
    }

    AICORE_ATTR FORCE_INLINE void GetIdx(uint32_t loop_idx, uint64_t &m_idx, uint64_t &n_idx) const
    {
        uint32_t in_batch_idx = loop_idx % (m_loop_ * n_loop_);
        if constexpr (SWIZZL_DIR == 0) {  // Zn
            uint32_t tile_block_loop = (m_loop_ + swizzle_cnt_ - 1) / swizzle_cnt_;
            uint32_t tile_block_idx = in_batch_idx / (swizzle_cnt_ * n_loop_);
            uint32_t in_tile_block_idx = in_batch_idx % (swizzle_cnt_ * n_loop_);

            uint32_t n_row = swizzle_cnt_;
            if (tile_block_idx == tile_block_loop - 1) {
                n_row = m_loop_ - swizzle_cnt_ * tile_block_idx;
            }
            m_idx = tile_block_idx * swizzle_cnt_ + in_tile_block_idx % n_row;
            n_idx = in_tile_block_idx / n_row;
        } else if constexpr (SWIZZL_DIR == 1) {  // Nz
            uint32_t tile_block_loop = (n_loop_ + swizzle_cnt_ - 1) / swizzle_cnt_;
            uint32_t tile_block_idx = in_batch_idx / (swizzle_cnt_ * m_loop_);
            uint32_t in_tile_block_idx = in_batch_idx % (swizzle_cnt_ * m_loop_);

            uint32_t n_col = swizzle_cnt_;
            if (tile_block_idx == tile_block_loop - 1) {
                n_col = n_loop_ - swizzle_cnt_ * tile_block_idx;
            }
            m_idx = in_tile_block_idx / n_col;
            n_idx = tile_block_idx * swizzle_cnt_ + in_tile_block_idx % n_col;
        }
    }

    AICORE_ATTR FORCE_INLINE void SetProcessFlags()
    {
        SET_FLAG(MTE1, MTE2, EVENT_ID0);
        SET_FLAG(MTE1, MTE2, EVENT_ID1);
        SET_FLAG(MTE1, MTE2, EVENT_ID2);
        SET_FLAG(MTE1, MTE2, EVENT_ID3);
        SET_FLAG(M, MTE1, EVENT_ID0);
        SET_FLAG(M, MTE1, EVENT_ID1);
        SET_FLAG(V, M, EVENT_ID0);
        SET_FLAG(MTE3, V, EVENT_ID0);
        SET_FLAG(V, MTE2, EVENT_ID1);
        SET_FLAG(V, MTE2, EVENT_ID0);
    }

    AICORE_ATTR FORCE_INLINE void WaitProcessFlags()
    {
        WAIT_FLAG(MTE1, MTE2, EVENT_ID0);
        WAIT_FLAG(MTE1, MTE2, EVENT_ID1);
        WAIT_FLAG(MTE1, MTE2, EVENT_ID2);
        WAIT_FLAG(MTE1, MTE2, EVENT_ID3);
        WAIT_FLAG(M, MTE1, EVENT_ID0);
        WAIT_FLAG(M, MTE1, EVENT_ID1);
        WAIT_FLAG(V, M, EVENT_ID0);
        WAIT_FLAG(MTE3, V, EVENT_ID0);
        WAIT_FLAG(V, MTE2, EVENT_ID1);
        WAIT_FLAG(V, MTE2, EVENT_ID0);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    struct TileParams {
        uint64_t bIdx{0};
        uint64_t mIdx{0};
        uint64_t nIdx{0};
        uint32_t mActual{0};
        uint32_t nActual{0};
        uint32_t mRound{0};
        uint32_t nRound{0};
        uint32_t kActual{0};
        uint32_t kRound{0};
        uint32_t mOrgUp{0};
        uint32_t nOrgUp{0};
        uint32_t kOrgUp{0};
        uint64_t offsetA{0};
        uint64_t offsetB{0};
    };

    AICORE_ATTR FORCE_INLINE void CalcTileParams(uint32_t loopIdx, TileParams &tile) const
    {
        tile.bIdx = loopIdx / (m_loop_ * n_loop_);
        GetIdx(loopIdx, tile.mIdx, tile.nIdx);
        tile.mActual = (tile.mIdx == (m_loop_ - 1)) ? (m_ - tile.mIdx * m0_) : m0_;
        tile.nActual = (tile.nIdx == (n_loop_ - 1)) ? (n_ - tile.nIdx * n0_) : n0_;
        tile.mRound = RoundUp(tile.mActual, BLOCK_SIZE_16);
        tile.nRound = RoundUp(tile.nActual, BLOCK_SIZE_16);
        tile.kActual = (k_loop_ == 1) ? k_ : k0_;
        tile.kRound = RoundUp(tile.kActual, BLOCK_SIZE_32);
        tile.mOrgUp = RoundUp(m_, BLOCK_SIZE_16);
        tile.nOrgUp = RoundUp(n_, BLOCK_SIZE_16);
        tile.kOrgUp = RoundUp(k_, BLOCK_SIZE_32);
        const uint64_t batchMKOffset = tile.bIdx * tile.mOrgUp * tile.kOrgUp;
        const uint64_t batchKNOffset = tile.bIdx * tile.nOrgUp * tile.kOrgUp;
        tile.offsetA = batchMKOffset + tile.mIdx * m0_ * BLOCK_SIZE_32;
        tile.offsetB = batchKNOffset + tile.nIdx * n0_ * BLOCK_SIZE_32;
    }

    AICORE_ATTR FORCE_INLINE void LoadL1Inputs(const TileParams &tile, uint32_t l1PingPong) const
    {
        AscendC::LocalTensor<IN_DTYPE> l1A = l1PingPong ? l1_a_ping : l1_a_pong;
        AscendC::LocalTensor<IN_DTYPE> l1B = l1PingPong ? l1_b_ping : l1_b_pong;
        event_t l1AEvent = l1PingPong ? EVENT_ID0 : EVENT_ID1;
        event_t l1BEvent = l1PingPong ? EVENT_ID2 : EVENT_ID3;

        WAIT_FLAG(MTE1, MTE2, l1AEvent);
        gm_to_l1<ArchType::ASCEND_V200, IN_DTYPE, PpMatMulNS::DataFormat::NZ, PpMatMulNS::DataFormat::NZ>(
            l1A, gm_a[tile.offsetA], tile.mActual, tile.mRound, tile.mOrgUp, tile.kActual, tile.kRound, tile.kOrgUp);
        SET_FLAG(MTE2, MTE1, l1AEvent);

        WAIT_FLAG(MTE1, MTE2, l1BEvent);
        gm_to_l1<ArchType::ASCEND_V200, IN_DTYPE, PpMatMulNS::DataFormat::NZ, PpMatMulNS::DataFormat::NZ>(
            l1B, gm_b[tile.offsetB], tile.nActual, tile.nRound, tile.nOrgUp, tile.kActual, tile.kRound, tile.kOrgUp);
        SET_FLAG(MTE2, MTE1, l1BEvent);
    }

    AICORE_ATTR FORCE_INLINE void LoadBiasToUb(const TileParams &tile) const
    {
        WAIT_FLAG(V, MTE2, EVENT_ID0);
        gm_to_ub<ArchType::ASCEND_V200, BIAS_TYPE>(ub_bias, gm_bias[tile.bIdx * n_ + tile.nIdx * n0_],
                                                   0, 1, tile.nRound / 8, 0, 0);
        SET_FLAG(MTE2, V, EVENT_ID0);
    }

    AICORE_ATTR FORCE_INLINE void PrefetchNextKL1(const TileParams &tile, uint32_t kIdx, uint32_t l1PingPong) const
    {
        const uint32_t lastKLoop = k_loop_ - 1;
        if (kIdx >= lastKLoop) {
            return;
        }

        const uint64_t offsetANext = tile.bIdx * tile.mOrgUp * tile.kOrgUp + (kIdx + 1) * k0_ * tile.mOrgUp +
                                     tile.mIdx * m0_ * BLOCK_SIZE_32;
        const uint64_t offsetBNext = tile.bIdx * tile.nOrgUp * tile.kOrgUp + (kIdx + 1) * k0_ * tile.nOrgUp +
                                     tile.nIdx * n0_ * BLOCK_SIZE_32;
        const uint32_t l1PingPongNext = 1 - l1PingPong;
        AscendC::LocalTensor<IN_DTYPE> l1BufANext = l1PingPongNext ? l1_a_ping : l1_a_pong;
        AscendC::LocalTensor<IN_DTYPE> l1BufBNext = l1PingPongNext ? l1_b_ping : l1_b_pong;
        event_t l1AEventNext = l1PingPongNext ? EVENT_ID0 : EVENT_ID1;
        event_t l1BEventNext = l1PingPongNext ? EVENT_ID2 : EVENT_ID3;

        const uint32_t kActualNext = ((kIdx + 1) == lastKLoop) ? (k_ - (kIdx + 1) * k0_) : k0_;
        const uint32_t kRoundNext = RoundUp(kActualNext, BLOCK_SIZE_32);

        WAIT_FLAG(MTE1, MTE2, l1AEventNext);
        gm_to_l1<ArchType::ASCEND_V200, IN_DTYPE, PpMatMulNS::DataFormat::NZ, PpMatMulNS::DataFormat::NZ>(
            l1BufANext, gm_a[offsetANext], tile.mActual, tile.mRound, tile.mOrgUp, kActualNext, kRoundNext,
            tile.kOrgUp);
        SET_FLAG(MTE2, MTE1, l1AEventNext);

        WAIT_FLAG(MTE1, MTE2, l1BEventNext);
        gm_to_l1<ArchType::ASCEND_V200, IN_DTYPE, PpMatMulNS::DataFormat::NZ, PpMatMulNS::DataFormat::NZ>(
            l1BufBNext, gm_b[offsetBNext], tile.nActual, tile.nRound, tile.nOrgUp, kActualNext, kRoundNext,
            tile.kOrgUp);
        SET_FLAG(MTE2, MTE1, l1BEventNext);
    }

    AICORE_ATTR FORCE_INLINE void BroadcastBiasToL0c(uint32_t mRound, uint32_t nRound) const
    {
        WAIT_FLAG(MTE2, V, EVENT_ID0);
        for (uint32_t i = 0; i < nRound / BLOCK_SIZE_16; i++) {
            for (uint32_t j = 0; j < mRound / BLOCK_SIZE_16; j++) {
                AscendC::BroadCastVecToMM(
                    l0c[i * mRound * BLOCK_SIZE_16 + j * BLOCK_SIZE_16 * BLOCK_SIZE_16],
                    ub_bias[i * BLOCK_SIZE_16], 1, 1, 0, 0);
            }
        }
        SET_FLAG(V, MTE2, EVENT_ID0);
        SET_FLAG(V, M, EVENT_ID1);
        WAIT_FLAG(V, M, EVENT_ID1);
        WAIT_FLAG(V, M, EVENT_ID0);
    }

    AICORE_ATTR FORCE_INLINE void RunKPartMmad(const TileParams &tile, uint32_t kIdx, uint32_t kPartIdx,
                                               uint32_t kPartLoop, uint32_t kPartLen, uint32_t kActual,
                                               uint32_t kRound, uint32_t l1PingPong) const
    {
        const uint32_t k0Round = kPartIdx < kPartLoop - 1 ? kPartLen : kRound - kPartIdx * kPartLen;
        const uint32_t k0Actual = kPartIdx < kPartLoop - 1 ? kPartLen : kActual - kPartIdx * kPartLen;
        const uint32_t l0PingPong = 1 - kPartIdx % 2;
        event_t l0Event = l0PingPong ? EVENT_ID0 : EVENT_ID1;
        AscendC::LocalTensor<IN_DTYPE> l0A = l0PingPong ? l0_a_ping : l0_a_pong;
        AscendC::LocalTensor<IN_DTYPE> l0B = l0PingPong ? l0_b_ping : l0_b_pong;
        event_t l1AEvent = l1PingPong ? EVENT_ID0 : EVENT_ID1;
        event_t l1BEvent = l1PingPong ? EVENT_ID2 : EVENT_ID3;
        AscendC::LocalTensor<IN_DTYPE> l1A = l1PingPong ? l1_a_ping : l1_a_pong;
        AscendC::LocalTensor<IN_DTYPE> l1B = l1PingPong ? l1_b_ping : l1_b_pong;

        if (kPartIdx == 0) {
            WAIT_FLAG(MTE2, MTE1, l1AEvent);
        }
        WAIT_FLAG(M, MTE1, l0Event);
        l1_to_l0_a<ArchType::ASCEND_V200, IN_DTYPE, false, PpMatMulNS::DataFormat::ZN, PpMatMulNS::DataFormat::ZZ>(
            l0A, l1A[kPartIdx * kPartLen * tile.mRound], tile.mRound, k0Round, 1, tile.mRound / BLOCK_SIZE_16,
            k0Round / BLOCK_SIZE_32, 1);
        if (kPartIdx == kPartLoop - 1) {
            SET_FLAG(MTE1, MTE2, l1AEvent);
        }
        if (kPartIdx == 0) {
            WAIT_FLAG(MTE2, MTE1, l1BEvent);
        }

        const uint32_t srcOffset = kPartIdx * kPartLen * tile.nRound;
        l1_to_l0_b<ArchType::ASCEND_V200, IN_DTYPE, false, PpMatMulNS::DataFormat::VECTOR,
                   PpMatMulNS::DataFormat::VECTOR>(
            l0B, l1B[srcOffset], 0, k0Round * tile.nRound / CUBE_MATRIX_SIZE_512, 0, 1, 0, 0);
        if (kPartIdx == kPartLoop - 1) {
            SET_FLAG(MTE1, MTE2, l1BEvent);
        }

        const uint32_t mMmadActual = (tile.mActual == 1) ? CONST_2 : tile.mActual;
        SET_FLAG(MTE1, M, l0Event);
        WAIT_FLAG(MTE1, M, l0Event);
        if (kIdx == 0 && kPartIdx == 0) {
            BroadcastBiasToL0c(tile.mRound, tile.nRound);
        }
        AscendC::PipeBarrier<PIPE_M>();
        mmad<ArchType::ASCEND_V200, IN_DTYPE, IN_DTYPE, int32_t, false>(
            l0c, l0A, l0B, mMmadActual, tile.nActual, k0Actual, 0);
        SET_FLAG(M, MTE1, l0Event);
    }

    AICORE_ATTR FORCE_INLINE void RunKLoop(const TileParams &tile, uint32_t &l1PingPong)
    {
        const uint32_t mnMax = tile.mRound > tile.nRound ? tile.mRound : tile.nRound;
        const uint32_t kPartLen = L0AB_PINGPONG_BUFFER_LEN_INT8 / mnMax / BLOCK_SIZE_32 * BLOCK_SIZE_32;

        for (uint32_t kIdx = 0; kIdx < k_loop_; ++kIdx) {
            const uint32_t kActual = (kIdx == k_loop_ - 1) ? k_ - kIdx * k0_ : k0_;
            const uint32_t kRound = RoundUp(kActual, BLOCK_SIZE_32);
            PrefetchNextKL1(tile, kIdx, l1PingPong);

            const uint32_t kPartLoop = CeilDiv(kActual, kPartLen);
            for (uint32_t kPartIdx = 0; kPartIdx < kPartLoop; ++kPartIdx) {
                RunKPartMmad(tile, kIdx, kPartIdx, kPartLoop, kPartLen, kActual, kRound, l1PingPong);
            }
            l1PingPong = 1 - l1PingPong;
        }
    }

#if __CCE_AICORE__ == 100
    AICORE_ATTR FORCE_INLINE void ConvertL0cToFp32(uint32_t mRound, uint32_t nRound) const
    {
        l0c_to_ub<ArchType::ASCEND_V200, int32_t, int32_t>(
            ub_c_i32, l0c.ReinterpretCast<int32_t>(), static_cast<uint16_t>(nRound / BLOCK_SIZE_16),
            static_cast<uint16_t>(mRound / BLOCK_SIZE_16), static_cast<uint16_t>(0), static_cast<uint16_t>(0));
        AscendC::PipeBarrier<PIPE_V>();

        SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
        const uint32_t repeatCount = (mRound * nRound / 64) / 255;
        const uint32_t repeatRemainder = (mRound * nRound / 64) % 255;
        for (uint32_t i = 0; i < repeatCount; ++i) {
            conv_v<ArchType::ASCEND_V200, int32_t, float>(ub_c_fp32[i * MAX_NUMEL_INST_B32],
                                                          ub_c_i32[i * MAX_NUMEL_INST_B32], 255, 1, 1, 8, 8);
        }
        conv_v<ArchType::ASCEND_V200, int32_t, float>(ub_c_fp32[repeatCount * MAX_NUMEL_INST_B32],
                                                      ub_c_i32[repeatCount * MAX_NUMEL_INST_B32], repeatRemainder, 1,
                                                      1, 8, 8);
        AscendC::PipeBarrier<PIPE_V>();
    }

    AICORE_ATTR FORCE_INLINE void ApplyScaleToFp32(uint32_t mRound, uint32_t nRound) const
    {
        const uint32_t count = nRound / BLOCK_SIZE_16;
        const uint32_t mRepeatCount = mRound / 255;
        const uint32_t mRepeatRemainder = mRound % 255;
        SetVectorMask<int8_t>((uint64_t)0x0, (uint64_t)0xffff);
        for (uint32_t i = 0; i < count; ++i) {
            if (mRepeatCount > 0) {
                mul_v<ArchType::ASCEND_V200, float>(ub_c_fp32[i * mRound * BLOCK_SIZE_16],
                                                    ub_c_fp32[i * mRound * BLOCK_SIZE_16], ub_scale[i * BLOCK_SIZE_16],
                                                    255, 1, 1, 1, 2, 2, 0);
            }
            mul_v<ArchType::ASCEND_V200, float>(ub_c_fp32[i * mRound * BLOCK_SIZE_16 + mRepeatCount * 255 * BLOCK_SIZE_16],
                                                ub_c_fp32[i * mRound * BLOCK_SIZE_16 + mRepeatCount * 255 * BLOCK_SIZE_16],
                                                ub_scale[i * BLOCK_SIZE_16], mRepeatRemainder, 1, 1, 1, 2, 2, 0);
        }
        AscendC::PipeBarrier<PIPE_V>();
    }

    AICORE_ATTR FORCE_INLINE void ConvertFp32ToHalf(uint32_t mRound, uint32_t nRound) const
    {
        const uint32_t repeatCount = (mRound * nRound / 64) / 255;
        const uint32_t repeatRemainder = (mRound * nRound / 64) % 255;
        SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
        for (uint32_t i = 0; i < repeatCount; ++i) {
            conv_v<ArchType::ASCEND_V200, float, half>(ub_c[i * MAX_NUMEL_INST_B32],
                                                       ub_c_fp32[i * MAX_NUMEL_INST_B32], 255, 1, 1, 4, 8);
        }
        conv_v<ArchType::ASCEND_V200, float, half>(ub_c[repeatCount * MAX_NUMEL_INST_B32],
                                                   ub_c_fp32[repeatCount * MAX_NUMEL_INST_B32], repeatRemainder, 1, 1,
                                                   4, 8);
    }
#else
    AICORE_ATTR FORCE_INLINE void CopyL0cToUbHalf(uint32_t mRound, uint32_t nRound) const
    {
        l0c_to_ub<ArchType::ASCEND_V200, int32_t, half>(
            ub_c, l0c, static_cast<uint16_t>(nRound / BLOCK_SIZE_16),
            static_cast<uint16_t>(mRound / BLOCK_SIZE_16), static_cast<uint16_t>(0), static_cast<uint16_t>(0));
    }
#endif

    AICORE_ATTR FORCE_INLINE void LoadScaleToUb(const TileParams &tile) const
    {
        WAIT_FLAG(V, MTE2, EVENT_ID1);
        gm_to_ub<ArchType::ASCEND_V200, DESCALE_TYPE>(ub_scale, gm_scale[tile.bIdx * n_ + tile.nIdx * n0_], 0, 1,
                                                      tile.nRound / UB_SCALE_BLOCK_SIZE, 0, 0);
        SET_FLAG(M, V, EVENT_ID0);
        WAIT_FLAG(M, V, EVENT_ID0);
        WAIT_FLAG(MTE3, V, EVENT_ID0);
        SET_FLAG(MTE2, V, EVENT_ID1);
        WAIT_FLAG(MTE2, V, EVENT_ID1);
    }

    AICORE_ATTR FORCE_INLINE void DequantOutput(const TileParams &tile) const
    {
#if __CCE_AICORE__ == 100
        ConvertL0cToFp32(tile.mRound, tile.nRound);
        ApplyScaleToFp32(tile.mRound, tile.nRound);
        ConvertFp32ToHalf(tile.mRound, tile.nRound);
#else
        CopyL0cToUbHalf(tile.mRound, tile.nRound);
#endif
    }

    AICORE_ATTR FORCE_INLINE void ApplyM1Padding(uint32_t mActual, uint32_t mRound, uint32_t nRound) const
    {
        if (mActual != 1) {
            return;
        }
        SetVectorMask<int8_t>((uint64_t)0x0, (uint64_t)0xffff);
        half zero = 0;
        for (uint32_t i = 0; i < nRound / BLOCK_SIZE_16; i++) {
            const uint64_t currOffsetC = i * mRound * BLOCK_SIZE_16 + mActual * BLOCK_SIZE_16;
            muls_v<ArchType::ASCEND_V200, half>(ub_c[currOffsetC], ub_c[currOffsetC], zero, 1, 1, 1, 2, 2);
        }
    }

    AICORE_ATTR FORCE_INLINE void StoreTileOutput(const TileParams &tile) const
    {
        SET_FLAG(V, MTE2, EVENT_ID1);
        ApplyM1Padding(tile.mActual, tile.mRound, tile.nRound);
        SET_FLAG(V, M, EVENT_ID0);
        SET_FLAG(V, MTE3, EVENT_ID0);
        WAIT_FLAG(V, MTE3, EVENT_ID0);
        const uint64_t dstOffset =
            tile.bIdx * tile.mOrgUp * tile.nOrgUp + tile.nIdx * n0_ * tile.mOrgUp + tile.mIdx * m0_ * BLOCK_SIZE_16;
        ub_to_gm<ArchType::ASCEND_V200, OUT_TYPE, PpMatMulNS::DataFormat::NZ, PpMatMulNS::DataFormat::NZ>(
            gm_c[dstOffset], ub_c, tile.mRound, tile.mRound, tile.mOrgUp, tile.nRound, tile.nRound, tile.nOrgUp);
        SET_FLAG(MTE3, V, EVENT_ID0);
    }

    AICORE_ATTR FORCE_INLINE void ProcessOneTile(uint32_t loopIdx, uint32_t &l1PingPong)
    {
        TileParams tile;
        CalcTileParams(loopIdx, tile);
        LoadL1Inputs(tile, l1PingPong);
        LoadBiasToUb(tile);
        RunKLoop(tile, l1PingPong);
        AscendC::PipeBarrier<PIPE_MTE2>();
        LoadScaleToUb(tile);
        DequantOutput(tile);
        StoreTileOutput(tile);
    }

    AICORE_ATTR FORCE_INLINE void Process()
    {
        SetProcessFlags();
        uint32_t l1PingPong = 1;
        for (uint32_t loopIdx = block_idx; loopIdx < core_loop_; loopIdx += block_num) {
            ProcessOneTile(loopIdx, l1PingPong);
        }
        WaitProcessFlags();
    }

public:
    OnChipBuffer<ArchType::ASCEND_V200> buf;
private:
    AscendC::GlobalTensor<IN_DTYPE> gm_a;
    AscendC::GlobalTensor<IN_DTYPE> gm_b;
    AscendC::GlobalTensor<OUT_TYPE> gm_c;
    AscendC::GlobalTensor<BIAS_TYPE> gm_bias;
    AscendC::GlobalTensor<DESCALE_TYPE> gm_scale;

    AscendC::LocalTensor<IN_DTYPE> l1_a_ping = buf.GetBuffer<BufferType::ASCEND_CB, IN_DTYPE>(0);
    AscendC::LocalTensor<IN_DTYPE> l1_a_pong = buf.GetBuffer<BufferType::ASCEND_CB, IN_DTYPE>(0);
    AscendC::LocalTensor<IN_DTYPE> l1_b_ping = buf.GetBuffer<BufferType::ASCEND_CB, IN_DTYPE>(0);
    AscendC::LocalTensor<IN_DTYPE> l1_b_pong = buf.GetBuffer<BufferType::ASCEND_CB, IN_DTYPE>(0);
    AscendC::LocalTensor<IN_DTYPE> l0_a_ping = buf.GetBuffer<BufferType::ASCEND_L0A, IN_DTYPE>(0);
    AscendC::LocalTensor<IN_DTYPE> l0_a_pong = buf.GetBuffer<BufferType::ASCEND_L0A, IN_DTYPE>(0);
    AscendC::LocalTensor<IN_DTYPE> l0_b_ping = buf.GetBuffer<BufferType::ASCEND_L0B, IN_DTYPE>(0);
    AscendC::LocalTensor<IN_DTYPE> l0_b_pong = buf.GetBuffer<BufferType::ASCEND_L0B, IN_DTYPE>(0);
    AscendC::LocalTensor<int32_t> l0c = buf.GetBuffer<BufferType::ASCEND_L0C, int32_t>(0);
    AscendC::LocalTensor<half> ub_c = buf.GetBuffer<BufferType::ASCEND_UB, half>(0);
#if __CCE_AICORE__ == 100
    AscendC::LocalTensor<float> ub_c_fp32 = buf.GetBuffer<BufferType::ASCEND_UB, float>(0);
    AscendC::LocalTensor<int32_t> ub_c_i32 = buf.GetBuffer<BufferType::ASCEND_UB, int32_t>(0);
#endif
    AscendC::LocalTensor<DESCALE_TYPE> ub_scale = buf.GetBuffer<BufferType::ASCEND_UB, DESCALE_TYPE>(0);
    AscendC::LocalTensor<BIAS_TYPE> ub_bias = buf.GetBuffer<BufferType::ASCEND_UB, BIAS_TYPE>(0);
    uint32_t b_{0};
    uint32_t m_{0};
    uint32_t k_{0};
    uint32_t n_{0};
    uint32_t m0_{0};
    uint32_t k0_{0};
    uint32_t n0_{0};
    uint32_t m_loop_{0};
    uint32_t k_loop_{0};
    uint32_t n_loop_{0};
    uint32_t core_loop_{0};
    uint32_t swizzle_cnt_{0};
};

#endif
}

#endif  // PP_MATMUL_KERNEL_H
