/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PP_MATMUL_I8_NZ_COMPRESS_H
#define PP_MATMUL_I8_NZ_COMPRESS_H

#include "kernels/utils/kernel/common.h"
#include "kernels/utils/kernel/mem.h"
#include "kernels/utils/kernel/iterator.h"
#include "kernels/utils/kernel/mma.h"
#include "kernels/utils/kernel/utils.h"
#include "kernels/utils/kernel/simd.h"

#define __force_inline__ inline __attribute__((always_inline))

constexpr uint32_t BLOCK_SIZE_32 = 32;
constexpr uint32_t CUBE_BLOCK_SIZE_INT8 = 512;
constexpr uint32_t BLOCK_SIZE_16 = 16;
constexpr uint32_t BLOCK_SIZE_K = 32;
constexpr uint32_t M_TILE_LIMIT = 64;
constexpr uint32_t K_TILE_LIMIT = 256;
constexpr uint32_t L0AB_PINGPONG_BUFFER_LEN = 32 * 1024;

__aicore__ __force_inline__ uint32_t CeilDivKernel(const uint32_t dividend, const uint32_t divisor)
{
    if (divisor == 0) {
        return UINT32_MAX;
    }
    return (dividend + divisor - 1) / divisor;
}

__aicore__ __force_inline__ uint32_t RoundUpKernel(const uint32_t val, const uint32_t align)
{
    if (align == 0) {
        return 0;
    }
    return (val + align - 1) / align * align;
}

__aicore__ __force_inline__ uint32_t MinKernel(const uint32_t a, const uint32_t b)
{
    return a < b ? a : b;
}

#if defined(__DAV_C100__) || defined(__DAV_M200__)

template <uint32_t SWIZZL_DIR, bool TRANSPOSE_A, bool TRANSPOSE_B, bool SPLIT_K = false,
          typename IN_DTYPE = int8_t, typename DESCALE_TYPE = uint64_t, typename BIAS_TYPE = int32_t>
class PpMatmulI8NzCompress {
public:
    __aicore__ explicit PpMatmulI8NzCompress()
    {
        SetPadding<uint64_t>((uint64_t)0x0);
        SetAtomicnone();
        set_ctrl(sbitset1(get_ctrl(), 62));
        SetMasknorm();
    }

    __aicore__ __force_inline__ void Init(
        __gm__ uint8_t *__restrict__ A, __gm__ uint8_t *__restrict__ B,
        __gm__ uint8_t *__restrict__ bias, __gm__ uint8_t *__restrict__ scale,
        __gm__ uint8_t *__restrict__ compress_index, __gm__ uint8_t *__restrict__ C,
        int32_t b, int32_t m, int32_t k, int32_t n,
        int32_t m0, int32_t k0, int32_t n0,
        int32_t m_loop, int32_t k_loop, int32_t n_loop,
        int32_t core_loop, int32_t swizzl_cnt,
        int32_t copress_tiling_k, int32_t copress_tiling_n, int32_t compress_overlap_n)
    {
        gm_a.SetGlobalBuffer(reinterpret_cast<__gm__ IN_DTYPE *>(A));
        gm_b.SetGlobalBuffer(reinterpret_cast<__gm__ IN_DTYPE *>(B));
        gm_c.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(C));
        gm_bias.SetGlobalBuffer(reinterpret_cast<__gm__ BIAS_TYPE *>(bias));
        gm_scale.SetGlobalBuffer(reinterpret_cast<__gm__ DESCALE_TYPE *>(scale));
        gm_compress_index.SetGlobalBuffer(reinterpret_cast<__gm__ IN_DTYPE *>(compress_index));
        b_ = b;
        m_ = m;
        k_ = k;
        n_ = n;
        m0_ = m0;
        k0_ = m0 > M_TILE_LIMIT ? MinKernel(k0, K_TILE_LIMIT) : k0;
        n0_ = n0;
        m_org_ = m;
        n_org_ = n;
        m_loop_ = m_loop;
        k_loop_ = CeilDivKernel(k, k0_);
        n_loop_ = n_loop;
        core_loop_ = core_loop;
        swizzl_cnt_ = swizzl_cnt;
        copress_tiling_k_ = copress_tiling_k;
        copress_tiling_n_ = copress_tiling_n;
        compress_overlap_n_ = compress_overlap_n;
        n_compress_num = CeilDivKernel(n_, copress_tiling_n_ * 16);
        k_compress_num = CeilDivKernel(k_, copress_tiling_k_ * 32);
        compress_size = copress_tiling_k_ * copress_tiling_n_ * CUBE_BLOCK_SIZE_INT8;

        l1_a_ping = buf.template GetBuffer<BufferType::ASCEND_CB, IN_DTYPE>(0);
        l1_a_pong = buf.template GetBuffer<BufferType::ASCEND_CB, IN_DTYPE>(256 * 1024);
        l1_b_ping = buf.template GetBuffer<BufferType::ASCEND_CB, IN_DTYPE>(512 * 1024);
        l1_b_pong = buf.template GetBuffer<BufferType::ASCEND_CB, IN_DTYPE>(768 * 1024);
        l0_a_ping = buf.template GetBuffer<BufferType::ASCEND_L0A, IN_DTYPE>(0);
        l0_a_pong = buf.template GetBuffer<BufferType::ASCEND_L0A, IN_DTYPE>(32768);
        l0_b_ping = buf.template GetBuffer<BufferType::ASCEND_L0B, IN_DTYPE>(0);
        l0_b_pong = buf.template GetBuffer<BufferType::ASCEND_L0B, IN_DTYPE>(32768);
        ub_c = buf.template GetBuffer<BufferType::ASCEND_UB, half>(0 + 8 * 1024);
        ub_bias = buf.template GetBuffer<BufferType::ASCEND_UB, BIAS_TYPE>(131072 + 8 * 1024);
        ub_scale = buf.template GetBuffer<BufferType::ASCEND_UB, DESCALE_TYPE>(0);
    }

    __aicore__ __force_inline__ void GetIdx(uint32_t loop_idx, uint32_t &m_idx, uint32_t &n_idx)
    {
        uint32_t in_batch_idx = loop_idx % (m_loop_ * n_loop_);
        if constexpr (SWIZZL_DIR == 0) {
            int32_t tile_block_loop = (m_loop_ + swizzl_cnt_ - 1) / swizzl_cnt_;
            int32_t tile_block_idx = in_batch_idx / (swizzl_cnt_ * n_loop_);
            int32_t in_tile_block_idx = in_batch_idx % (swizzl_cnt_ * n_loop_);

            int32_t n_row = swizzl_cnt_;
            if (tile_block_idx == tile_block_loop - 1) {
                n_row = m_loop_ - swizzl_cnt_ * tile_block_idx;
            }
            m_idx = tile_block_idx * swizzl_cnt_ + in_tile_block_idx % n_row;
            n_idx = in_tile_block_idx / n_row;
            if (tile_block_idx % 2 != 0) {
                n_idx = n_loop_ - n_idx - 1;
            }
        } else if constexpr (SWIZZL_DIR == 1) {
            int32_t tile_block_loop = (n_loop_ + swizzl_cnt_ - 1) / swizzl_cnt_;
            int32_t tile_block_idx = in_batch_idx / (swizzl_cnt_ * m_loop_);
            int32_t in_tile_block_idx = in_batch_idx % (swizzl_cnt_ * m_loop_);

            int32_t n_col = swizzl_cnt_;
            if (tile_block_idx == tile_block_loop - 1) {
                n_col = n_loop_ - swizzl_cnt_ * tile_block_idx;
            }
            m_idx = in_tile_block_idx / n_col;
            n_idx = tile_block_idx * swizzl_cnt_ + in_tile_block_idx % n_col;
            if (tile_block_idx % 2 != 0) {
                m_idx = m_loop_ - m_idx - 1;
            }
        }
    }

    __aicore__ __force_inline__ void Process()
    {
        SET_FLAG(MTE1, MTE2, EVENT_ID0);
        SET_FLAG(MTE1, MTE2, EVENT_ID1);
        SET_FLAG(MTE1, MTE2, EVENT_ID2);
        SET_FLAG(MTE1, MTE2, EVENT_ID3);
        SET_FLAG(M, MTE1, EVENT_ID0);
        SET_FLAG(M, MTE1, EVENT_ID1);
        SET_FLAG(V, M, EVENT_ID0);
        SET_FLAG(MTE3, V, EVENT_ID0);

        WAIT_FLAG(MTE1, MTE2, EVENT_ID0);
        WAIT_FLAG(MTE1, MTE2, EVENT_ID1);
        WAIT_FLAG(MTE1, MTE2, EVENT_ID2);
        WAIT_FLAG(MTE1, MTE2, EVENT_ID3);
        WAIT_FLAG(M, MTE1, EVENT_ID0);
        WAIT_FLAG(M, MTE1, EVENT_ID1);
        WAIT_FLAG(V, M, EVENT_ID0);
        WAIT_FLAG(MTE3, V, EVENT_ID0);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

public:
    AsdopsBuffer<ArchType::ASCEND_V200> buf;

private:
    AscendC::GlobalTensor<IN_DTYPE> gm_a;
    AscendC::GlobalTensor<IN_DTYPE> gm_b;
    AscendC::GlobalTensor<half> gm_c;
    AscendC::GlobalTensor<BIAS_TYPE> gm_bias;
    AscendC::GlobalTensor<DESCALE_TYPE> gm_scale;
    AscendC::GlobalTensor<IN_DTYPE> gm_compress_index;
    AscendC::LocalTensor<IN_DTYPE> l1_a_ping;
    AscendC::LocalTensor<IN_DTYPE> l1_a_pong;
    AscendC::LocalTensor<IN_DTYPE> l1_b_ping;
    AscendC::LocalTensor<IN_DTYPE> l1_b_pong;
    AscendC::LocalTensor<IN_DTYPE> l0_a_ping;
    AscendC::LocalTensor<IN_DTYPE> l0_a_pong;
    AscendC::LocalTensor<IN_DTYPE> l0_b_ping;
    AscendC::LocalTensor<IN_DTYPE> l0_b_pong;
    AscendC::LocalTensor<int32_t> l0c = buf.template GetBuffer<BufferType::ASCEND_L0C, int32_t>(0);
    AscendC::LocalTensor<half> ub_c;
    AscendC::LocalTensor<DESCALE_TYPE> ub_scale;
    AscendC::LocalTensor<BIAS_TYPE> ub_bias;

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
    uint32_t m_org_{0};
    uint32_t n_org_{0};
    uint32_t core_loop_{0};
    uint32_t swizzl_cnt_{0};
    uint32_t copress_tiling_k_{0};
    uint32_t copress_tiling_n_{0};
    uint32_t compress_size{0};
    uint32_t compress_overlap_n_{0};
    uint32_t n_compress_num{0};
    uint32_t k_compress_num{0};
};

#endif // __DAV_C100__ || __DAV_M200__

#endif // PP_MATMUL_I8_NZ_COMPRESS_H
