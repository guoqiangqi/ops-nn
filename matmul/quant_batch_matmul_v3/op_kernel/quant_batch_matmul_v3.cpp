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
 * \file quant_batch_matmul_v3.cpp
 * \brief
 */

#include "quant_batch_matmul_v3.h"
#include "quant_batch_matmul_v3_init_output.h"
#if (defined(__CCE_AICORE__) && __CCE_AICORE__ == 220) || (defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003 || __NPU_ARCH__ == 3113))
#include "quant_batch_matmul_v3_cube_basic.h"
#if (ORIG_DTYPE_Y == DT_BF16 || ORIG_DTYPE_SCALE == DT_FLOAT)
#include "quant_batch_matmul_v3_bf16_basic.h"
#include "quant_batch_matmul_v3_bf16.h"
#include "quant_batch_matmul_v3_bf16_opt.h"
#include "quant_batch_matmul_v3_pertoken.h"
#include "quant_batch_matmul_v3_pertoken_basic.h"
#include "quant_batch_matmul_v3_pertoken_opt.h"
#endif
#endif
#include "kernel_operator.h"
#include "quant_batch_matmul_v3_tiling_key.h"
#include "quant_batch_matmul_v3_kernel_tiling_data.h"
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 200
#include "quant_batch_matmul_v3_pertoken_arch20.h"
#endif


#ifdef __CCE_KT_TEST__
#define __aicore__
#else
#define __aicore__ [aicore]
#endif
#include "kernel_operator.h"
#include "utils/kernel/common.h"
#include "utils/kernel/mem.h"
#include "utils/kernel/iterator.h"
#include "utils/kernel/mma.h"
#include "utils/kernel/utils.h"
#include "utils/kernel/simd.h"

#define __force_inline__ inline __attribute__((always_inline))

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
} // namespace


__aicore__ __force_inline__ uint32_t CeilDiv(const uint32_t dividend, const uint32_t divisor)
{
    if (divisor == 0) {
        return UINT32_MAX;
    }
    return (dividend + divisor - 1) / divisor;
}

__aicore__ __force_inline__ uint32_t RoundUp(const uint32_t val, const uint32_t align)
{
    if (align == 0) {
        return UINT32_MAX;
    }
    return (val + align - 1) / align * align;
}

__aicore__ __force_inline__ uint32_t Min(const uint32_t a, const uint32_t b) { return a < b ? a : b; }

#if defined(__DAV_C100__) || defined(__DAV_M200__)
template <uint32_t SWIZZL_DIR, bool TRANSPOSE_A, bool TRANSPOSE_B, bool SPLIT_K = false, typename IN_DTYPE = int8_t,
          typename DESCALE_TYPE = uint64_t, typename BIAS_TYPE = int32_t, typename OUT_TYPE = half>
class PpMatmul {
public:
    __aicore__ explicit PpMatmul()
    {
        SetPadding<uint64_t>((uint64_t)0x0);
        SetAtomicnone();
        SetMasknorm();
    };

    __aicore__ __force_inline__ void Init(__gm__ uint8_t *__restrict__ A, __gm__ uint8_t *__restrict__ B,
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
        swizzl_cnt_ = tiling_data->swizzlCount;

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

    __aicore__ __force_inline__ void GetIdx(uint32_t loop_idx, uint64_t &m_idx, uint64_t &n_idx)
    {
        uint32_t in_batch_idx = loop_idx % (m_loop_ * n_loop_);
        if constexpr (SWIZZL_DIR == 0) { // Zn
            uint32_t tile_block_loop = (m_loop_ + swizzl_cnt_ - 1) / swizzl_cnt_;
            uint32_t tile_block_idx = in_batch_idx / (swizzl_cnt_ * n_loop_);
            uint32_t in_tile_block_idx = in_batch_idx % (swizzl_cnt_ * n_loop_);

            uint32_t n_row = swizzl_cnt_;
            if (tile_block_idx == tile_block_loop - 1) {
                n_row = m_loop_ - swizzl_cnt_ * tile_block_idx;
            }
            m_idx = tile_block_idx * swizzl_cnt_ + in_tile_block_idx % n_row;
            n_idx = in_tile_block_idx / n_row;
        } else if constexpr (SWIZZL_DIR == 1) { // Nz
            uint32_t tile_block_loop = (n_loop_ + swizzl_cnt_ - 1) / swizzl_cnt_;
            uint32_t tile_block_idx = in_batch_idx / (swizzl_cnt_ * m_loop_);
            uint32_t in_tile_block_idx = in_batch_idx % (swizzl_cnt_ * m_loop_);

            uint32_t n_col = swizzl_cnt_;
            if (tile_block_idx == tile_block_loop - 1) {
                n_col = n_loop_ - swizzl_cnt_ * tile_block_idx;
            }
            m_idx = in_tile_block_idx / n_col;
            n_idx = tile_block_idx * swizzl_cnt_ + in_tile_block_idx % n_col;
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
        SET_FLAG(V, MTE2, EVENT_ID1);
        SET_FLAG(V, MTE2, EVENT_ID0);
        uint32_t l1_ping_pong = 1;
        for (uint32_t loop_idx = block_idx; loop_idx < core_loop_; loop_idx += block_num) {
            uint64_t b_idx = loop_idx / (m_loop_ * n_loop_);
            uint64_t m_idx = 0, n_idx = 0;
            GetIdx(loop_idx, m_idx, n_idx);
            uint32_t m_actual = (m_idx == (m_loop_ - 1)) ? (m_ - m_idx * m0_) : m0_;
            uint32_t n_actual = (n_idx == (n_loop_ - 1)) ? (n_ - n_idx * n0_) : n0_;
            uint32_t m_round = RoundUp(m_actual, 16);
            uint32_t n_round = RoundUp(n_actual, 16);
            uint32_t k_actual = (k_loop_ == 1) ? k_ : k0_;
            uint32_t k_round = RoundUp(k_actual, BLOCK_SIZE_32);

            uint32_t m_org_up = RoundUp(m_, BLOCK_SIZE_16);
            uint32_t n_org_up = RoundUp(n_, BLOCK_SIZE_16);
            uint32_t k_org_up = RoundUp(k_, BLOCK_SIZE_32);

            uint64_t batch_m_k_offset = b_idx * m_org_up * k_org_up;
            uint64_t batch_k_n_offset = b_idx * n_org_up * k_org_up;
            uint64_t offset_a = batch_m_k_offset + m_idx * m0_ * BLOCK_SIZE_32;
            uint64_t offset_b = batch_k_n_offset + n_idx * n0_ * BLOCK_SIZE_32;

            AscendC::LocalTensor<IN_DTYPE> l1_a = l1_ping_pong ? l1_a_ping : l1_a_pong;
            AscendC::LocalTensor<IN_DTYPE> l1_b = l1_ping_pong ? l1_b_ping : l1_b_pong;

            event_t l1_a_event = l1_ping_pong ? EVENT_ID0 : EVENT_ID1;
            event_t l1_b_event = l1_ping_pong ? EVENT_ID2 : EVENT_ID3;
            WAIT_FLAG(MTE1, MTE2, l1_a_event);
            gm_to_l1<ArchType::ASCEND_V200, IN_DTYPE, DataFormat::NZ, DataFormat::NZ>(
                l1_a, gm_a[offset_a], m_actual, m_round, m_org_up, k_actual, k_round, k_org_up);
            SET_FLAG(MTE2, MTE1, l1_a_event);

            WAIT_FLAG(MTE1, MTE2, l1_b_event);
            gm_to_l1<ArchType::ASCEND_V200, IN_DTYPE, DataFormat::NZ, DataFormat::NZ>(
                l1_b, gm_b[offset_b], n_actual, n_round, n_org_up, k_actual, k_round, k_org_up);
            SET_FLAG(MTE2, MTE1, l1_b_event);

            WAIT_FLAG(V, MTE2, EVENT_ID0);
            gm_to_ub<ArchType::ASCEND_V200, BIAS_TYPE>(ub_bias, gm_bias[b_idx * n_ + n_idx * n0_],
                                                       0,           // sid
                                                       1,           // nBurst
                                                       n_round / 8, // lenBurst
                                                       0,           // srcStride
                                                       0            // dstStride
            );
            SET_FLAG(MTE2, V, EVENT_ID0);

            uint32_t src_offset = 0;
            uint32_t dst_offset = 0;
            uint32_t mn_max = m_round > n_round ? m_round : n_round;
            uint32_t k_part_len = L0AB_PINGPONG_BUFFER_LEN_INT8 / mn_max / BLOCK_SIZE_32 * BLOCK_SIZE_32;

            uint32_t last_kloop = k_loop_ - 1;
            uint64_t offset_a_next = 0;
            uint64_t offset_b_next = 0;
            uint32_t k_actual_next = 0;
            uint32_t k_round_next = 0;

            for (uint32_t k_idx = 0; k_idx < k_loop_; ++k_idx) {
                uint32_t k_actual = (k_idx == k_loop_ - 1) ? k_ - k_idx * k0_ : k0_;
                uint32_t k_round = RoundUp(k_actual, BLOCK_SIZE_32);

                AscendC::LocalTensor<IN_DTYPE> l1_a = l1_ping_pong ? l1_a_ping : l1_a_pong;
                AscendC::LocalTensor<IN_DTYPE> l1_b = l1_ping_pong ? l1_b_ping : l1_b_pong;

                event_t l1_a_event = l1_ping_pong ? EVENT_ID0 : EVENT_ID1;
                event_t l1_b_event = l1_ping_pong ? EVENT_ID2 : EVENT_ID3;

                if (k_idx < last_kloop) {
                    offset_a_next =
                        b_idx * m_org_up * k_org_up + (k_idx + 1) * k0_ * m_org_up + m_idx * m0_ * BLOCK_SIZE_32;
                    offset_b_next =
                        b_idx * n_org_up * k_org_up + (k_idx + 1) * k0_ * n_org_up + n_idx * n0_ * BLOCK_SIZE_32;
                    AscendC::LocalTensor<IN_DTYPE> l1_buf_a_next = (1 - l1_ping_pong) ? l1_a_ping : l1_a_pong;
                    AscendC::LocalTensor<IN_DTYPE> l1_buf_b_next = (1 - l1_ping_pong) ? l1_b_ping : l1_b_pong;
                    event_t l1_a_event_next = (1 - l1_ping_pong) ? EVENT_ID0 : EVENT_ID1;
                    event_t l1_b_event_next = (1 - l1_ping_pong) ? EVENT_ID2 : EVENT_ID3;

                    uint32_t k_actual_next = ((k_idx + 1) == last_kloop) ? (k_ - (k_idx + 1) * k0_) : k0_;
                    uint32_t k_round_next = RoundUp(k_actual_next, BLOCK_SIZE_32);

                    WAIT_FLAG(MTE1, MTE2, l1_a_event_next);
                    gm_to_l1<ArchType::ASCEND_V200, IN_DTYPE, DataFormat::NZ, DataFormat::NZ>(
                        l1_buf_a_next, gm_a[offset_a_next], m_actual, m_round, m_org_up, k_actual_next, k_round_next,
                        k_org_up);
                    SET_FLAG(MTE2, MTE1, l1_a_event_next);

                    WAIT_FLAG(MTE1, MTE2, l1_b_event_next);
                    gm_to_l1<ArchType::ASCEND_V200, IN_DTYPE, DataFormat::NZ, DataFormat::NZ>(
                        l1_buf_b_next, gm_b[offset_b_next], n_actual, n_round, n_org_up, k_actual_next, k_round_next,
                        k_org_up);
                    SET_FLAG(MTE2, MTE1, l1_b_event_next);
                }

                uint32_t k_part_loop = CeilDiv(k_actual, k_part_len);
                for (uint32_t k_part_idx = 0; k_part_idx < k_part_loop; ++k_part_idx) {
                    uint32_t k0_round = k_part_idx < k_part_loop - 1 ? k_part_len : k_round - k_part_idx * k_part_len;
                    uint32_t k0_actual = k_part_idx < k_part_loop - 1 ? k_part_len : k_actual - k_part_idx * k_part_len;
                    uint32_t l0_ping_pong = 1 - k_part_idx % 2;
                    event_t l0_event = l0_ping_pong ? EVENT_ID0 : EVENT_ID1;
                    AscendC::LocalTensor<IN_DTYPE> l0_a = l0_ping_pong ? l0_a_ping : l0_a_pong;
                    AscendC::LocalTensor<IN_DTYPE> l0_b = l0_ping_pong ? l0_b_ping : l0_b_pong;
                    if (k_part_idx == 0) {
                        WAIT_FLAG(MTE2, MTE1, l1_a_event);
                    }
                    WAIT_FLAG(M, MTE1, l0_event);
                    l1_to_l0_a<ArchType::ASCEND_V200, IN_DTYPE, false, DataFormat::ZN, DataFormat::ZZ>(
                        l0_a, l1_a[k_part_idx * k_part_len * m_round], m_round, k0_round, 1, m_round / 16,
                        k0_round / 32, 1);
                    if (k_part_idx == k_part_loop - 1) {
                        SET_FLAG(MTE1, MTE2, l1_a_event);
                    }
                    if (k_part_idx == 0) {
                        WAIT_FLAG(MTE2, MTE1, l1_b_event);
                    }

                    src_offset = k_part_idx * k_part_len * n_round;
                    l1_to_l0_b<ArchType::ASCEND_V200, IN_DTYPE, false, DataFormat::VECTOR, DataFormat::VECTOR>(
                        l0_b,             // dst
                        l1_b[src_offset], // src
                        0,
                        k0_round * n_round / 512, // repeat
                        0,
                        1, // srcStride
                        0,
                        0 // dstStride
                    );
                    if (k_part_idx == k_part_loop - 1) {
                        SET_FLAG(MTE1, MTE2, l1_b_event);
                    }
                    uint32_t m_mmad_actual = (m_actual == 1) ? CONST_2 : m_actual;
                    SET_FLAG(MTE1, M, l0_event);
                    WAIT_FLAG(MTE1, M, l0_event);
                    if (k_idx == 0 && k_part_idx == 0) {
                        WAIT_FLAG(MTE2, V, EVENT_ID0);
                        for (uint32_t i = 0; i < n_round / BLOCK_SIZE_16; i++) {
                            for (uint32_t j = 0; j < m_round / BLOCK_SIZE_16; j++) {
                                AscendC::BroadCastVecToMM(
                                    l0c[i * m_round * BLOCK_SIZE_16 + j * BLOCK_SIZE_16 * BLOCK_SIZE_16],
                                    ub_bias[i * BLOCK_SIZE_16], 1, 1, 0, 0);
                            }
                        }
                        SET_FLAG(V, MTE2, EVENT_ID0);
                        SET_FLAG(V, M, EVENT_ID1);
                        WAIT_FLAG(V, M, EVENT_ID1);
                        WAIT_FLAG(V, M, EVENT_ID0);
                    }
                    AscendC::PipeBarrier<PIPE_M>();
                    mmad<ArchType::ASCEND_V200, IN_DTYPE, IN_DTYPE, int32_t, false>(l0c, l0_a, l0_b,
                                                                                    m_mmad_actual, // m
                                                                                    n_actual,      // n
                                                                                    k0_actual,     // k
                                                                                    0              // cmatrixInitVal
                    );
                    SET_FLAG(M, MTE1, l0_event);
                }
                l1_ping_pong = 1 - l1_ping_pong;
            }
            AscendC::PipeBarrier<PIPE_MTE2>();
            WAIT_FLAG(V, MTE2, EVENT_ID1);
            gm_to_ub<ArchType::ASCEND_V200, DESCALE_TYPE>(ub_scale, gm_scale[b_idx * n_ + n_idx * n0_],
                                                          0,                             // sid
                                                          1,                             // nBurst
                                                          n_round / UB_SCALE_BLOCK_SIZE, // lenBurst
                                                          0,                             // srcStride
                                                          0                              // dstStride
            );
            SET_FLAG(M, V, EVENT_ID0);
            WAIT_FLAG(M, V, EVENT_ID0);
            WAIT_FLAG(MTE3, V, EVENT_ID0);
            SET_FLAG(MTE2, V, EVENT_ID1);
            WAIT_FLAG(MTE2, V, EVENT_ID1);
#if __CCE_AICORE__ == 100
            l0c_to_ub<ArchType::ASCEND_V200, int32_t, int32_t>(ub_c_i32, l0c.ReinterpretCast<int32_t>(),
                                                               (uint16_t)(n_round / BLOCK_SIZE_16), // nBurst
                                                               (uint16_t)(m_round / BLOCK_SIZE_16), // lenBurst
                                                               (uint16_t)0,                         // srcStride
                                                               (uint16_t)0                          // dstStride
            );
            AscendC::PipeBarrier<PIPE_V>();

            SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
            uint32_t repeat_count = (m_round * n_round / 64) / 255;
            uint32_t repeat_remainder = (m_round * n_round / 64) % 255;
            for (uint32_t i = 0; i < repeat_count; ++i) {
                conv_v<ArchType::ASCEND_V200, int32_t, float>(ub_c_fp32[i * MAX_NUMEL_INST_B32], // dst
                                                              ub_c_i32[i * MAX_NUMEL_INST_B32],  // src
                                                              255,                               // repeat
                                                              1,                                 // dstBlockStride
                                                              1,                                 // srcBlockStride
                                                              8,                                 // dstRepeatStride
                                                              8);                                // srcRepeatStride
            }
            conv_v<ArchType::ASCEND_V200, int32_t, float>(ub_c_fp32[repeat_count * MAX_NUMEL_INST_B32], // dst
                                                          ub_c_i32[repeat_count * MAX_NUMEL_INST_B32],  // src
                                                          repeat_remainder,                             // repeat
                                                          1, // dstBlockStride
                                                          1, // srcBlockStride
                                                          8, // dstRepeatStride
                                                          8  // srcRepeatStride
            );
            AscendC::PipeBarrier<PIPE_V>();

            uint32_t count = n_round / 16;
            uint32_t m_repeat_count = m_round / 255;
            uint32_t m_repeat_remainder = m_round % 255;
            SetVectorMask<int8_t>((uint64_t)0x0, (uint64_t)0xffff);
            for (uint32_t i = 0; i < count; ++i) {
                if (m_repeat_count > 0) { // m_round 为 256时的处理，由于UB最大只能处理128K数据，max(m_round) = 256
                    mul_v<ArchType::ASCEND_V200, float>(ub_c_fp32[i * m_round * 16],
                                                        ub_c_fp32[i * m_round * 16], // src0
                                                        ub_scale[i * 16],            // src1
                                                        255,                         // repeat
                                                        1,                           // dstBlockStride
                                                        1,                           // src0BlockStride
                                                        1,                           // src1BlockStride
                                                        2,                           // dstRepeatStride
                                                        2,                           // src0RepeatStride
                                                        0                            // src1RepeatStride
                    );
                }
                // m_repeat_count为0时，等同于repeat计算m_round轮
                mul_v<ArchType::ASCEND_V200, float>(ub_c_fp32[i * m_round * 16 + m_repeat_count * 255 * 16],
                                                    ub_c_fp32[i * m_round * 16 + m_repeat_count * 255 * 16],
                                                    ub_scale[i * 16], m_repeat_remainder, 1, 1, 1, 2, 2, 0);
            }
            AscendC::PipeBarrier<PIPE_V>();

            SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
            for (uint32_t i = 0; i < repeat_count; ++i) {
                conv_v<ArchType::ASCEND_V200, float, half>(ub_c[i * MAX_NUMEL_INST_B32],      // dst
                                                           ub_c_fp32[i * MAX_NUMEL_INST_B32], // src
                                                           255,                               // repeat
                                                           1,                                 // dstBlockStride
                                                           1,                                 // srcBlockStride
                                                           4,                                 // dstRepeatStride
                                                           8                                  // srcRepeatStride
                );
            }
            conv_v<ArchType::ASCEND_V200, float, half>(ub_c[repeat_count * MAX_NUMEL_INST_B32], // dst
                                                       ub_c_fp32[repeat_count * MAX_NUMEL_INST_B32],
                                                       repeat_remainder, // repeat
                                                       1,                // dstBlockStride
                                                       1,                // srcBlockStride
                                                       4,                // dstRepeatStride
                                                       8                 // srcRepeatStride
            );
#else
            l0c_to_ub<ArchType::ASCEND_V200, int32_t, half>(ub_c, l0c,
                                                            (uint16_t)(n_round / BLOCK_SIZE_16), // nBurst
                                                            (uint16_t)(m_round / BLOCK_SIZE_16), // lenBurst
                                                            (uint16_t)0,                         // srcStride
                                                            (uint16_t)0                          // dstStride
            );
#endif
            SET_FLAG(V, MTE2, EVENT_ID1);
            if (m_actual == 1) {
                SetVectorMask<int8_t>((uint64_t)0x0, (uint64_t)0xffff);
                half zero = 0;
                for (uint32_t i = 0; i < n_round / BLOCK_SIZE_16; i++) {
                    uint64_t curr_offset_c = i * m_round * BLOCK_SIZE_16 + m_actual * BLOCK_SIZE_16;
                    muls_v<ArchType::ASCEND_V200, half>(ub_c[curr_offset_c], ub_c[curr_offset_c], zero, 1, 1, 1, 2, 2);
                }
            }
            SET_FLAG(V, M, EVENT_ID0);
            SET_FLAG(V, MTE3, EVENT_ID0);
            WAIT_FLAG(V, MTE3, EVENT_ID0);
            // dst_offset = b_idx * m_org_up * n_org_up + n_idx * n0_ * m_org_up + m_idx * m0_ * 16;
            // ub_to_gm<ArchType::ASCEND_V200, OUT_TYPE, DataFormat::NZ, DataFormat::NZ>(gm_c[dst_offset], ub_c, m_round,
            //                                                                           m_round, m_org_up, n_round, n_round, n_org_up);
            dst_offset = b_idx * m_ * n_ + n_idx * n0_ + m_idx * m0_ * n_;
            AscendC::DataCopy(gm_c[dst_offset], ub_c, AscendC::Nz2NdParamsFull(1, m_actual, n_round, 1, m_round, n_, 1));
            SET_FLAG(MTE3, V, EVENT_ID0);
        }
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

public:
    AsdopsBuffer<ArchType::ASCEND_V200> buf;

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
    uint32_t swizzl_cnt_{0};
};

// extern "C" __global__ __aicore__ void
// pp_matmul_int8_nz(__gm__ uint8_t *__restrict__ gm_a_, __gm__ uint8_t *__restrict__ gm_b_,
//                   __gm__ uint8_t *__restrict__ gm_bias_, __gm__ uint8_t *__restrict__ gm_scale_, __gm__ uint8_t *__restrict__ gm_pertoken_descale,
//                   __gm__ uint8_t *__restrict__ gm_c_, __gm__ uint8_t *__restrict__ tiling_data)
// {
//     SetPadding<uint64_t>((uint64_t)0x0);
//     SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
//     SetAtomicnone();
// #if __CCE_AICORE__ == 100
//     PpMatmul<0, false, true, false, int8_t, float, int32_t, half> kernel;
// #else
//     PpMatmul<0, false, true, false, int8_t, uint64_t, int32_t, half> kernel;
// #endif
//     AscendC::GlobalTensor<int32_t> gm_tiling;
//     gm_tiling.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(tiling_data));
//     AscendC::LocalTensor<int32_t> ub_tiling = kernel.buf.GetBuffer<BufferType::ASCEND_UB, int32_t>(0);
//     gm_to_ub<ArchType::ASCEND_V200, int32_t>(ub_tiling, gm_tiling,
//                                              0,                   // sid
//                                              1,                   // nBurst
//                                              512 / BLOCK_SIZE_32, // lenBurst
//                                              0,                   // srcStride
//                                              0                    // dstStride
//     );
//     SET_FLAG(MTE2, S, EVENT_ID0);
//     WAIT_FLAG(MTE2, S, EVENT_ID0);
//     kernel.Init(gm_a_, gm_b_, gm_bias_, gm_scale_, gm_c_, (__ubuf__ int32_t *)ub_tiling.GetPhyAddr());
//     kernel.Process();
// }

#endif

// if run with ttk without bias, can't get DTYPE_BIAS macro
#undef DTYPE_BIAS
#if defined(ORIG_DTYPE_X1) && defined(DT_INT8) && ORIG_DTYPE_X1 == DT_INT8
    // s8->s32
    #define DTYPE_BIAS int32_t
#else
    // fp8/hif8->fp32
    #define DTYPE_BIAS float
#endif

#if (defined(ORIG_DTYPE_X1) && defined(ORIG_DTYPE_SCALE))
#define SUPPORT_PERBLOCK             \
    (ORIG_DTYPE_SCALE == DT_FLOAT && \
     (ORIG_DTYPE_X1 == DT_HIFLOAT8 || ORIG_DTYPE_X1 == DT_FLOAT8_E4M3FN || ORIG_DTYPE_X1 == DT_FLOAT8_E5M2))
#else
#define SUPPORT_PERBLOCK false
#endif

#undef ORIG_DTYPE_PERTOKEN_SCALE
#undef DTYPE_PERTOKEN_SCALE
#define ORIG_DTYPE_PERTOKEN_SCALE DT_FLOAT
#define DTYPE_PERTOKEN_SCALE float

using namespace AscendC;
using namespace matmul;

#ifndef FORMAT_FRACTAL_NZ
#define FORMAT_FRACTAL_NZ
#endif

#if defined(FORMAT_X1) && FORMAT_X1 == FORMAT_FRACTAL_NZ
constexpr CubeFormat format_x1 = CubeFormat::NZ;
#else
constexpr CubeFormat format_x1 = CubeFormat::ND;
#endif

#if defined(FORMAT_X2) && FORMAT_X2 == FORMAT_FRACTAL_NZ
constexpr CubeFormat format_x2 = CubeFormat::NZ;
#else
constexpr CubeFormat format_x2 = CubeFormat::ND;
#endif

#if defined(FORMAT_Y) && FORMAT_Y == FORMAT_FRACTAL_NZ
constexpr CubeFormat format_y = CubeFormat::NZ;
#else
constexpr CubeFormat format_y = CubeFormat::ND;
#endif

#if defined(ORIG_DTYPE_X1) && defined(DT_INT8) && ORIG_DTYPE_X1 == DT_INT8
    #define DTYPE_LOC_LOCAL int32_t
#else
    #define DTYPE_LOC_LOCAL float
#endif

#define INVOKE_QUANT_BATCH_MATMUL_V3_CUBE_IMPL(transposeX1, transposeX2)                                          \
    do {                                                                                                          \
        GET_TILING_DATA(tilingData, tiling); \
        const QuantBatchMatmulV3TilingData *qBmmV3TilingData = &tilingData;                                       \
        QuantBatchMatmulV3BaseKernel<DTYPE_X1, DTYPE_X2, DTYPE_SCALE, DTYPE_Y, FORMAT_X1, FORMAT_X2, transposeX1, \
                                     transposeX2, QuantBatchMatmulV3Update> op;                                   \
        op.Init(x1, x2, scale, bias, y, user1, qBmmV3TilingData, &tPipe);                                         \
        op.Process();                                                                                             \
    } while (0)

#define INVOKE_QUANT_BATCH_MATMUL_DEQUANT_BF16_IMPL(transposeX1, transposeX2)                             \
    do {                                                                                                  \
        GET_TILING_DATA(tilingData, tiling); \
        const QuantBatchMatmulV3TilingData *qBmmV3TilingData = &tilingData;                               \
        const TCubeTiling *mmTiling = &(qBmmV3TilingData->matmulTiling);                                  \
        BmmDequantBf16<DTYPE_X1, DTYPE_X2, FORMAT_X1, FORMAT_X2, DTYPE_SCALE, DTYPE_Y, transposeX1, transposeX2> op; \
        REGIST_MATMUL_OBJ(&tPipe, GetSysWorkSpacePtr(), op.mm, mmTiling);                                 \
        op.Init(x1, x2, bias, scale, y, user1, qBmmV3TilingData, &tPipe);                                 \
        op.Process();                                                                                     \
        tPipe.Destroy();                                                                                  \
    } while (0)

#define INVOKE_QUANT_BATCH_MATMUL_DEQUANT_BF16_OPT_IMPL(transposeX1, transposeX2)                            \
    do {                                                                                                     \
        GET_TILING_DATA(tilingData, tiling); \
        const QuantBatchMatmulV3TilingData *qBmmV3TilingData = &tilingData;                                  \
        BmmDequantBf16Opt<DTYPE_X1, DTYPE_X2, FORMAT_X1, FORMAT_X2, DTYPE_SCALE, DTYPE_Y, transposeX1, transposeX2> op; \
        op.Init(x1, x2, bias, scale, y, user1, qBmmV3TilingData, &tPipe);                                    \
        op.Process();                                                                                        \
        tPipe.Destroy();                                                                                     \
    } while (0)

#define INVOKE_QUANT_BATCH_MATMUL_DEQUANT_PERTOKEN_IMPL(transposeX1, transposeX2)                             \
    do {                                                                                                      \
        GET_TILING_DATA(tilingData, tiling); \
        const QuantBatchMatmulV3TilingData *qBmmV3TilingData = &tilingData;                                   \
        const TCubeTiling *mmTiling = &(qBmmV3TilingData->matmulTiling);                                      \
        BmmDequantPertoken<DTYPE_X1, DTYPE_X2, FORMAT_X1, FORMAT_X2, DTYPE_SCALE, DTYPE_Y, transposeX1, transposeX2> op; \
        REGIST_MATMUL_OBJ(&tPipe, GetSysWorkSpacePtr(), op.mm, mmTiling);                                     \
        op.Init(x1, x2, bias, scale, pertokenScale, y, user1, qBmmV3TilingData, &tPipe);                      \
        op.Process();                                                                                         \
        tPipe.Destroy();                                                                                      \
    } while (0)

#define INVOKE_QUANT_BATCH_MATMUL_DEQUANT_PERTOKEN_OPT_IMPL(transposeX1, transposeX2)                            \
    do {                                                                                                         \
        GET_TILING_DATA(tilingData, tiling); \
        const QuantBatchMatmulV3TilingData *qBmmV3TilingData = &tilingData;                                      \
        BmmDequantPertokenOpt<DTYPE_X1, DTYPE_X2, FORMAT_X1, FORMAT_X2, DTYPE_SCALE, DTYPE_Y, transposeX1, transposeX2> op; \
        op.Init(x1, x2, bias, scale, pertokenScale, y, user1, qBmmV3TilingData, &tPipe);                         \
        op.Process();                                                                                            \
        tPipe.Destroy();                                                                                         \
    } while (0)

#define INVOKE_QUANT_BATCH_MATMUL_DEQUANT_PERTOKEN_BASIC_IMPL(transposeX1, transposeX2)                      \
    do {                                                                                                     \
        GET_TILING_DATA(tilingData, tiling); \
        const QuantBatchMatmulV3TilingData *qBmmV3TilingData = &tilingData;                                  \
        BmmDequantPertokenBasic<DTYPE_X1, DTYPE_X2, DTYPE_SCALE, DTYPE_Y, FORMAT_X1, FORMAT_X2, transposeX1, \
                                transposeX2, QuantBatchMatmulV3Update> op;                                   \
        op.Init(x1, x2, scale, bias, pertokenScale, y, user1, qBmmV3TilingData, &tPipe);                     \
        op.Process();                                                                                        \
        tPipe.Destroy();                                                                                     \
    } while (0)

#define INVOKE_QUANT_BATCH_MATMUL_DEQUANT_BASIC_BLOCK_IMPL(transposeX1, transposeX2)                                  \
    do {                                                                                                              \
        GET_TILING_DATA(tilingData, tiling); \
        const QuantBatchMatmulV3TilingData *qBmmV3TilingData = &tilingData;                                           \
        BmmBasicDequantBf16<DTYPE_X1, DTYPE_X2, DTYPE_SCALE, DTYPE_Y, FORMAT_X1, FORMAT_X2, transposeX1, transposeX2, \
                            QuantBatchMatmulV3Update>  op;                                                            \
        op.Init(x1, x2, scale, bias, y, user1, qBmmV3TilingData, &tPipe);                                             \
        op.Process();                                                                                                 \
        tPipe.Destroy();                                                                                              \
    } while (0)

#define INVOKE_QUANT_BATCH_MATMUL_DEQUANT_SPLITK_IMPL(transposeX1, transposeX2)                         \
    do {                                                                                                \
        GET_TILING_DATA(tilingData, tiling); \
        BmmDequantInitOutput<DTYPE_Y> clearOp;                                                          \
        clearOp.Init(y, user1, &tilingData, &tPipe);                                                    \
        clearOp.Process();                                                                              \
        tPipe.Destroy();                                                                                \
        TPipe tPipeOp;                                                                                  \
        BmmDequant<DTYPE_X1, DTYPE_X2, FORMAT_X1, FORMAT_X2, int32_t, uint64_t, DTYPE_Y, transposeX1, transposeX2, \
                   BMM_DEQUANT_PRELOAD_CFG> op;                                                         \
        op.Init(x1, x2, bias, scale, y, user1, &tilingData, &tPipeOp);                                  \
        op.Process(true);                                                                               \
    } while (0)

#define INVOKE_QUANT_BATCH_MATMUL_PERTOKEN_ARCH20_IMPL(templateClass)                                                 \
    do {                                                                                                              \
        GET_TILING_DATA_WITH_STRUCT(QuantMatmulPertokenTilingDataArch20, tilingData, tiling); \
        if (tilingData.swizzleDirect == 0 && tilingData.withBias == false) {               \
            templateClass<0, false> op;                                    \
            op.Init(x1, x2, bias, scale, pertokenScale, y, &tilingData);                                                              \
            op.Process();                                                                                             \
        } else if (tilingData.swizzleDirect == 0 && tilingData.withBias == true) {         \
            templateClass<0, true> op;                                     \
            op.Init(x1, x2, bias, scale, pertokenScale, y, &tilingData);                                                              \
            op.Process();                                                                                             \
        } else if (tilingData.swizzleDirect == 1 && tilingData.withBias == false) {         \
            templateClass<1, false> op;                                     \
            op.Init(x1, x2, bias, scale, pertokenScale, y, &tilingData);                                                              \
            op.Process();                                                                                             \
        } else if (tilingData.swizzleDirect == 1 && tilingData.withBias == true) {          \
            templateClass<1, true> op;                                      \
            op.Init(x1, x2, bias, scale, pertokenScale, y, &tilingData);                                                              \
            op.Process();                                                                                             \
        }                                                                                                             \
    } while (0)

template <int TRANS, int KERNEL_TEMPLATE_TYPE, int PERTOKEN, int OPTIONATTR, bool ISPPMATMUL>
__global__ __aicore__ void quant_batch_matmul_v3(GM_ADDR x1, GM_ADDR x2, GM_ADDR scale, GM_ADDR offset,
                                                            GM_ADDR bias, GM_ADDR pertokenScale, GM_ADDR y,
                                                            GM_ADDR workSpace, GM_ADDR tiling)
{
    if (workSpace == nullptr) {
        return;
    }
    TPipe tPipe;
    GM_ADDR user1 = GetUserWorkspace(workSpace);
    if (user1 == nullptr) {
        return;
    }
    REGISTER_TILING_DEFAULT(QuantBatchMatmulV3TilingData);
    if constexpr (ISPPMATMUL == 1) {
        GET_TILING_DATA(tilingData, tiling);
        // GET_TILING_DATA_WITH_STRUCT(PpMatmulTilingData, tilingData, tiling);
        SetPadding<uint64_t>((uint64_t)0x0);
        // SetVectorMask<int8_t>((uint64_t)-1, (uint64_t)-1);
        SetAtomicnone();

        PpMatmul<0, false, true, false, int8_t, uint64_t, int32_t, half> kernel;


        SET_FLAG(MTE2, S, EVENT_ID0);
        WAIT_FLAG(MTE2, S, EVENT_ID0);
        kernel.Init(x1, x2, bias, scale, y, &(tilingData.ppmatmulData));
        kernel.Process();
    } else {
// 6bit from hight to low: needClean, pertoken, opt, basic, transX1, transX2
#if (ORIG_DTYPE_Y == DT_FLOAT16 || ORIG_DTYPE_Y == DT_INT8 || ORIG_DTYPE_Y == DT_INT32)  // fp16, int8, int32
#if (ORIG_DTYPE_SCALE != DT_FLOAT || ORIG_DTYPE_Y == DT_INT32)
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 200
    if constexpr (TRANS == QUANT_BATCH_MATMUL_V3_B_TRANS && KERNEL_TEMPLATE_TYPE == QUANT_BATCH_MATMUl_V3_KERNEL_TEMPLATE_TYPE_TBE &&
        PERTOKEN == QUANT_BATCH_MATMUL_V3_NOT_PERTOKEN && OPTIONATTR == QUANT_BATCH_MATMUL_V3_OPTION_ATTR_NONE) {  // false true
        GET_TILING_DATA(tilingData, tiling);
        BmmDequant<DTYPE_X1, DTYPE_X2, FORMAT_X1, FORMAT_X2, int32_t, uint64_t, DTYPE_Y, false, true> op;
        op.Init(x1, x2, bias, scale, y, user1, &tilingData, &tPipe);
        op.Process();
    }
    if constexpr (TRANS == QUANT_BATCH_MATMUL_V3_B_TRANS && KERNEL_TEMPLATE_TYPE == QUANT_BATCH_MATMUl_V3_KERNEL_TEMPLATE_TYPE_TBE &&
        PERTOKEN == QUANT_BATCH_MATMUL_V3_NOT_PERTOKEN && OPTIONATTR == QUANT_BATCH_MATMUL_V3_NEED_ATOMICLEAN) {  // false true
        GET_TILING_DATA(tilingData, tiling);
        BmmDequantInitOutput<DTYPE_Y> clearOp;
        clearOp.Init(y, user1, &tilingData, &tPipe);
        clearOp.Process();
        tPipe.Destroy();

        TPipe tPipeOp;
        BmmDequant<DTYPE_X1, DTYPE_X2, FORMAT_X1, FORMAT_X2, int32_t, uint64_t, DTYPE_Y, false, true> op;
        op.Init(x1, x2, bias, scale, y, user1, &tilingData, &tPipeOp);
        op.Process();
    }
#endif
#endif
#if ORIG_DTYPE_SCALE == DT_FLOAT
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 200
    if constexpr (TRANS == QUANT_BATCH_MATMUL_V3_B_TRANS && KERNEL_TEMPLATE_TYPE == QUANT_BATCH_MATMUl_V3_KERNEL_TEMPLATE_TYPE_BASIC &&
        PERTOKEN == QUANT_BATCH_MATMUL_V3_IS_PERTOKEN && OPTIONATTR == QUANT_BATCH_MATMUL_V3_OPTION_ATTR_NONE) {  // false true
        INVOKE_QUANT_BATCH_MATMUL_PERTOKEN_ARCH20_IMPL(PpMatMulNS::QuantBatchMatMulPertokenArch20);
    }
#endif
#endif
#if (defined(__CCE_AICORE__) && __CCE_AICORE__ == 220) || (defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003 || __NPU_ARCH__ == 3113))
    if constexpr (TRANS == QUANT_BATCH_MATMUL_V3_B_TRANS && KERNEL_TEMPLATE_TYPE == QUANT_BATCH_MATMUl_V3_KERNEL_TEMPLATE_TYPE_TBE &&
        PERTOKEN == QUANT_BATCH_MATMUL_V3_NOT_PERTOKEN && OPTIONATTR == QUANT_BATCH_MATMUL_V3_OPTION_ATTR_NONE) {  // false true
        GET_TILING_DATA(tilingData, tiling);
        BmmDequant<DTYPE_X1, DTYPE_X2, FORMAT_X1, FORMAT_X2, int32_t, uint64_t, DTYPE_Y, false, true> op;
        op.Init(x1, x2, bias, scale, y, user1, &tilingData, &tPipe);
        op.Process();
    }
#if (ORIG_DTYPE_SCALE != DT_FLOAT || ORIG_DTYPE_Y == DT_INT32)
    if constexpr (TRANS == QUANT_BATCH_MATMUL_V3_NOT_TRANS && KERNEL_TEMPLATE_TYPE == QUANT_BATCH_MATMUl_V3_KERNEL_TEMPLATE_TYPE_TBE &&
        PERTOKEN == QUANT_BATCH_MATMUL_V3_NOT_PERTOKEN && OPTIONATTR == QUANT_BATCH_MATMUL_V3_OPTION_ATTR_NONE) {  // false false
        GET_TILING_DATA(tilingData, tiling);
        BmmDequant<DTYPE_X1, DTYPE_X2, FORMAT_X1, FORMAT_X2, int32_t, uint64_t, DTYPE_Y, false, false> op;
        op.Init(x1, x2, bias, scale, y, user1, &tilingData, &tPipe);
        op.Process();
    } else if constexpr (
        TRANS == QUANT_BATCH_MATMUL_V3_A_TRANS && KERNEL_TEMPLATE_TYPE == QUANT_BATCH_MATMUl_V3_KERNEL_TEMPLATE_TYPE_TBE &&
        PERTOKEN == QUANT_BATCH_MATMUL_V3_NOT_PERTOKEN && OPTIONATTR == QUANT_BATCH_MATMUL_V3_OPTION_ATTR_NONE) {  // true false
        GET_TILING_DATA(tilingData, tiling);
        BmmDequant<DTYPE_X1, DTYPE_X2, FORMAT_X1, FORMAT_X2, int32_t, uint64_t, DTYPE_Y, true, false> op;
        op.Init(x1, x2, bias, scale, y, user1, &tilingData, &tPipe);
        op.Process();
    } else if constexpr (
        TRANS == QUANT_BATCH_MATMUL_V3_ALL_TRANS && KERNEL_TEMPLATE_TYPE == QUANT_BATCH_MATMUl_V3_KERNEL_TEMPLATE_TYPE_TBE &&
        PERTOKEN == QUANT_BATCH_MATMUL_V3_NOT_PERTOKEN && OPTIONATTR == QUANT_BATCH_MATMUL_V3_OPTION_ATTR_NONE) {  // true true
        GET_TILING_DATA(tilingData, tiling);
        BmmDequant<DTYPE_X1, DTYPE_X2, FORMAT_X1, FORMAT_X2, int32_t, uint64_t, DTYPE_Y, true, true> op;
        op.Init(x1, x2, bias, scale, y, user1, &tilingData, &tPipe);
        op.Process();
#if ORIG_DTYPE_Y == DT_INT32
    } else if constexpr (
        TRANS == QUANT_BATCH_MATMUL_V3_NOT_TRANS && KERNEL_TEMPLATE_TYPE == QUANT_BATCH_MATMUl_V3_KERNEL_TEMPLATE_TYPE_TBE &&
        PERTOKEN == QUANT_BATCH_MATMUL_V3_NOT_PERTOKEN && OPTIONATTR == QUANT_BATCH_MATMUL_V3_NEED_ATOMICLEAN) {
        INVOKE_QUANT_BATCH_MATMUL_DEQUANT_SPLITK_IMPL(false, false);
    } else if constexpr (
        TRANS == QUANT_BATCH_MATMUL_V3_B_TRANS && KERNEL_TEMPLATE_TYPE == QUANT_BATCH_MATMUl_V3_KERNEL_TEMPLATE_TYPE_TBE &&
        PERTOKEN == QUANT_BATCH_MATMUL_V3_NOT_PERTOKEN && OPTIONATTR == QUANT_BATCH_MATMUL_V3_NEED_ATOMICLEAN) {
        INVOKE_QUANT_BATCH_MATMUL_DEQUANT_SPLITK_IMPL(false, true);
    } else if constexpr (
        TRANS == QUANT_BATCH_MATMUL_V3_A_TRANS && KERNEL_TEMPLATE_TYPE == QUANT_BATCH_MATMUl_V3_KERNEL_TEMPLATE_TYPE_TBE &&
        PERTOKEN == QUANT_BATCH_MATMUL_V3_NOT_PERTOKEN && OPTIONATTR == QUANT_BATCH_MATMUL_V3_NEED_ATOMICLEAN) {
        INVOKE_QUANT_BATCH_MATMUL_DEQUANT_SPLITK_IMPL(true, false);
    } else if constexpr (
        TRANS == QUANT_BATCH_MATMUL_V3_ALL_TRANS && KERNEL_TEMPLATE_TYPE == QUANT_BATCH_MATMUl_V3_KERNEL_TEMPLATE_TYPE_TBE &&
        PERTOKEN == QUANT_BATCH_MATMUL_V3_NOT_PERTOKEN && OPTIONATTR == QUANT_BATCH_MATMUL_V3_NEED_ATOMICLEAN) {
        INVOKE_QUANT_BATCH_MATMUL_DEQUANT_SPLITK_IMPL(true, true);
#endif
    } else {  // matmul with basic tiling
        if constexpr (TRANS == QUANT_BATCH_MATMUL_V3_NOT_TRANS && KERNEL_TEMPLATE_TYPE == QUANT_BATCH_MATMUl_V3_KERNEL_TEMPLATE_TYPE_BASIC &&
            PERTOKEN == QUANT_BATCH_MATMUL_V3_NOT_PERTOKEN && OPTIONATTR == QUANT_BATCH_MATMUL_V3_OPTION_ATTR_NONE) {
            INVOKE_QUANT_BATCH_MATMUL_V3_CUBE_IMPL(false, false);
        } else if constexpr (
            TRANS == QUANT_BATCH_MATMUL_V3_B_TRANS && KERNEL_TEMPLATE_TYPE == QUANT_BATCH_MATMUl_V3_KERNEL_TEMPLATE_TYPE_BASIC &&
            PERTOKEN == QUANT_BATCH_MATMUL_V3_NOT_PERTOKEN && OPTIONATTR == QUANT_BATCH_MATMUL_V3_OPTION_ATTR_NONE) {
            INVOKE_QUANT_BATCH_MATMUL_V3_CUBE_IMPL(false, true);
        } else if constexpr (
            TRANS == QUANT_BATCH_MATMUL_V3_A_TRANS && KERNEL_TEMPLATE_TYPE == QUANT_BATCH_MATMUl_V3_KERNEL_TEMPLATE_TYPE_BASIC &&
            PERTOKEN == QUANT_BATCH_MATMUL_V3_NOT_PERTOKEN && OPTIONATTR == QUANT_BATCH_MATMUL_V3_OPTION_ATTR_NONE) {
            INVOKE_QUANT_BATCH_MATMUL_V3_CUBE_IMPL(true, false);
        } else if constexpr (
            TRANS == QUANT_BATCH_MATMUL_V3_ALL_TRANS && KERNEL_TEMPLATE_TYPE == QUANT_BATCH_MATMUl_V3_KERNEL_TEMPLATE_TYPE_BASIC &&
            PERTOKEN == QUANT_BATCH_MATMUL_V3_NOT_PERTOKEN && OPTIONATTR == QUANT_BATCH_MATMUL_V3_OPTION_ATTR_NONE) {
            INVOKE_QUANT_BATCH_MATMUL_V3_CUBE_IMPL(true, true);
        }
    }
#else
    if constexpr (TRANS == QUANT_BATCH_MATMUL_V3_NOT_TRANS && KERNEL_TEMPLATE_TYPE == QUANT_BATCH_MATMUl_V3_KERNEL_TEMPLATE_TYPE_TBE &&
        PERTOKEN == QUANT_BATCH_MATMUL_V3_IS_PERTOKEN && OPTIONATTR == QUANT_BATCH_MATMUL_V3_OPTION_ATTR_NONE) {  // false false
        INVOKE_QUANT_BATCH_MATMUL_DEQUANT_PERTOKEN_IMPL(false, false);
    } else if constexpr (
        TRANS == QUANT_BATCH_MATMUL_V3_B_TRANS && KERNEL_TEMPLATE_TYPE == QUANT_BATCH_MATMUl_V3_KERNEL_TEMPLATE_TYPE_TBE &&
        PERTOKEN == QUANT_BATCH_MATMUL_V3_IS_PERTOKEN && OPTIONATTR == QUANT_BATCH_MATMUL_V3_OPTION_ATTR_NONE) {  // false true
        INVOKE_QUANT_BATCH_MATMUL_DEQUANT_PERTOKEN_IMPL(false, true);
    } else if constexpr (
        TRANS == QUANT_BATCH_MATMUL_V3_A_TRANS && KERNEL_TEMPLATE_TYPE == QUANT_BATCH_MATMUl_V3_KERNEL_TEMPLATE_TYPE_TBE &&
        PERTOKEN == QUANT_BATCH_MATMUL_V3_IS_PERTOKEN && OPTIONATTR == QUANT_BATCH_MATMUL_V3_OPTION_ATTR_NONE) {  // true false
        INVOKE_QUANT_BATCH_MATMUL_DEQUANT_PERTOKEN_IMPL(true, false);
    } else if constexpr (
        TRANS == QUANT_BATCH_MATMUL_V3_ALL_TRANS && KERNEL_TEMPLATE_TYPE == QUANT_BATCH_MATMUl_V3_KERNEL_TEMPLATE_TYPE_TBE &&
        PERTOKEN == QUANT_BATCH_MATMUL_V3_IS_PERTOKEN && OPTIONATTR == QUANT_BATCH_MATMUL_V3_OPTION_ATTR_NONE) {  // true true
        INVOKE_QUANT_BATCH_MATMUL_DEQUANT_PERTOKEN_IMPL(true, true);
    } else if constexpr (
        TRANS == QUANT_BATCH_MATMUL_V3_NOT_TRANS && KERNEL_TEMPLATE_TYPE == QUANT_BATCH_MATMUl_V3_KERNEL_TEMPLATE_TYPE_OPT &&
        PERTOKEN == QUANT_BATCH_MATMUL_V3_IS_PERTOKEN && OPTIONATTR == QUANT_BATCH_MATMUL_V3_OPTION_ATTR_NONE) {  // false false
        INVOKE_QUANT_BATCH_MATMUL_DEQUANT_PERTOKEN_OPT_IMPL(false, false);
    } else if constexpr (
        TRANS == QUANT_BATCH_MATMUL_V3_B_TRANS && KERNEL_TEMPLATE_TYPE == QUANT_BATCH_MATMUl_V3_KERNEL_TEMPLATE_TYPE_OPT &&
        PERTOKEN == QUANT_BATCH_MATMUL_V3_IS_PERTOKEN && OPTIONATTR == QUANT_BATCH_MATMUL_V3_OPTION_ATTR_NONE) {  // false true
        INVOKE_QUANT_BATCH_MATMUL_DEQUANT_PERTOKEN_OPT_IMPL(false, true);
    } else if constexpr (
        TRANS == QUANT_BATCH_MATMUL_V3_A_TRANS && KERNEL_TEMPLATE_TYPE == QUANT_BATCH_MATMUl_V3_KERNEL_TEMPLATE_TYPE_OPT &&
        PERTOKEN == QUANT_BATCH_MATMUL_V3_IS_PERTOKEN && OPTIONATTR == QUANT_BATCH_MATMUL_V3_OPTION_ATTR_NONE) {  // true false
        INVOKE_QUANT_BATCH_MATMUL_DEQUANT_PERTOKEN_OPT_IMPL(true, false);
    } else if constexpr (
        TRANS == QUANT_BATCH_MATMUL_V3_ALL_TRANS && KERNEL_TEMPLATE_TYPE == QUANT_BATCH_MATMUl_V3_KERNEL_TEMPLATE_TYPE_OPT &&
        PERTOKEN == QUANT_BATCH_MATMUL_V3_IS_PERTOKEN && OPTIONATTR == QUANT_BATCH_MATMUL_V3_OPTION_ATTR_NONE) {  // true true
        INVOKE_QUANT_BATCH_MATMUL_DEQUANT_PERTOKEN_OPT_IMPL(true, true);
    } else if constexpr (
        TRANS == QUANT_BATCH_MATMUL_V3_NOT_TRANS && KERNEL_TEMPLATE_TYPE == QUANT_BATCH_MATMUl_V3_KERNEL_TEMPLATE_TYPE_BASIC &&
        PERTOKEN == QUANT_BATCH_MATMUL_V3_IS_PERTOKEN && OPTIONATTR == QUANT_BATCH_MATMUL_V3_OPTION_ATTR_NONE) {  // false false
        INVOKE_QUANT_BATCH_MATMUL_DEQUANT_PERTOKEN_BASIC_IMPL(false, false);
    } else if constexpr (
        TRANS == QUANT_BATCH_MATMUL_V3_B_TRANS && KERNEL_TEMPLATE_TYPE == QUANT_BATCH_MATMUl_V3_KERNEL_TEMPLATE_TYPE_BASIC &&
        PERTOKEN == QUANT_BATCH_MATMUL_V3_IS_PERTOKEN && OPTIONATTR == QUANT_BATCH_MATMUL_V3_OPTION_ATTR_NONE) {  // false true
        INVOKE_QUANT_BATCH_MATMUL_DEQUANT_PERTOKEN_BASIC_IMPL(false, true);
    } else if constexpr (
        TRANS == QUANT_BATCH_MATMUL_V3_A_TRANS && KERNEL_TEMPLATE_TYPE == QUANT_BATCH_MATMUl_V3_KERNEL_TEMPLATE_TYPE_BASIC &&
        PERTOKEN == QUANT_BATCH_MATMUL_V3_IS_PERTOKEN && OPTIONATTR == QUANT_BATCH_MATMUL_V3_OPTION_ATTR_NONE) {  // true false
        INVOKE_QUANT_BATCH_MATMUL_DEQUANT_PERTOKEN_BASIC_IMPL(true, false);
    } else if constexpr (
        TRANS == QUANT_BATCH_MATMUL_V3_ALL_TRANS && KERNEL_TEMPLATE_TYPE == QUANT_BATCH_MATMUl_V3_KERNEL_TEMPLATE_TYPE_BASIC &&
        PERTOKEN == QUANT_BATCH_MATMUL_V3_IS_PERTOKEN && OPTIONATTR == QUANT_BATCH_MATMUL_V3_OPTION_ATTR_NONE) {  // true true
        INVOKE_QUANT_BATCH_MATMUL_DEQUANT_PERTOKEN_BASIC_IMPL(true, true);
    }

#endif
#endif
#else  //  bf16
    if constexpr (TRANS == QUANT_BATCH_MATMUL_V3_NOT_TRANS && KERNEL_TEMPLATE_TYPE == QUANT_BATCH_MATMUl_V3_KERNEL_TEMPLATE_TYPE_BASIC &&
        PERTOKEN == QUANT_BATCH_MATMUL_V3_IS_PERTOKEN && OPTIONATTR == QUANT_BATCH_MATMUL_V3_IS_AICAIV_1_2) {
        INVOKE_QUANT_BATCH_MATMUL_DEQUANT_PERTOKEN_BASIC_IMPL(false, false);
    } else {
        if constexpr (TRANS == QUANT_BATCH_MATMUL_V3_NOT_TRANS && KERNEL_TEMPLATE_TYPE == QUANT_BATCH_MATMUl_V3_KERNEL_TEMPLATE_TYPE_TBE &&
            PERTOKEN == QUANT_BATCH_MATMUL_V3_NOT_PERTOKEN && OPTIONATTR == QUANT_BATCH_MATMUL_V3_OPTION_ATTR_NONE) {  // false false
            INVOKE_QUANT_BATCH_MATMUL_DEQUANT_BF16_IMPL(false, false);
        } else if constexpr (
            TRANS == QUANT_BATCH_MATMUL_V3_B_TRANS && KERNEL_TEMPLATE_TYPE == QUANT_BATCH_MATMUl_V3_KERNEL_TEMPLATE_TYPE_TBE &&
            PERTOKEN == QUANT_BATCH_MATMUL_V3_NOT_PERTOKEN && OPTIONATTR == QUANT_BATCH_MATMUL_V3_OPTION_ATTR_NONE) {  // false true
            INVOKE_QUANT_BATCH_MATMUL_DEQUANT_BF16_IMPL(false, true);
        } else if constexpr (
            TRANS == QUANT_BATCH_MATMUL_V3_A_TRANS && KERNEL_TEMPLATE_TYPE == QUANT_BATCH_MATMUl_V3_KERNEL_TEMPLATE_TYPE_TBE &&
            PERTOKEN == QUANT_BATCH_MATMUL_V3_NOT_PERTOKEN && OPTIONATTR == QUANT_BATCH_MATMUL_V3_OPTION_ATTR_NONE) {  // true  false
            INVOKE_QUANT_BATCH_MATMUL_DEQUANT_BF16_IMPL(true, false);
        } else if constexpr (
            TRANS == QUANT_BATCH_MATMUL_V3_ALL_TRANS && KERNEL_TEMPLATE_TYPE == QUANT_BATCH_MATMUl_V3_KERNEL_TEMPLATE_TYPE_TBE &&
            PERTOKEN == QUANT_BATCH_MATMUL_V3_NOT_PERTOKEN && OPTIONATTR == QUANT_BATCH_MATMUL_V3_OPTION_ATTR_NONE) {  // true  true
            INVOKE_QUANT_BATCH_MATMUL_DEQUANT_BF16_IMPL(true, true);
        } else if constexpr (
            TRANS == QUANT_BATCH_MATMUL_V3_NOT_TRANS && KERNEL_TEMPLATE_TYPE == QUANT_BATCH_MATMUl_V3_KERNEL_TEMPLATE_TYPE_OPT &&
            PERTOKEN == QUANT_BATCH_MATMUL_V3_NOT_PERTOKEN && OPTIONATTR == QUANT_BATCH_MATMUL_V3_OPTION_ATTR_NONE) {  // false false
            INVOKE_QUANT_BATCH_MATMUL_DEQUANT_BF16_OPT_IMPL(false, false);
        } else if constexpr (
            TRANS == QUANT_BATCH_MATMUL_V3_B_TRANS && KERNEL_TEMPLATE_TYPE == QUANT_BATCH_MATMUl_V3_KERNEL_TEMPLATE_TYPE_OPT &&
            PERTOKEN == QUANT_BATCH_MATMUL_V3_NOT_PERTOKEN && OPTIONATTR == QUANT_BATCH_MATMUL_V3_OPTION_ATTR_NONE) {  // false true
            INVOKE_QUANT_BATCH_MATMUL_DEQUANT_BF16_OPT_IMPL(false, true);
        } else if constexpr (
            TRANS == QUANT_BATCH_MATMUL_V3_A_TRANS && KERNEL_TEMPLATE_TYPE == QUANT_BATCH_MATMUl_V3_KERNEL_TEMPLATE_TYPE_OPT &&
            PERTOKEN == QUANT_BATCH_MATMUL_V3_NOT_PERTOKEN && OPTIONATTR == QUANT_BATCH_MATMUL_V3_OPTION_ATTR_NONE) {  // true  false
            INVOKE_QUANT_BATCH_MATMUL_DEQUANT_BF16_OPT_IMPL(true, false);
        } else if constexpr (
            TRANS == QUANT_BATCH_MATMUL_V3_ALL_TRANS && KERNEL_TEMPLATE_TYPE == QUANT_BATCH_MATMUl_V3_KERNEL_TEMPLATE_TYPE_OPT &&
            PERTOKEN == QUANT_BATCH_MATMUL_V3_NOT_PERTOKEN && OPTIONATTR == QUANT_BATCH_MATMUL_V3_OPTION_ATTR_NONE) {  // true  true
            INVOKE_QUANT_BATCH_MATMUL_DEQUANT_BF16_OPT_IMPL(true, true);
        } else if constexpr (
            TRANS == QUANT_BATCH_MATMUL_V3_NOT_TRANS && KERNEL_TEMPLATE_TYPE == QUANT_BATCH_MATMUl_V3_KERNEL_TEMPLATE_TYPE_TBE &&
            PERTOKEN == QUANT_BATCH_MATMUL_V3_IS_PERTOKEN && OPTIONATTR == QUANT_BATCH_MATMUL_V3_OPTION_ATTR_NONE) {  // false false pertoken begin
            INVOKE_QUANT_BATCH_MATMUL_DEQUANT_PERTOKEN_IMPL(false, false);
        } else if constexpr (
            TRANS == QUANT_BATCH_MATMUL_V3_B_TRANS && KERNEL_TEMPLATE_TYPE == QUANT_BATCH_MATMUl_V3_KERNEL_TEMPLATE_TYPE_TBE &&
            PERTOKEN == QUANT_BATCH_MATMUL_V3_IS_PERTOKEN && OPTIONATTR == QUANT_BATCH_MATMUL_V3_OPTION_ATTR_NONE) {  // false true
            INVOKE_QUANT_BATCH_MATMUL_DEQUANT_PERTOKEN_IMPL(false, true);
        } else if constexpr (
            TRANS == QUANT_BATCH_MATMUL_V3_A_TRANS && KERNEL_TEMPLATE_TYPE == QUANT_BATCH_MATMUl_V3_KERNEL_TEMPLATE_TYPE_TBE &&
            PERTOKEN == QUANT_BATCH_MATMUL_V3_IS_PERTOKEN && OPTIONATTR == QUANT_BATCH_MATMUL_V3_OPTION_ATTR_NONE) {  // true  false
            INVOKE_QUANT_BATCH_MATMUL_DEQUANT_PERTOKEN_IMPL(true, false);
        } else if constexpr (
            TRANS == QUANT_BATCH_MATMUL_V3_ALL_TRANS && KERNEL_TEMPLATE_TYPE == QUANT_BATCH_MATMUl_V3_KERNEL_TEMPLATE_TYPE_TBE &&
            PERTOKEN == QUANT_BATCH_MATMUL_V3_IS_PERTOKEN && OPTIONATTR == QUANT_BATCH_MATMUL_V3_OPTION_ATTR_NONE) {  // true  true
            INVOKE_QUANT_BATCH_MATMUL_DEQUANT_PERTOKEN_IMPL(true, true);
        } else if constexpr (
            TRANS == QUANT_BATCH_MATMUL_V3_NOT_TRANS && KERNEL_TEMPLATE_TYPE == QUANT_BATCH_MATMUl_V3_KERNEL_TEMPLATE_TYPE_OPT &&
            PERTOKEN == QUANT_BATCH_MATMUL_V3_IS_PERTOKEN && OPTIONATTR == QUANT_BATCH_MATMUL_V3_OPTION_ATTR_NONE) {  // false false
            INVOKE_QUANT_BATCH_MATMUL_DEQUANT_PERTOKEN_OPT_IMPL(false, false);
        } else if constexpr (
            TRANS == QUANT_BATCH_MATMUL_V3_B_TRANS && KERNEL_TEMPLATE_TYPE == QUANT_BATCH_MATMUl_V3_KERNEL_TEMPLATE_TYPE_OPT &&
            PERTOKEN == QUANT_BATCH_MATMUL_V3_IS_PERTOKEN && OPTIONATTR == QUANT_BATCH_MATMUL_V3_OPTION_ATTR_NONE) {  // false true
            INVOKE_QUANT_BATCH_MATMUL_DEQUANT_PERTOKEN_OPT_IMPL(false, true);
        } else if constexpr (
            TRANS == QUANT_BATCH_MATMUL_V3_A_TRANS && KERNEL_TEMPLATE_TYPE == QUANT_BATCH_MATMUl_V3_KERNEL_TEMPLATE_TYPE_OPT &&
            PERTOKEN == QUANT_BATCH_MATMUL_V3_IS_PERTOKEN && OPTIONATTR == QUANT_BATCH_MATMUL_V3_OPTION_ATTR_NONE) {  // true  false
            INVOKE_QUANT_BATCH_MATMUL_DEQUANT_PERTOKEN_OPT_IMPL(true, false);
        } else if constexpr (
            TRANS == QUANT_BATCH_MATMUL_V3_ALL_TRANS && KERNEL_TEMPLATE_TYPE == QUANT_BATCH_MATMUl_V3_KERNEL_TEMPLATE_TYPE_OPT &&
            PERTOKEN == QUANT_BATCH_MATMUL_V3_IS_PERTOKEN && OPTIONATTR == QUANT_BATCH_MATMUL_V3_OPTION_ATTR_NONE) {  // true  true
            INVOKE_QUANT_BATCH_MATMUL_DEQUANT_PERTOKEN_OPT_IMPL(true, true);
        } else if constexpr (
            TRANS == QUANT_BATCH_MATMUL_V3_NOT_TRANS && KERNEL_TEMPLATE_TYPE == QUANT_BATCH_MATMUl_V3_KERNEL_TEMPLATE_TYPE_BASIC &&
            PERTOKEN == QUANT_BATCH_MATMUL_V3_IS_PERTOKEN && OPTIONATTR == QUANT_BATCH_MATMUL_V3_OPTION_ATTR_NONE) {
            INVOKE_QUANT_BATCH_MATMUL_DEQUANT_PERTOKEN_BASIC_IMPL(false, false);
        } else if constexpr (
            TRANS == QUANT_BATCH_MATMUL_V3_B_TRANS && KERNEL_TEMPLATE_TYPE == QUANT_BATCH_MATMUl_V3_KERNEL_TEMPLATE_TYPE_BASIC &&
            PERTOKEN == QUANT_BATCH_MATMUL_V3_IS_PERTOKEN && OPTIONATTR == QUANT_BATCH_MATMUL_V3_OPTION_ATTR_NONE) {
            INVOKE_QUANT_BATCH_MATMUL_DEQUANT_PERTOKEN_BASIC_IMPL(false, true);
        } else if constexpr (
            TRANS == QUANT_BATCH_MATMUL_V3_A_TRANS && KERNEL_TEMPLATE_TYPE == QUANT_BATCH_MATMUl_V3_KERNEL_TEMPLATE_TYPE_BASIC &&
            PERTOKEN == QUANT_BATCH_MATMUL_V3_IS_PERTOKEN && OPTIONATTR == QUANT_BATCH_MATMUL_V3_OPTION_ATTR_NONE) {
            INVOKE_QUANT_BATCH_MATMUL_DEQUANT_PERTOKEN_BASIC_IMPL(true, false);
        } else if constexpr (
            TRANS == QUANT_BATCH_MATMUL_V3_ALL_TRANS && KERNEL_TEMPLATE_TYPE == QUANT_BATCH_MATMUl_V3_KERNEL_TEMPLATE_TYPE_BASIC &&
            PERTOKEN == QUANT_BATCH_MATMUL_V3_IS_PERTOKEN && OPTIONATTR == QUANT_BATCH_MATMUL_V3_OPTION_ATTR_NONE) {
            INVOKE_QUANT_BATCH_MATMUL_DEQUANT_PERTOKEN_BASIC_IMPL(true, true);
        } else {  // matmul with basic tiling no pertoken
            if constexpr (TRANS == QUANT_BATCH_MATMUL_V3_NOT_TRANS && KERNEL_TEMPLATE_TYPE == QUANT_BATCH_MATMUl_V3_KERNEL_TEMPLATE_TYPE_BASIC &&
                PERTOKEN == QUANT_BATCH_MATMUL_V3_NOT_PERTOKEN && OPTIONATTR == QUANT_BATCH_MATMUL_V3_OPTION_ATTR_NONE) {
                INVOKE_QUANT_BATCH_MATMUL_DEQUANT_BASIC_BLOCK_IMPL(false, false);
            } else if constexpr (
                TRANS == QUANT_BATCH_MATMUL_V3_B_TRANS && KERNEL_TEMPLATE_TYPE == QUANT_BATCH_MATMUl_V3_KERNEL_TEMPLATE_TYPE_BASIC &&
                PERTOKEN == QUANT_BATCH_MATMUL_V3_NOT_PERTOKEN && OPTIONATTR == QUANT_BATCH_MATMUL_V3_OPTION_ATTR_NONE) {
                INVOKE_QUANT_BATCH_MATMUL_DEQUANT_BASIC_BLOCK_IMPL(false, true);
            } else if constexpr (
                TRANS == QUANT_BATCH_MATMUL_V3_A_TRANS && KERNEL_TEMPLATE_TYPE == QUANT_BATCH_MATMUl_V3_KERNEL_TEMPLATE_TYPE_BASIC &&
                PERTOKEN == QUANT_BATCH_MATMUL_V3_NOT_PERTOKEN && OPTIONATTR == QUANT_BATCH_MATMUL_V3_OPTION_ATTR_NONE) {
                INVOKE_QUANT_BATCH_MATMUL_DEQUANT_BASIC_BLOCK_IMPL(true, false);
            } else if constexpr (
                TRANS == QUANT_BATCH_MATMUL_V3_ALL_TRANS && KERNEL_TEMPLATE_TYPE == QUANT_BATCH_MATMUl_V3_KERNEL_TEMPLATE_TYPE_BASIC &&
                PERTOKEN == QUANT_BATCH_MATMUL_V3_NOT_PERTOKEN && OPTIONATTR == QUANT_BATCH_MATMUL_V3_OPTION_ATTR_NONE) {
                INVOKE_QUANT_BATCH_MATMUL_DEQUANT_BASIC_BLOCK_IMPL(true, true);
            }
        }
    }
#endif
    }
}