/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef __BATCH_MAT_MUL_V3_ARCH30_H__
#define __BATCH_MAT_MUL_V3_ARCH30_H__

#ifdef __CCE_KT_TEST__
#include "stub_def.h"
#include "stub_fun.h"
#define __aicore__
#else
#define __aicore__ [aicore]
#endif

#include "batch_mat_mul_v3_tiling_data.h"
#include "utils/common.h"
#include "utils/hardware.h"
#include "utils/iterator.h"
#include "utils/utils.h"

#define __force_inline__ inline __attribute__((always_inline))
#define EN_SHUFFLE true

namespace PpMatMulNS {

constexpr uint32_t L0_PINGPONG_BUFFER_LEN = 16384;
constexpr uint32_t L1_PINGPONG_BUFFER_LEN = 131072;
constexpr uint64_t MAX_BT_SIZE = 1024;
constexpr uint32_t CONST_16 = 16;
constexpr uint32_t CONST_32 = 32;
constexpr uint32_t CONST_256 = 256;
constexpr uint64_t ND2NZ_STRIDE_LIMIT = 65536;

struct MatCoord {
    uint64_t m{0};
    uint64_t k{0};
    uint64_t n{0};
};

__aicore__ __force_inline__ uint64_t RoundUp16(const uint64_t val)
{
    return (val + CONST_16 - 1) / CONST_16 * CONST_16;
}

__aicore__ __force_inline__ uint64_t RoundUp256(const uint64_t val)
{
    return (val + CONST_256 - 1) / CONST_256 * CONST_256;
}

#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 300
template <
    bool TA, bool TB, bool WithBias, CubeFormat FormatA, CubeFormat FormatB, CubeFormat FormatY,
    typename InDtype = half, typename OutDtype = half, typename BiasDtype = half>
class BatchMatMulArch30 {
public:
    __aicore__ explicit BatchMatMulArch30(){};

    __aicore__ __force_inline__ void Init(
        GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR bias, const BatchMatmulTilingDataArch30* tilingData)
    {
        gm_a.SetGlobalBuffer(reinterpret_cast<__gm__ InDtype*>(a));
        gm_b.SetGlobalBuffer(reinterpret_cast<__gm__ InDtype*>(b));
        gm_c.SetGlobalBuffer(reinterpret_cast<__gm__ OutDtype*>(c));
        gm_bias.SetGlobalBuffer(reinterpret_cast<__gm__ BiasDtype*>(bias));
        batch_size = tilingData->batchSize;
        m = tilingData->m;
        k = tilingData->k;
        n = tilingData->n;
        m0 = tilingData->m0;
        k0 = tilingData->k0;
        n0 = tilingData->n0;
        tdim.m = tilingData->mLoop;
        tdim.k = tilingData->kLoop;
        tdim.n = tilingData->nLoop;
        core_loop = tilingData->coreLoop;

        l1_base_a = buf.GetBuffer<BufferType::ASCEND_CB, InDtype>(0);
        l1_base_b = buf.GetBuffer<BufferType::ASCEND_CB, InDtype>(RoundUp256((uint64_t)m0 * k0 * sizeof(InDtype)));
        l1_base_bias = buf.GetBuffer<BufferType::ASCEND_CB, BiasDtype>(590 * 1024);

        num_core = AscendC::GetBlockNum();
        core_idx = AscendC::GetBlockIdx();
        ping_flag = 1;
    }

    __aicore__ __force_inline__ void GetBlockIdx(uint64_t index, MatCoord& tidx)
    {
        uint64_t in_batch_idx = index % (tdim.m * tdim.n);
        tidx.n = in_batch_idx / tdim.m;
        tidx.m = in_batch_idx % tdim.m;
    }

    __aicore__ __force_inline__ uint64_t GetOffsetA(const uint64_t batchIdx, const uint64_t mIdx, const uint64_t kIdx)
    {
        if constexpr (FormatA == CubeFormat::ND) {
            if constexpr (TA) {
                return batchIdx * k * m + kIdx * k0 * m + mIdx * m0;
            } else {
                return batchIdx * m * k + mIdx * m0 * k + kIdx * k0;
            }
        } else {
            if constexpr (TA) {
                return batchIdx * RoundUp<CONST_16>(k) * RoundUp<CONST_16>(m) + mIdx * m0 * RoundUp<CONST_16>(k) +
                       kIdx * k0 * CONST_16;
            } else {
                return batchIdx * RoundUp<CONST_16>(m) * RoundUp<CONST_16>(k) + kIdx * k0 * RoundUp<CONST_16>(m) +
                       mIdx * m0 * CONST_16;
            }
        }
    }

    __aicore__ __force_inline__ uint64_t GetOffsetB(const uint64_t batchIdx, const uint64_t kIdx, const uint64_t nIdx)
    {
        if constexpr (FormatB == CubeFormat::ND) {
            if constexpr (TB) {
                return batchIdx * k * n + nIdx * n0 * k + kIdx * k0;
            } else {
                return batchIdx * k * n + kIdx * k0 * n + nIdx * n0;
            }
        } else {
            if constexpr (TB) {
                return batchIdx * RoundUp<CONST_16>(n) * RoundUp<CONST_16>(k) + kIdx * k0 * RoundUp<CONST_16>(n) +
                       nIdx * n0 * CONST_16;
            } else {
                return batchIdx * RoundUp<CONST_16>(k) * RoundUp<CONST_16>(n) + nIdx * n0 * RoundUp<CONST_16>(k) +
                       kIdx * k0 * CONST_16;
            }
        }
    }

    __aicore__ __force_inline__ void CopyTileA(
        AscendC::LocalTensor<InDtype>& dstTensor, const AscendC::GlobalTensor<InDtype>& srcTensor,
        const uint64_t m_actual, const uint64_t m_round, const uint64_t k_actual, const uint64_t k_round)
    {
        if (((m == 1) || (m_actual == 1 && !TA)) && FormatA == CubeFormat::ND) {
            gm_to_l1<ArchType::ASCEND_V220, InDtype, DataFormat::ND, DataFormat::ND>(
                dstTensor,          // dst
                srcTensor,          // src
                1,                  // nTileActual
                RoundUp16(1),       // nTileCeil
                1,                  // nVal
                k_round,            // dTileActual
                RoundUp16(k_round), // dTileCeil
                k_round);           // dVal
        } else {
            if constexpr (FormatA == CubeFormat::ND) {
                if constexpr (TA) {
                    gm_to_l1<ArchType::ASCEND_V220, InDtype, DataFormat::ND, DataFormat::NZ>(
                        dstTensor, // dst
                        srcTensor, // src
                        k_actual,  // nTileActual
                        k_round,   // nTileCeil
                        k,         // nVal
                        m_actual,  // dTileActual
                        m_round,   // dTileCeil
                        m);        // dVal
                } else {
                    gm_to_l1<ArchType::ASCEND_V220, InDtype, DataFormat::ND, DataFormat::NZ>(
                        dstTensor, // dst
                        srcTensor, // src
                        m_actual,  // nTileActual
                        m_round,   // nTileCeil
                        m,         // nVal
                        k_actual,  // dTileActual
                        k_round,   // dTileCeil
                        k);        // dVal
                }
            } else {
                if constexpr (TA) {
                    gm_to_l1<ArchType::ASCEND_V220, InDtype, DataFormat::NZ, DataFormat::NZ>(
                        dstTensor,             // dst
                        srcTensor,             // src
                        k_actual,              // nTileActual
                        k_round,               // nTileCeil
                        RoundUp<CONST_16>(k),  // nVal
                        m_actual,              // dTileActual
                        m_round,               // dTileCeil
                        RoundUp<CONST_16>(m)); // dVal
                } else {
                    gm_to_l1<ArchType::ASCEND_V220, InDtype, DataFormat::NZ, DataFormat::NZ>(
                        dstTensor,             // dst
                        srcTensor,             // src
                        m_actual,              // nTileActual
                        m_round,               // nTileCeil
                        RoundUp<CONST_16>(m),  // nVal
                        k_actual,              // dTileActual
                        k_round,               // dTileCeil
                        RoundUp<CONST_16>(k)); // dVal
                }
            }
        }
    }

    __aicore__ __force_inline__ void CopyTileB(
        AscendC::LocalTensor<InDtype>& dstTensor, const AscendC::GlobalTensor<InDtype>& srcTensor,
        const uint64_t k_actual, const uint64_t k_round, const uint64_t n_actual, const uint64_t n_round)
    {
        if constexpr (FormatB == CubeFormat::ND) {
            if constexpr (TB) {
                gm_to_l1<ArchType::ASCEND_V220, InDtype, DataFormat::ND, DataFormat::NZ>(
                    dstTensor, // dst
                    srcTensor, // src
                    n_actual,  // nTileActual
                    n_round,   // nTileCeil
                    n,         // nVal
                    k_actual,  // dTileActual
                    k_round,   // dTileCeil
                    k);        // dVal
            } else {
                gm_to_l1<ArchType::ASCEND_V220, InDtype, DataFormat::ND, DataFormat::NZ>(
                    dstTensor, // dst
                    srcTensor, // src
                    k_actual,  // nTileActual
                    k_round,   // nTileCeil
                    k,         // nVal
                    n_actual,  // dTileActual
                    n_round,   // dTileCeil
                    n);        // dVal
            }
        } else {
            if constexpr (TB) {
                gm_to_l1<ArchType::ASCEND_V220, InDtype, DataFormat::NZ, DataFormat::NZ>(
                    dstTensor,             // dst
                    srcTensor,             // src
                    n_actual,              // nTileActual
                    n_round,               // nTileCeil
                    RoundUp<CONST_16>(n),  // nVal
                    k_actual,              // dTileActual
                    k_round,               // dTileCeil
                    RoundUp<CONST_16>(k)); // dVal
            } else {
                gm_to_l1<ArchType::ASCEND_V220, InDtype, DataFormat::NZ, DataFormat::NZ>(
                    dstTensor,             // dst
                    srcTensor,             // src
                    k_actual,              // nTileActual
                    k_round,               // nTileCeil
                    RoundUp<CONST_16>(k),  // nVal
                    n_actual,              // dTileActual
                    n_round,               // dTileCeil
                    RoundUp<CONST_16>(n)); // dVal
            }
        }
    }

    __aicore__ __force_inline__ void Process()
    {
        SET_FLAG(MTE1, MTE2, EVENT_ID0);
        SET_FLAG(MTE1, MTE2, EVENT_ID1);
        SET_FLAG(MTE1, MTE2, EVENT_ID2);
        SET_FLAG(MTE1, MTE2, EVENT_ID3);
        SET_FLAG(MTE1, MTE2, EVENT_ID4);
        SET_FLAG(MTE1, MTE2, EVENT_ID5);
        SET_FLAG(FIX, M, EVENT_ID0);
        SET_FLAG(M, MTE1, EVENT_ID0);
        SET_FLAG(M, MTE1, EVENT_ID1);

        for (uint64_t loop_idx = core_idx; loop_idx < core_loop; ++loop_idx) {
            uint64_t batch_idx = loop_idx / tdim.n / tdim.m;
            MatCoord tidx{0};
            GetBlockIdx(loop_idx, tidx);
            uint64_t offset_a = 0, offset_b = 0, offset_a_next = 0, offset_b_next = 0, offset_c = 0;
            uint64_t m_actual = (tidx.m == (tdim.m - 1)) ? (m - tidx.m * m0) : m0;
            uint64_t n_actual = (tidx.n == (tdim.n - 1)) ? (n - tidx.n * n0) : n0;
            uint64_t m_round = RoundUp16(m_actual);
            uint64_t n_round = RoundUp16(n_actual);
            uint64_t mn_max = m_round > n_round ? m_round : n_round;
            uint64_t k_part_len = L0_PINGPONG_BUFFER_LEN / mn_max / CONST_16 * CONST_16;
            uint64_t shuffle_k = EN_SHUFFLE ? (core_idx % tdim.k) : 0;
            offset_a = GetOffsetA(batch_idx, tidx.m, shuffle_k);
            offset_b = GetOffsetB(batch_idx, shuffle_k, tidx.n);

            if constexpr (FormatY == CubeFormat::ND) {
                offset_c = batch_idx * m * n + tidx.m * m0 * n + tidx.n * n0;
            } else {
                offset_c =
                    batch_idx * RoundUp16(m) * RoundUp16(n) + tidx.m * m0 * CONST_16 + tidx.n * n0 * RoundUp16(m);
            }

            uint64_t k_actual = (shuffle_k == tdim.k - 1) ? k - shuffle_k * k0 : k0;
            uint64_t k_round = (k_actual + 15) & ~15;

            AscendC::LocalTensor<InDtype> l1_buf_a = ping_flag ? l1_base_a : l1_base_a[L1_PINGPONG_BUFFER_LEN];
            AscendC::LocalTensor<InDtype> l1_buf_b = ping_flag ? l1_base_b : l1_base_b[L1_PINGPONG_BUFFER_LEN];
            AscendC::LocalTensor<BiasDtype> l1_buf_bias = ping_flag ? l1_base_bias : l1_base_bias[MAX_BT_SIZE];
            AscendC::LocalTensor<InDtype> l0a_buf = ping_flag ? l0a_base : l0a_base[L0_PINGPONG_BUFFER_LEN];
            AscendC::LocalTensor<InDtype> l0b_buf = ping_flag ? l0b_base : l0b_base[L0_PINGPONG_BUFFER_LEN];
            event_t event_id = ping_flag ? EVENT_ID0 : EVENT_ID1;

            if (loop_idx == core_idx) {
                // Load Bias from gm to bt.
                if constexpr (WithBias) {
                    uint64_t offset_bias = batch_idx * n + tidx.n * n0;
                    WAIT_FLAG(MTE1, MTE2, event_id + 4);
                    gm_to_l1<ArchType::ASCEND_V220, InDtype, DataFormat::ND, DataFormat::ND>(
                        l1_buf_bias,          // dst
                        gm_bias[offset_bias], // src
                        1,                    // nTileActual
                        CONST_16,             // nTileCeil
                        1,                    // nVal
                        n_actual,             // kTileActual
                        n_round,              // kTileCeil
                        n);                   // dVal
                    SET_FLAG(MTE2, MTE1, event_id + 4);
                }

                // *** load matrix A to L1
                WAIT_FLAG(MTE1, MTE2, event_id);
                CopyTileA(l1_buf_a, gm_a[offset_a], m_actual, m_round, k_actual, k_round);
                SET_FLAG(MTE2, MTE1, event_id);

                // *** load matrix B to L1
                WAIT_FLAG(MTE1, MTE2, event_id + CONST_2);
                CopyTileB(l1_buf_b, gm_b[offset_b], k_actual, k_round, n_actual, n_round);
                SET_FLAG(MTE2, MTE1, event_id + CONST_2);
            }

            for (tidx.k = 0; tidx.k < tdim.k; ++tidx.k) {
                shuffle_k = EN_SHUFFLE ? (tidx.k + core_idx) % tdim.k : tidx.k;
                uint64_t k_actual = (shuffle_k == (tdim.k - 1)) ? (k - shuffle_k * k0) : k0;
                uint64_t k_round = (k_actual + 15) & ~15;
                fdim.k = (k_actual + k_part_len - 1) / k_part_len;

                AscendC::LocalTensor<InDtype> l1_buf_a = ping_flag ? l1_base_a : l1_base_a[L1_PINGPONG_BUFFER_LEN];
                AscendC::LocalTensor<InDtype> l1_buf_b = ping_flag ? l1_base_b : l1_base_b[L1_PINGPONG_BUFFER_LEN];
                AscendC::LocalTensor<BiasDtype> l1_buf_bias = ping_flag ? l1_base_bias : l1_base_bias[MAX_BT_SIZE];
                auto event_id = ping_flag ? EVENT_ID0 : EVENT_ID1;

                if (tidx.k < tdim.k - 1) {
                    uint64_t shuffle_k_next = EN_SHUFFLE ? (core_idx + tidx.k + 1) % tdim.k : (tidx.k + 1);
                    offset_a_next = GetOffsetA(batch_idx, tidx.m, shuffle_k_next);
                    offset_b_next = GetOffsetB(batch_idx, shuffle_k_next, tidx.n);

                    uint64_t k_actual_next = (shuffle_k_next == (tdim.k - 1)) ? (k - shuffle_k_next * k0) : k0;
                    uint64_t k_round_next = (k_actual_next + 15) & ~15;

                    AscendC::LocalTensor<InDtype> l1_buf_a_next =
                        (1 - ping_flag) ? l1_base_a : l1_base_a[L1_PINGPONG_BUFFER_LEN];
                    AscendC::LocalTensor<InDtype> l1_buf_b_next =
                        (1 - ping_flag) ? l1_base_b : l1_base_b[L1_PINGPONG_BUFFER_LEN];
                    event_t event_id_next = (1 - ping_flag) ? EVENT_ID0 : EVENT_ID1;

                    // *** load matrix A to L1
                    WAIT_FLAG(MTE1, MTE2, event_id_next);
                    CopyTileA(l1_buf_a_next, gm_a[offset_a_next], m_actual, m_round, k_actual_next, k_round_next);
                    SET_FLAG(MTE2, MTE1, event_id_next);

                    // *** load matrix B to L1
                    WAIT_FLAG(MTE1, MTE2, event_id_next + CONST_2);
                    CopyTileB(l1_buf_b_next, gm_b[offset_b_next], k_actual_next, k_round_next, n_actual, n_round);
                    SET_FLAG(MTE2, MTE1, event_id_next + CONST_2);
                }

                if (tidx.k == tdim.k - 1 && loop_idx + num_core < core_loop) {
                    uint64_t b_idx_next = (loop_idx + num_core) / tdim.n / tdim.m;
                    MatCoord tidx{0};
                    GetBlockIdx(loop_idx + num_core, tidx);
                    uint64_t shuffle_k_next = EN_SHUFFLE ? (core_idx % tdim.k) : 0;
                    uint64_t m_actual_next = (tidx.m == (tdim.m - 1)) ? (m - tidx.m * m0) : m0;
                    uint64_t n_actual_next = (tidx.n == (tdim.n - 1)) ? (n - tidx.n * n0) : n0;
                    uint64_t m_round_next = (m_actual_next + 15) & ~15;
                    uint64_t n_round_next = (n_actual_next + 15) & ~15;
                    uint64_t k_actual_next = (shuffle_k_next == (tdim.k - 1)) ? (k - shuffle_k_next * k0) : k0;
                    uint64_t k_round_next = (k_actual_next + 15) & ~15;
                    offset_a_next = GetOffsetA(b_idx_next, tidx.m, shuffle_k_next);
                    offset_b_next = GetOffsetB(b_idx_next, shuffle_k_next, tidx.n);

                    AscendC::LocalTensor<InDtype> l1_buf_a_next =
                        (1 - ping_flag) ? l1_base_a : l1_base_a[L1_PINGPONG_BUFFER_LEN];
                    AscendC::LocalTensor<InDtype> l1_buf_b_next =
                        (1 - ping_flag) ? l1_base_b : l1_base_b[L1_PINGPONG_BUFFER_LEN];
                    AscendC::LocalTensor<BiasDtype> l1_buf_bias_next =
                        (1 - ping_flag) ? l1_base_bias : l1_base_bias[MAX_BT_SIZE];
                    event_t event_id_next = (1 - ping_flag) ? EVENT_ID0 : EVENT_ID1;

                    if constexpr (WithBias) {
                        uint64_t offset_bias_next = b_idx_next * n + tidx.n * n0;
                        WAIT_FLAG(MTE1, MTE2, event_id_next + 4);
                        gm_to_l1<ArchType::ASCEND_V220, InDtype, DataFormat::ND, DataFormat::ND>(
                            l1_buf_bias_next,          // dst
                            gm_bias[offset_bias_next], // src
                            1,                         // nTileActual
                            CONST_16,                  // nTileCeil
                            1,                         // nVal
                            n_actual_next,             // kTileActual
                            n_round_next,              // kTileCeil
                            n);                        // dVal
                        SET_FLAG(MTE2, MTE1, event_id_next + 4);
                    }

                    // *** load matrix A to L1
                    WAIT_FLAG(MTE1, MTE2, event_id_next);
                    CopyTileA(
                        l1_buf_a_next, gm_a[offset_a_next], m_actual_next, m_round_next, k_actual_next, k_round_next);
                    SET_FLAG(MTE2, MTE1, event_id_next);

                    // *** load matrix B to L1
                    WAIT_FLAG(MTE1, MTE2, event_id_next + CONST_2);
                    CopyTileB(
                        l1_buf_b_next, gm_b[offset_b_next], k_actual_next, k_round_next, n_actual_next, n_round_next);
                    SET_FLAG(MTE2, MTE1, event_id_next + CONST_2);
                }

                MatCoord fidx{0};
                for (fidx.k = 0; fidx.k < fdim.k; ++fidx.k) {
                    uint32_t k0_round = (fidx.k < fdim.k - 1) ? k_part_len : k_round - fidx.k * k_part_len;
                    uint32_t k0_actual = (fidx.k < fdim.k - 1) ? k_part_len : k_actual - fidx.k * k_part_len;

                    auto mte1_mad_ping_flag = 1 - fidx.k % 2;
                    auto mte1_mad_event_id = mte1_mad_ping_flag ? EVENT_ID0 : EVENT_ID1;
                    AscendC::LocalTensor<InDtype> l0a_buf = l0a_base[(fidx.k % 2) * L0_PINGPONG_BUFFER_LEN];
                    AscendC::LocalTensor<InDtype> l0b_buf = l0b_base[(fidx.k % 2) * L0_PINGPONG_BUFFER_LEN];

                    // *** load matrix A from L1 to L0A
                    if (fidx.k == 0) {
                        WAIT_FLAG(MTE2, MTE1, event_id);
                    }
                    WAIT_FLAG(M, MTE1, mte1_mad_event_id);
                    if (((m == 1) || (m_actual == 1 && !TA)) && FormatA == CubeFormat::ND) {
                        l1_to_l0_a<ArchType::ASCEND_V220, InDtype, false, DataFormat::VECTOR, DataFormat::VECTOR>(
                            l0a_buf,                                // dst
                            l1_buf_a[fidx.k * k_part_len],          // src
                            0,                                      // mTileCeil
                            (k0_round + CONST_256 - 1) / CONST_256, // kPartCeil
                            0,                                      // mSrcStride
                            1,                                      // kSrcStride
                            0,                                      // mDstStride
                            0);                                     // kDstStride
                    } else {
                        if (TA) {
                            l1_to_l0_a<ArchType::ASCEND_V220, InDtype, true, DataFormat::ZN, DataFormat::ZZ>(
                                l0a_buf,                                  // dst
                                l1_buf_a[fidx.k * k_part_len * CONST_16], // src
                                m_round,                                  // mTileCeil
                                k0_round,                                 // kPartCeil
                                k_round / CONST_16,                       // mSrcStride
                                1,                                        // kSrcStride
                                k0_round / CONST_16,                      // mDstStride
                                1);                                       // kDstStride
                        } else {
                            l1_to_l0_a<ArchType::ASCEND_V220, InDtype, false, DataFormat::ZN, DataFormat::ZZ>(
                                l0a_buf,                                 // dst
                                l1_buf_a[fidx.k * k_part_len * m_round], // src
                                m_round,                                 // mTileCeil
                                k0_round,                                // kPartCeil
                                1,                                       // mSrcStride
                                m_round / CONST_16,                      // kSrcStride
                                k0_round / CONST_16,                     // mDstStride
                                1);                                      // kDstStride
                        }
                    }
                    if (fidx.k == fdim.k - 1) {
                        SET_FLAG(MTE1, MTE2, event_id);
                    }

                    // *** load matrix B from L1 to L0B
                    if (fidx.k == 0) {
                        WAIT_FLAG(MTE2, MTE1, event_id + CONST_2);
                    }
                    if (TB) {
                        l1_to_l0_b<ArchType::ASCEND_V220, InDtype, true, DataFormat::ZN, DataFormat::NZ>(
                            l0b_buf,                                 // dst
                            l1_buf_b[fidx.k * k_part_len * n_round], // src
                            n_round,                                 // nTileCeil
                            k0_round,                                // kPartCeil
                            1,                                       // nSrcStride
                            n_round / CONST_16,                      // kSrcStride
                            1,                                       // nDstStride
                            k0_round / CONST_16);                    // kDstStride
                    } else {
                        l1_to_l0_b<ArchType::ASCEND_V220, InDtype, false, DataFormat::ZN, DataFormat::NZ>(
                            l0b_buf,                                  // dst
                            l1_buf_b[fidx.k * k_part_len * CONST_16], // src
                            n_round,                                  // nTileCeil
                            k0_round,                                 // kPartCeil
                            k_round / CONST_16,                       // nSrcStride
                            1,                                        // kSrcStride
                            1,                                        // nDstStride
                            n_round / CONST_16);                      // kDstStride
                    }
                    if (fidx.k == fdim.k - 1) {
                        SET_FLAG(MTE1, MTE2, event_id + CONST_2);
                    }

                    SET_FLAG(MTE1, M, mte1_mad_event_id);
                    WAIT_FLAG(MTE1, M, mte1_mad_event_id);

                    bool init_c = (tidx.k == 0 && fidx.k == 0);
                    if (init_c) {
                        WAIT_FLAG(FIX, M, EVENT_ID0);
                    }
                    bool sp_mode = (m != 1 && m_actual == 1 && TA);

                    if constexpr(FormatA == CubeFormat::ND){
                        sp_mode = (m == 1 || m_actual == 1);
                    }

                    if (init_c) {
                        if constexpr (WithBias) {
                            WAIT_FLAG(MTE2, MTE1, event_id + 4);
                            AscendC::DataCopy(
                                bt_buf, // dst
                                l1_buf_bias,                                  // src
                                AscendC::DataCopyParams(
                                    1,                                         // nBurst
                                    CeilDiv<64>(n_actual * sizeof(BiasDtype)), // lenBurst
                                    0,                                         // srcGap
                                    0));                                       // dstGap
                            SET_FLAG(MTE1, MTE2, event_id + 4);
                            SET_FLAG(MTE1, M, EVENT_ID7);
                            WAIT_FLAG(MTE1, M, EVENT_ID7);
                            AscendC::Mmad(
                                l0c_buf,                                  // C
                                l0a_buf,                                  // A
                                l0b_buf,                                  // B
                                bt_buf, // Bias
                                AscendC::MmadParams(
                                    sp_mode ? CONST_16 : m_actual, // m
                                    n_actual,                      // n
                                    k0_actual,                     // k
                                    0,                             // unitFlag
                                    true,                          // cmatrixSource
                                    false));                       // cmatrixInitVal
                        } else {
                            AscendC::Mmad(
                                l0c_buf, // C
                                l0a_buf, // A
                                l0b_buf, // B
                                AscendC::MmadParams(
                                    sp_mode ? CONST_16 : m_actual, // m
                                    n_actual,                      // n
                                    k0_actual,                     // k
                                    0,                             // unitFlag
                                    false,                         // cmatrixSource
                                    init_c));                      // cmatrixInitVal
                        } 
                    } else {
                        AscendC::Mmad(
                            l0c_buf, // C
                            l0a_buf, // A
                            l0b_buf, // B
                            AscendC::MmadParams(
                                sp_mode ? CONST_16 : m_actual, // m
                                n_actual,                      // n
                                k0_actual,                     // k
                                0,                             // unitFlag
                                false,                         // cmatrixSource
                                init_c));                      // cmatrixInitVal
                    }
                    
                    AscendC::PipeBarrier<PIPE_M>();
                    SET_FLAG(M, MTE1, mte1_mad_event_id);
                }

                ping_flag = 1 - ping_flag;
            }
            SET_FLAG(M, FIX, EVENT_ID0);
            WAIT_FLAG(M, FIX, EVENT_ID0);

            // copy from L0C to gm
            if constexpr (FormatY == CubeFormat::ND) {
                l0c_to_gm<ArchType::ASCEND_V220, DataFormat::ND, OutDtype, float>(
                    gm_c[offset_c], // dst
                    l0c_buf,        // src
                    m_actual,       // MSize
                    n_actual,       // NSize
                    m_round,        // srcStride
                    n);             // dstStride_dst_D
            } else {
                l0c_to_gm<ArchType::ASCEND_V220, DataFormat::NZ, OutDtype, float>(
                    gm_c[offset_c], // dst
                    l0c_buf,        // src
                    m_actual,       // MSize
                    n_round,        // NSize
                    m_round,        // srcStride
                    RoundUp16(m));  // dstStride_dst_D
            }

            SET_FLAG(FIX, M, EVENT_ID0);
        }

        WAIT_FLAG(M, MTE1, EVENT_ID0);
        WAIT_FLAG(M, MTE1, EVENT_ID1);
        WAIT_FLAG(MTE1, MTE2, EVENT_ID0);
        WAIT_FLAG(MTE1, MTE2, EVENT_ID1);
        WAIT_FLAG(MTE1, MTE2, EVENT_ID2);
        WAIT_FLAG(MTE1, MTE2, EVENT_ID3);
        WAIT_FLAG(MTE1, MTE2, EVENT_ID4);
        WAIT_FLAG(MTE1, MTE2, EVENT_ID5);
        WAIT_FLAG(FIX, M, EVENT_ID0);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

private:
    OnChipBuffer<ArchType::ASCEND_V220> buf;
    AscendC::GlobalTensor<InDtype> gm_a;
    AscendC::GlobalTensor<InDtype> gm_b;
    AscendC::GlobalTensor<OutDtype> gm_c;
    AscendC::GlobalTensor<OutDtype> gm_bias;
    AscendC::LocalTensor<InDtype> l1_base_a = buf.GetBuffer<BufferType::ASCEND_CB, InDtype>(0);
    AscendC::LocalTensor<InDtype> l1_base_b = buf.GetBuffer<BufferType::ASCEND_CB, InDtype>(0);
    AscendC::LocalTensor<InDtype> l1_base_bias = buf.GetBuffer<BufferType::ASCEND_CB, InDtype>(0);
    AscendC::LocalTensor<InDtype> l0a_base = buf.GetBuffer<BufferType::ASCEND_L0A, InDtype>(0);
    AscendC::LocalTensor<InDtype> l0b_base = buf.GetBuffer<BufferType::ASCEND_L0B, InDtype>(0);
    AscendC::LocalTensor<float> l0c_buf = buf.GetBuffer<BufferType::ASCEND_L0C, float>(0);
    AscendC::LocalTensor<float> bt_buf = buf.GetBuffer<BufferType::ASCEND_BT, float>(0);

    uint32_t num_core{0};
    uint32_t batch_size{0};
    uint32_t m{0};
    uint32_t k{0};
    uint32_t n{0};
    uint32_t m0{0};
    uint32_t k0{0};
    uint32_t n0{0};
    MatCoord tdim{0};
    MatCoord fdim{0};
    uint32_t core_loop{0};
    uint32_t core_idx{0};
    uint32_t ping_flag{0};
};

#endif
} // namespace PpMatMulNS
#endif
