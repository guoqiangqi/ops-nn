/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once
#include "afc_v47_5102_tensorutils.h"

__aicore__ inline void afc_v47_5102_vec(GM_ADDR qwp_, GM_ADDR xd8_, GM_ADDR sT_, GM_ADDR loT_, GM_ADDR xs_, GM_ADDR out_, GM_ADDR workspace, int nch, int ntile, int ngrp, int phase = -1) {
    TPipe pipe;
    TPipe* pipe_ptr = GetTPipePtr();
    int _offset = 0;
    if constexpr (g_coreType != AscendC::MIX) {
        VEC_READY(1, PIPE_V);
        VEC_READY(1, PIPE_V);
    }
    GlobalTensor<uint8_t> qwp; qwp.SetGlobalBuffer((__gm__ uint8_t*) qwp_);
    GlobalTensor<half> sT; sT.SetGlobalBuffer((__gm__ half*) sT_);
    GlobalTensor<half> loT; loT.SetGlobalBuffer((__gm__ half*) loT_);
    GlobalTensor<float> xs; xs.SetGlobalBuffer((__gm__ float*) xs_);
    GlobalTensor<float> out; out.SetGlobalBuffer((__gm__ float*) out_);
    // pipe_ptr->Reset();
    // OccupyMMTE1Events();
    // END: Auto inserted buffers/events/GMTensors
    // ----- User's codes start from here -----
    LocalTensor<int> d_ub = AllocateLocalTensor<TPosition::VECCALC, int>(128 * 64);
    LocalTensor<half> s_ub = AllocateLocalTensor<TPosition::VECCALC, half>(128 * 64);
    LocalTensor<half> lo_ub = AllocateLocalTensor<TPosition::VECCALC, half>(128 * 64);
    LocalTensor<float> xs_ub = AllocateLocalTensor<TPosition::VECCALC, float>(128 * 8);
    LocalTensor<float> acc_ub = AllocateLocalTensor<TPosition::VECCALC, float>(1 * 64);
    LocalTensor<uint8_t> qw_ub = AllocateLocalTensor<TPosition::VECCALC, uint8_t>(1 * 8192);
    LocalTensor<int8_t> u_ub = AllocateLocalTensor<TPosition::VECCALC, int8_t>(1 * 32768);
    LocalTensor<half> dec_src_h = AllocateLocalTensor<TPosition::VECCALC, half>(1 * 256);
    LocalTensor<half> dec_q_h = AllocateLocalTensor<TPosition::VECCALC, half>(1 * 256);
    LocalTensor<half> dec_next_h = AllocateLocalTensor<TPosition::VECCALC, half>(1 * 256);
    LocalTensor<int8_t> dec_next_i8 = AllocateLocalTensor<TPosition::VECCALC, int8_t>(1 * 256);
    LocalTensor<float> corr_a = AllocateLocalTensor<TPosition::VECCALC, float>(1 * 64);
    LocalTensor<float> corr_b = AllocateLocalTensor<TPosition::VECCALC, float>(1 * 64);
    LocalTensor<float> corr_x = AllocateLocalTensor<TPosition::VECCALC, float>(1 * 64);
    LocalTensor<int8_t> l1u_lo0 = AllocateLocalTensor<TPosition::A1, int8_t>(64 * 512);
    LocalTensor<int8_t> l1u_lo1 = AllocateLocalTensor<TPosition::A1, int8_t>(64 * 512);
    LocalTensor<int8_t> l1u_lo2 = AllocateLocalTensor<TPosition::A1, int8_t>(64 * 512);
    LocalTensor<int8_t> l1u_lo3 = AllocateLocalTensor<TPosition::A1, int8_t>(64 * 512);
    LocalTensor<int8_t> l1u_hi0 = AllocateLocalTensor<TPosition::A1, int8_t>(64 * 512);
    LocalTensor<int8_t> l1u_hi1 = AllocateLocalTensor<TPosition::A1, int8_t>(64 * 512);
    LocalTensor<int8_t> l1u_hi2 = AllocateLocalTensor<TPosition::A1, int8_t>(64 * 512);
    LocalTensor<int8_t> l1u_hi3 = AllocateLocalTensor<TPosition::A1, int8_t>(64 * 512);
    LocalTensor<int8_t> l1xd_group = AllocateLocalTensor<TPosition::A1, int8_t>(128 * 1024);
    int t_per_core = CeilDiv(ntile, GetBlockNum());
    int t_begin = t_per_core*get_block_idx();
    int t_end = Min(t_begin + t_per_core, ntile);
    for (int mtile = t_begin; mtile < t_end; mtile += 1) {
        if (phase != 0) {
            AFC5102Zero(acc_ub, 64);
            PipeBarrier<PIPE_ALL>();
        }
        for (int kgroup = 0; kgroup < ngrp; kgroup += 1) {
            const int groupIndex = mtile * ngrp + kgroup;
            if (phase != 0) {
                GM2UBPAD(s_ub, sT[128*kgroup * 256 + 64*mtile], 128, 128, 128*ntile - 128, 0);
                GM2UBPAD(lo_ub, loT[128*kgroup * 256 + 64*mtile], 128, 128, 128*ntile - 128, 0);
                GM2UBPAD(xs_ub, xs[128*kgroup * 8], 128, 32, 0, 0);
                PipeBarrier<PIPE_ALL>();
            }
            if (phase != 1) {
            if constexpr (g_coreType != AscendC::MIX) {
                WAIT_CUBE(0, PIPE_MTE3);
                AFC5102CpuVecAcquire(workspace, (groupIndex * 4 + 0 + 1));
            }
            int blk = 4*kgroup + mtile*nch;
            GM2UBPAD(qw_ub, qwp[blk * 16384], 1, 8192, 0, 0);
            PipeBarrier<PIPE_ALL>();
            AFC5102Decode2Bit(qw_ub, u_ub, dec_src_h, dec_q_h, dec_next_h, dec_next_i8, 32);
            PipeBarrier<PIPE_ALL>();
            if constexpr (g_coreType != AscendC::MIX) {
                UB2L1(l1u_lo0[0 * 32 + 0 * 64], u_ub, 1, 1024, 0, 0);
                AFC5102CpuVecWeightToGm(u_ub, workspace, 65536, 32768);
            } else {
                AFC5102CpuVecWeightToGm(u_ub, workspace, AFC5102WeightWorkspaceOffset(groupIndex, 0, 0), 32768);
            }
            PipeBarrier<PIPE_ALL>();
            GM2UBPAD(qw_ub, qwp[blk * 16384 + 8192], 1, 8192, 0, 0);
            PipeBarrier<PIPE_ALL>();
            AFC5102Decode2Bit(qw_ub, u_ub, dec_src_h, dec_q_h, dec_next_h, dec_next_i8, 32);
            PipeBarrier<PIPE_ALL>();
            if constexpr (g_coreType != AscendC::MIX) {
                UB2L1(l1u_hi0[0 * 32 + 0 * 64], u_ub, 1, 1024, 0, 0);
                AFC5102CpuVecWeightToGm(u_ub, workspace, 98304, 32768);
                AFC5102CpuVecPublish(workspace, (groupIndex * 4 + 0 + 1));
                VEC_READY(0, PIPE_MTE3);
                WAIT_CUBE(0, PIPE_MTE3);
                AFC5102CpuVecAcquire(workspace, (groupIndex * 4 + 1 + 1));
            } else {
                AFC5102CpuVecWeightToGm(u_ub, workspace, AFC5102WeightWorkspaceOffset(groupIndex, 0, 1), 32768);
            }
            int blk_1 = 4*kgroup + mtile*nch + 1;
            GM2UBPAD(qw_ub, qwp[blk_1 * 16384], 1, 8192, 0, 0);
            PipeBarrier<PIPE_ALL>();
            AFC5102Decode2Bit(qw_ub, u_ub, dec_src_h, dec_q_h, dec_next_h, dec_next_i8, 32);
            PipeBarrier<PIPE_ALL>();
            if constexpr (g_coreType != AscendC::MIX) {
                UB2L1(l1u_lo1[0 * 32 + 0 * 64], u_ub, 1, 1024, 0, 0);
                AFC5102CpuVecWeightToGm(u_ub, workspace, 65536, 32768);
            } else {
                AFC5102CpuVecWeightToGm(u_ub, workspace, AFC5102WeightWorkspaceOffset(groupIndex, 1, 0), 32768);
            }
            PipeBarrier<PIPE_ALL>();
            GM2UBPAD(qw_ub, qwp[blk_1 * 16384 + 8192], 1, 8192, 0, 0);
            PipeBarrier<PIPE_ALL>();
            AFC5102Decode2Bit(qw_ub, u_ub, dec_src_h, dec_q_h, dec_next_h, dec_next_i8, 32);
            PipeBarrier<PIPE_ALL>();
            if constexpr (g_coreType != AscendC::MIX) {
                UB2L1(l1u_hi1[0 * 32 + 0 * 64], u_ub, 1, 1024, 0, 0);
                AFC5102CpuVecWeightToGm(u_ub, workspace, 98304, 32768);
                AFC5102CpuVecPublish(workspace, (groupIndex * 4 + 1 + 1));
                VEC_READY(0, PIPE_MTE3);
                WAIT_CUBE(0, PIPE_MTE3);
                AFC5102CpuVecAcquire(workspace, (groupIndex * 4 + 2 + 1));
            } else {
                AFC5102CpuVecWeightToGm(u_ub, workspace, AFC5102WeightWorkspaceOffset(groupIndex, 1, 1), 32768);
            }
            int blk_2 = 4*kgroup + mtile*nch + 2;
            GM2UBPAD(qw_ub, qwp[blk_2 * 16384], 1, 8192, 0, 0);
            PipeBarrier<PIPE_ALL>();
            AFC5102Decode2Bit(qw_ub, u_ub, dec_src_h, dec_q_h, dec_next_h, dec_next_i8, 32);
            PipeBarrier<PIPE_ALL>();
            if constexpr (g_coreType != AscendC::MIX) {
                UB2L1(l1u_lo2[0 * 32 + 0 * 64], u_ub, 1, 1024, 0, 0);
                AFC5102CpuVecWeightToGm(u_ub, workspace, 65536, 32768);
            } else {
                AFC5102CpuVecWeightToGm(u_ub, workspace, AFC5102WeightWorkspaceOffset(groupIndex, 2, 0), 32768);
            }
            PipeBarrier<PIPE_ALL>();
            GM2UBPAD(qw_ub, qwp[blk_2 * 16384 + 8192], 1, 8192, 0, 0);
            PipeBarrier<PIPE_ALL>();
            AFC5102Decode2Bit(qw_ub, u_ub, dec_src_h, dec_q_h, dec_next_h, dec_next_i8, 32);
            PipeBarrier<PIPE_ALL>();
            if constexpr (g_coreType != AscendC::MIX) {
                UB2L1(l1u_hi2[0 * 32 + 0 * 64], u_ub, 1, 1024, 0, 0);
                AFC5102CpuVecWeightToGm(u_ub, workspace, 98304, 32768);
                AFC5102CpuVecPublish(workspace, (groupIndex * 4 + 2 + 1));
                VEC_READY(0, PIPE_MTE3);
                WAIT_CUBE(0, PIPE_MTE3);
                AFC5102CpuVecAcquire(workspace, (groupIndex * 4 + 3 + 1));
            } else {
                AFC5102CpuVecWeightToGm(u_ub, workspace, AFC5102WeightWorkspaceOffset(groupIndex, 2, 1), 32768);
            }
            int blk_3 = 4*kgroup + mtile*nch + 3;
            GM2UBPAD(qw_ub, qwp[blk_3 * 16384], 1, 8192, 0, 0);
            PipeBarrier<PIPE_ALL>();
            AFC5102Decode2Bit(qw_ub, u_ub, dec_src_h, dec_q_h, dec_next_h, dec_next_i8, 32);
            PipeBarrier<PIPE_ALL>();
            if constexpr (g_coreType != AscendC::MIX) {
                UB2L1(l1u_lo3[0 * 32 + 0 * 64], u_ub, 1, 1024, 0, 0);
                AFC5102CpuVecWeightToGm(u_ub, workspace, 65536, 32768);
            } else {
                AFC5102CpuVecWeightToGm(u_ub, workspace, AFC5102WeightWorkspaceOffset(groupIndex, 3, 0), 32768);
            }
            PipeBarrier<PIPE_ALL>();
            GM2UBPAD(qw_ub, qwp[blk_3 * 16384 + 8192], 1, 8192, 0, 0);
            PipeBarrier<PIPE_ALL>();
            AFC5102Decode2Bit(qw_ub, u_ub, dec_src_h, dec_q_h, dec_next_h, dec_next_i8, 32);
            PipeBarrier<PIPE_ALL>();
            if constexpr (g_coreType != AscendC::MIX) {
                UB2L1(l1u_hi3[0 * 32 + 0 * 64], u_ub, 1, 1024, 0, 0);
                AFC5102CpuVecWeightToGm(u_ub, workspace, 98304, 32768);
                AFC5102CpuVecPublish(workspace, (groupIndex * 4 + 3 + 1));
                VEC_READY(0, PIPE_MTE3);
            } else {
                AFC5102CpuVecWeightToGm(u_ub, workspace, AFC5102WeightWorkspaceOffset(groupIndex, 3, 1), 32768);
            }
            }
            if (phase != 0) {
                if constexpr (g_coreType != AscendC::MIX) {
                    WAIT_CUBE(1, PIPE_V);
                    AFC5102Corr(d_ub, s_ub, lo_ub, xs_ub, acc_ub, corr_a, corr_b, corr_x,
                               workspace, groupIndex + 1, 128, 64);
                    VEC_READY(1, PIPE_V);
                } else {
                    const int dotOffset = AFC5102DotWorkspaceBaseElements(ntile, ngrp) +
                                          groupIndex * AFC5102_DOT_ELEMENTS_PER_GROUP;
                    AFC5102Corr(d_ub, s_ub, lo_ub, xs_ub, acc_ub, corr_a, corr_b, corr_x,
                               workspace, groupIndex + 1, 128, 64, dotOffset);
                }
            }
        }
        if (phase != 0) {
            PipeBarrier<PIPE_ALL>();
            UB2GMPAD(out[64*mtile], acc_ub, 1, 256, 0, 0);
        }
    }
    if constexpr (g_coreType != AscendC::MIX) {
        WAIT_CUBE(0, PIPE_MTE3);
        WAIT_CUBE(0, PIPE_MTE3);
    }

    // Auto generated code. Readability is not guaranteed.
}
