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

__aicore__ inline void afc_v47_5102_cube(GM_ADDR qwp_, GM_ADDR xd8_, GM_ADDR sT_, GM_ADDR loT_, GM_ADDR xs_, GM_ADDR out_, GM_ADDR workspace, int nch, int ntile, int ngrp) {
    TPipe pipe;
    TPipe* pipe_ptr = GetTPipePtr();
    int _offset = 0;
    if constexpr (g_coreType != AscendC::MIX) {
        CUBE_READY(0, PIPE_FIX);
        CUBE_READY(0, PIPE_FIX);
    }
    GlobalTensor<int8_t> xd8; xd8.SetGlobalBuffer((__gm__ int8_t*) xd8_);
    DBuff<half, TPosition::A2> _l0a; _l0a.Init(128 * 128);
    DBuff<half, TPosition::B2> _l0b; _l0b.Init(128 * 128);
    int _l0acnt = 0;
    int _l0bcnt = 0;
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
    LocalTensor<int> l0b0 = AllocateLocalTensor<TPosition::CO1, int>(32 * 64);
    LocalTensor<int> l0b1 = AllocateLocalTensor<TPosition::CO1, int>(32 * 64);
    LocalTensor<int> l0b2 = AllocateLocalTensor<TPosition::CO1, int>(32 * 64);
    LocalTensor<int> l0b3 = AllocateLocalTensor<TPosition::CO1, int>(32 * 64);
    int t_per_core = CeilDiv(ntile, GetBlockNum());
    int t_begin = t_per_core*get_block_idx();
    int t_end = Min(t_begin + t_per_core, ntile);
    for (int mtile = t_begin; mtile < t_end; mtile += 1) {
        for (int kgroup = 0; kgroup < ngrp; kgroup += 1) {
            const int groupIndex = mtile * ngrp + kgroup;
            int srow = 128*kgroup;
            GM2L1(l1xd_group, xd8[srow * 1024], 1, 4096, 0, 0);
            PipeBarrier<PIPE_ALL>();
            if constexpr (g_coreType != AscendC::MIX) {
                WAIT_VEC(0, PIPE_MTE1);
                AFC5102CpuCubeAcquire(workspace, (groupIndex * 4 + 0 + 1));
                AFC5102CpuCubeWeightFromGm(l1u_lo0, workspace, 65536, 32768);
                AFC5102CpuCubeWeightFromGm(l1u_hi0, workspace, 98304, 32768);
            } else {
                AFC5102CpuCubeWeightFromGm(l1u_lo0, workspace, AFC5102WeightWorkspaceOffset(groupIndex, 0, 0), 32768);
                AFC5102CpuCubeWeightFromGm(l1u_hi0, workspace, AFC5102WeightWorkspaceOffset(groupIndex, 0, 1), 32768);
            }
            for (int _subk = 0; _subk < 512; _subk += 512) {
                LocalTensor<half> _tmp_tensor_96 = _l0a.get(_l0acnt);
                LocalTensor<int8_t> _tmp_tensor_97 = _tmp_tensor_96.ReinterpretCast<int8_t>();
                LocalTensor<half> _tmp_tensor_98 = _l0b.get(_l0bcnt);
                LocalTensor<int8_t> _tmp_tensor_99 = _tmp_tensor_98.ReinterpretCast<int8_t>();
                L0NZ2NZ(_tmp_tensor_97, l1xd_group[0 * 32 + 0 * 128][0 * 32 + _subk * 128], 32, 32*CeilDiv(Min(512 - _subk, 512), 32), 128, 1024);
                L0NZ2NZ(_tmp_tensor_99, l1u_lo0[0 * 32 + _subk * 64], 64, 32*CeilDiv(Min(512 - _subk, 512), 32), 64, 512);
                if (_subk == 0) {
                    MMAD(l0b0[0 * 16 + 0 * 32], _tmp_tensor_97, _tmp_tensor_99, 32, Min(512 - _subk, 512), 64, true);
                } else {
                    MMAD(l0b0[0 * 16 + 0 * 32], _tmp_tensor_97, _tmp_tensor_99, 32, Min(512 - _subk, 512), 64, false);
                }
                _l0acnt = _l0acnt + 1;
                _l0bcnt = _l0bcnt + 1;
            }
            for (int _subk_1 = 0; _subk_1 < 512; _subk_1 += 512) {
                LocalTensor<half> _tmp_tensor_117 = _l0a.get(_l0acnt);
                LocalTensor<int8_t> _tmp_tensor_118 = _tmp_tensor_117.ReinterpretCast<int8_t>();
                LocalTensor<half> _tmp_tensor_119 = _l0b.get(_l0bcnt);
                LocalTensor<int8_t> _tmp_tensor_120 = _tmp_tensor_119.ReinterpretCast<int8_t>();
                L0NZ2NZ(_tmp_tensor_118, l1xd_group[0 * 32 + 512 * 128][0 * 32 + _subk_1 * 128], 32, 32*CeilDiv(Min(512 - _subk_1, 512), 32), 128, 1024);
                L0NZ2NZ(_tmp_tensor_120, l1u_hi0[0 * 32 + _subk_1 * 64], 64, 32*CeilDiv(Min(512 - _subk_1, 512), 32), 64, 512);
                MMAD(l0b0[0 * 16 + 0 * 32], _tmp_tensor_118, _tmp_tensor_120, 32, Min(512 - _subk_1, 512), 64, false);
                _l0acnt = _l0acnt + 1;
                _l0bcnt = _l0bcnt + 1;
            }
            if constexpr (g_coreType != AscendC::MIX) {
                AFC5102CpuCubePublish(workspace, (groupIndex * 4 + 0 + 1));
                CUBE_READY(0, PIPE_FIX);
                WAIT_VEC(0, PIPE_MTE1);
                AFC5102CpuCubeAcquire(workspace, (groupIndex * 4 + 1 + 1));
                AFC5102CpuCubeWeightFromGm(l1u_lo1, workspace, 65536, 32768);
                AFC5102CpuCubeWeightFromGm(l1u_hi1, workspace, 98304, 32768);
            } else {
                AFC5102CpuCubeWeightFromGm(l1u_lo1, workspace, AFC5102WeightWorkspaceOffset(groupIndex, 1, 0), 32768);
                AFC5102CpuCubeWeightFromGm(l1u_hi1, workspace, AFC5102WeightWorkspaceOffset(groupIndex, 1, 1), 32768);
            }
            for (int _subk_2 = 0; _subk_2 < 512; _subk_2 += 512) {
                LocalTensor<half> _tmp_tensor_153 = _l0a.get(_l0acnt);
                LocalTensor<int8_t> _tmp_tensor_154 = _tmp_tensor_153.ReinterpretCast<int8_t>();
                LocalTensor<half> _tmp_tensor_155 = _l0b.get(_l0bcnt);
                LocalTensor<int8_t> _tmp_tensor_156 = _tmp_tensor_155.ReinterpretCast<int8_t>();
                L0NZ2NZ(_tmp_tensor_154, l1xd_group[32 * 32 + 0 * 128][0 * 32 + _subk_2 * 128], 32, 32*CeilDiv(Min(512 - _subk_2, 512), 32), 128, 1024);
                L0NZ2NZ(_tmp_tensor_156, l1u_lo1[0 * 32 + _subk_2 * 64], 64, 32*CeilDiv(Min(512 - _subk_2, 512), 32), 64, 512);
                if (_subk_2 == 0) {
                    MMAD(l0b1[0 * 16 + 0 * 32], _tmp_tensor_154, _tmp_tensor_156, 32, Min(512 - _subk_2, 512), 64, true);
                } else {
                    MMAD(l0b1[0 * 16 + 0 * 32], _tmp_tensor_154, _tmp_tensor_156, 32, Min(512 - _subk_2, 512), 64, false);
                }
                _l0acnt = _l0acnt + 1;
                _l0bcnt = _l0bcnt + 1;
            }
            for (int _subk_3 = 0; _subk_3 < 512; _subk_3 += 512) {
                LocalTensor<half> _tmp_tensor_174 = _l0a.get(_l0acnt);
                LocalTensor<int8_t> _tmp_tensor_175 = _tmp_tensor_174.ReinterpretCast<int8_t>();
                LocalTensor<half> _tmp_tensor_176 = _l0b.get(_l0bcnt);
                LocalTensor<int8_t> _tmp_tensor_177 = _tmp_tensor_176.ReinterpretCast<int8_t>();
                L0NZ2NZ(_tmp_tensor_175, l1xd_group[32 * 32 + 512 * 128][0 * 32 + _subk_3 * 128], 32, 32*CeilDiv(Min(512 - _subk_3, 512), 32), 128, 1024);
                L0NZ2NZ(_tmp_tensor_177, l1u_hi1[0 * 32 + _subk_3 * 64], 64, 32*CeilDiv(Min(512 - _subk_3, 512), 32), 64, 512);
                MMAD(l0b1[0 * 16 + 0 * 32], _tmp_tensor_175, _tmp_tensor_177, 32, Min(512 - _subk_3, 512), 64, false);
                _l0acnt = _l0acnt + 1;
                _l0bcnt = _l0bcnt + 1;
            }
            if constexpr (g_coreType != AscendC::MIX) {
                AFC5102CpuCubePublish(workspace, (groupIndex * 4 + 1 + 1));
                CUBE_READY(0, PIPE_FIX);
                WAIT_VEC(0, PIPE_MTE1);
                AFC5102CpuCubeAcquire(workspace, (groupIndex * 4 + 2 + 1));
                AFC5102CpuCubeWeightFromGm(l1u_lo2, workspace, 65536, 32768);
                AFC5102CpuCubeWeightFromGm(l1u_hi2, workspace, 98304, 32768);
            } else {
                AFC5102CpuCubeWeightFromGm(l1u_lo2, workspace, AFC5102WeightWorkspaceOffset(groupIndex, 2, 0), 32768);
                AFC5102CpuCubeWeightFromGm(l1u_hi2, workspace, AFC5102WeightWorkspaceOffset(groupIndex, 2, 1), 32768);
            }
            for (int _subk_4 = 0; _subk_4 < 512; _subk_4 += 512) {
                LocalTensor<half> _tmp_tensor_210 = _l0a.get(_l0acnt);
                LocalTensor<int8_t> _tmp_tensor_211 = _tmp_tensor_210.ReinterpretCast<int8_t>();
                LocalTensor<half> _tmp_tensor_212 = _l0b.get(_l0bcnt);
                LocalTensor<int8_t> _tmp_tensor_213 = _tmp_tensor_212.ReinterpretCast<int8_t>();
                L0NZ2NZ(_tmp_tensor_211, l1xd_group[64 * 32 + 0 * 128][0 * 32 + _subk_4 * 128], 32, 32*CeilDiv(Min(512 - _subk_4, 512), 32), 128, 1024);
                L0NZ2NZ(_tmp_tensor_213, l1u_lo2[0 * 32 + _subk_4 * 64], 64, 32*CeilDiv(Min(512 - _subk_4, 512), 32), 64, 512);
                if (_subk_4 == 0) {
                    MMAD(l0b2[0 * 16 + 0 * 32], _tmp_tensor_211, _tmp_tensor_213, 32, Min(512 - _subk_4, 512), 64, true);
                } else {
                    MMAD(l0b2[0 * 16 + 0 * 32], _tmp_tensor_211, _tmp_tensor_213, 32, Min(512 - _subk_4, 512), 64, false);
                }
                _l0acnt = _l0acnt + 1;
                _l0bcnt = _l0bcnt + 1;
            }
            for (int _subk_5 = 0; _subk_5 < 512; _subk_5 += 512) {
                LocalTensor<half> _tmp_tensor_231 = _l0a.get(_l0acnt);
                LocalTensor<int8_t> _tmp_tensor_232 = _tmp_tensor_231.ReinterpretCast<int8_t>();
                LocalTensor<half> _tmp_tensor_233 = _l0b.get(_l0bcnt);
                LocalTensor<int8_t> _tmp_tensor_234 = _tmp_tensor_233.ReinterpretCast<int8_t>();
                L0NZ2NZ(_tmp_tensor_232, l1xd_group[64 * 32 + 512 * 128][0 * 32 + _subk_5 * 128], 32, 32*CeilDiv(Min(512 - _subk_5, 512), 32), 128, 1024);
                L0NZ2NZ(_tmp_tensor_234, l1u_hi2[0 * 32 + _subk_5 * 64], 64, 32*CeilDiv(Min(512 - _subk_5, 512), 32), 64, 512);
                MMAD(l0b2[0 * 16 + 0 * 32], _tmp_tensor_232, _tmp_tensor_234, 32, Min(512 - _subk_5, 512), 64, false);
                _l0acnt = _l0acnt + 1;
                _l0bcnt = _l0bcnt + 1;
            }
            if constexpr (g_coreType != AscendC::MIX) {
                AFC5102CpuCubePublish(workspace, (groupIndex * 4 + 2 + 1));
                CUBE_READY(0, PIPE_FIX);
                WAIT_VEC(0, PIPE_MTE1);
                AFC5102CpuCubeAcquire(workspace, (groupIndex * 4 + 3 + 1));
                AFC5102CpuCubeWeightFromGm(l1u_lo3, workspace, 65536, 32768);
                AFC5102CpuCubeWeightFromGm(l1u_hi3, workspace, 98304, 32768);
            } else {
                AFC5102CpuCubeWeightFromGm(l1u_lo3, workspace, AFC5102WeightWorkspaceOffset(groupIndex, 3, 0), 32768);
                AFC5102CpuCubeWeightFromGm(l1u_hi3, workspace, AFC5102WeightWorkspaceOffset(groupIndex, 3, 1), 32768);
            }
            for (int _subk_6 = 0; _subk_6 < 512; _subk_6 += 512) {
                LocalTensor<half> _tmp_tensor_267 = _l0a.get(_l0acnt);
                LocalTensor<int8_t> _tmp_tensor_268 = _tmp_tensor_267.ReinterpretCast<int8_t>();
                LocalTensor<half> _tmp_tensor_269 = _l0b.get(_l0bcnt);
                LocalTensor<int8_t> _tmp_tensor_270 = _tmp_tensor_269.ReinterpretCast<int8_t>();
                L0NZ2NZ(_tmp_tensor_268, l1xd_group[96 * 32 + 0 * 128][0 * 32 + _subk_6 * 128], 32, 32*CeilDiv(Min(512 - _subk_6, 512), 32), 128, 1024);
                L0NZ2NZ(_tmp_tensor_270, l1u_lo3[0 * 32 + _subk_6 * 64], 64, 32*CeilDiv(Min(512 - _subk_6, 512), 32), 64, 512);
                if (_subk_6 == 0) {
                    MMAD(l0b3[0 * 16 + 0 * 32], _tmp_tensor_268, _tmp_tensor_270, 32, Min(512 - _subk_6, 512), 64, true);
                } else {
                    MMAD(l0b3[0 * 16 + 0 * 32], _tmp_tensor_268, _tmp_tensor_270, 32, Min(512 - _subk_6, 512), 64, false);
                }
                _l0acnt = _l0acnt + 1;
                _l0bcnt = _l0bcnt + 1;
            }
            for (int _subk_7 = 0; _subk_7 < 512; _subk_7 += 512) {
                LocalTensor<half> _tmp_tensor_288 = _l0a.get(_l0acnt);
                LocalTensor<int8_t> _tmp_tensor_289 = _tmp_tensor_288.ReinterpretCast<int8_t>();
                LocalTensor<half> _tmp_tensor_290 = _l0b.get(_l0bcnt);
                LocalTensor<int8_t> _tmp_tensor_291 = _tmp_tensor_290.ReinterpretCast<int8_t>();
                L0NZ2NZ(_tmp_tensor_289, l1xd_group[96 * 32 + 512 * 128][0 * 32 + _subk_7 * 128], 32, 32*CeilDiv(Min(512 - _subk_7, 512), 32), 128, 1024);
                L0NZ2NZ(_tmp_tensor_291, l1u_hi3[0 * 32 + _subk_7 * 64], 64, 32*CeilDiv(Min(512 - _subk_7, 512), 32), 64, 512);
                MMAD(l0b3[0 * 16 + 0 * 32], _tmp_tensor_289, _tmp_tensor_291, 32, Min(512 - _subk_7, 512), 64, false);
                _l0acnt = _l0acnt + 1;
                _l0bcnt = _l0bcnt + 1;
            }
            if constexpr (g_coreType != AscendC::MIX) {
                AFC5102CpuCubePublish(workspace, (groupIndex * 4 + 3 + 1));
                CUBE_READY(0, PIPE_FIX);
                WAIT_VEC(1, PIPE_FIX);
                AFC5102L0C2UBND(d_ub[0], l0b0, workspace, 0, 32, 64, groupIndex + 1, true, false);
                AFC5102L0C2UBND(d_ub[2048], l0b1, workspace, 2048, 32, 64, groupIndex + 1, false, false);
                AFC5102L0C2UBND(d_ub[4096], l0b2, workspace, 4096, 32, 64, groupIndex + 1, false, false);
                AFC5102L0C2UBND(d_ub[6144], l0b3, workspace, 6144, 32, 64, groupIndex + 1, false, true);
                CUBE_READY(1, PIPE_FIX);
            } else {
                const int dotOffset = AFC5102DotWorkspaceBaseElements(ntile, ngrp) +
                                      groupIndex * AFC5102_DOT_ELEMENTS_PER_GROUP;
                AFC5102L0C2UBND(d_ub[0], l0b0, workspace, dotOffset, 32, 64, groupIndex + 1, true, false);
                AFC5102L0C2UBND(d_ub[2048], l0b1, workspace, dotOffset + 2048, 32, 64, groupIndex + 1, false, false);
                AFC5102L0C2UBND(d_ub[4096], l0b2, workspace, dotOffset + 4096, 32, 64, groupIndex + 1, false, false);
                AFC5102L0C2UBND(d_ub[6144], l0b3, workspace, dotOffset + 6144, 32, 64, groupIndex + 1, false, true);
            }
        }
    }
    if constexpr (g_coreType != AscendC::MIX) {
        WAIT_VEC(1, PIPE_FIX);
        WAIT_VEC(1, PIPE_FIX);
    }

    // Auto generated code. Readability is not guaranteed.
}
