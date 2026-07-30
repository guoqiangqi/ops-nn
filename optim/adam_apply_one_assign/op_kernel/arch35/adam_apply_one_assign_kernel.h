/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
/*!
 * \file adam_apply_one_assign_kernel.h
 * \brief
 */
#pragma once
#include "kernel_operator.h"
#include "adam_tiling_struct.h"
#include "adam_struct.h"

// ============================================================
// Kernel 侧辅助函数 (int64_t* 版本, 无 std::vector)
// ============================================================

__aicore__ inline void GetCoreRange(int64_t core_id, int64_t tiles_main, int64_t cores_tail, int64_t& start,
                                    int64_t& end)
{
    if (core_id < cores_tail) {
        start = core_id * (tiles_main + 1);
        end = start + tiles_main + 1;
    } else {
        start = cores_tail * (tiles_main + 1) + (core_id - cores_tail) * tiles_main;
        end = start + tiles_main;
    }
}

__aicore__ inline int64_t GetUBSplitRange(int64_t a_o_off, int64_t a_o, int64_t a_i, int64_t a_i_tail)
{
    return (a_o_off == a_o - 1) ? a_i_tail : a_i;
}

__aicore__ inline bool FlatToEffectiveCoord(int64_t flat, const int64_t* max_bro_shape, int64_t rank,
                                            int64_t split_axis, int64_t a_i, int64_t a_o, int64_t* eff_coord)
{
    for (int64_t d = 0; d < rank; d++)
        eff_coord[d] = 0;
    int64_t a_o_off = flat % a_o;
    int64_t outer = flat / a_o;
    for (int64_t d = split_axis - 1; d >= 0; d--) {
        eff_coord[d] = outer % max_bro_shape[d];
        outer /= max_bro_shape[d];
    }
    eff_coord[split_axis] = a_o_off * a_i;
    return true;
}

__aicore__ inline int64_t CalcInputOffset(const int64_t* eff_coord, const int64_t* strides, int64_t rank)
{
    int64_t offset = 0;
    for (int64_t d = 0; d < rank; d++)
        offset += eff_coord[d] * strides[d];
    return offset;
}

__aicore__ inline int64_t CalcOutputOffset(const int64_t* eff_coord, const int64_t* strides, int64_t rank)
{
    int64_t offset = 0;
    for (int64_t d = 0; d < rank; d++)
        offset += eff_coord[d] * strides[d];
    return offset;
}

__aicore__ inline int64_t CalcInputTransferCount(const int64_t* normal_shape, int64_t rank, int64_t split_axis,
                                                 int64_t a_i_seg)
{
    int64_t split_elems = (normal_shape[split_axis] == 1) ? 1 : a_i_seg;
    int64_t inner_elems = 1;
    for (int64_t d = split_axis + 1; d < rank; d++)
        inner_elems *= normal_shape[d];
    return split_elems * inner_elems;
}

__aicore__ inline int64_t CalcOutputTransferCount(const int64_t* normal_shape, int64_t rank, int64_t split_axis,
                                                  int64_t a_i_seg)
{
    int64_t split_elems = (normal_shape[split_axis] == 1) ? 1 : a_i_seg;
    int64_t inner_elems = 1;
    for (int64_t d = split_axis + 1; d < rank; d++)
        inner_elems *= normal_shape[d];
    return split_elems * inner_elems;
}

template <typename T>
__simd_vf__ inline void MulAddVF(__ubuf__ T* dstAddr, __ubuf__ T* src0Addr, __ubuf__ T* src1Addr, uint32_t count,
                                 uint32_t oneRepeatSize, uint16_t repeatTimes);

template <typename T, int64_t RANK>
class AdamKernel {
    static constexpr int64_t ND = (RANK <= 5) ? RANK : 5;
    static constexpr uint32_t VL = AscendC::GetVecLen() / sizeof(float);
    static constexpr bool NEED_CAST = !std::is_same_v<T, float>;

    AscendC::TPipe pipe_;
    const AdamTilingData<RANK>* td_;
    AscendC::GlobalTensor<T> gmIn_[kMaxInputSlots];
    AscendC::GlobalTensor<T> gmOut_[kMaxOutputSlots];
    AscendC::TBuf<AscendC::TPosition::VECCALC> buf_[kPhysNodes];
    AscendC::MultiCopyParams<T, ND> nddmaParams_[kMaxInputSlots];
    int64_t nddmaOuterIters_[kMaxInputSlots];
    int64_t nddma_dims_;

public:
    __aicore__ inline void Init(GM_ADDR inputs[kMaxInputSlots], GM_ADDR outputs[kMaxOutputSlots],
                                const AdamTilingData<RANK>* td)
    {
        td_ = td;
        for (int i = 0; i < kMaxInputSlots; i++)
            gmIn_[i].SetGlobalBuffer((__gm__ T*)inputs[i]);
        for (int i = 0; i < kMaxOutputSlots; i++)
            gmOut_[i].SetGlobalBuffer((__gm__ T*)outputs[i]);
        for (int i = 0; i < kPhysNodes; i++)
            pipe_.InitBuffer(buf_[i], td_->per_buf_bytes);

        const int64_t* dstShape = td_->max_bro_shape;
        int64_t k = td_->split.axis;
        nddma_dims_ = (RANK - k <= ND) ? (RANK - k) : ND;
        for (int inp = 0; inp < kMaxInputSlots; inp++) {
            int64_t inner = 1;
            int64_t nd = 0;
            for (int64_t d = RANK - 1; d >= k && nd < ND; d--) {
                nddmaParams_[inp].loopInfo.loopSize[nd] = (d == k) ? 0 : dstShape[d];
                nddmaParams_[inp].loopInfo.loopSrcStride[nd] = td_->input_strides[inp][d];
                nddmaParams_[inp].loopInfo.loopDstStride[nd] = inner;
                nddmaParams_[inp].loopInfo.loopLpSize[nd] = 0;
                nddmaParams_[inp].loopInfo.loopRpSize[nd] = 0;
                inner *= (d == k) ? td_->split.a_i : dstShape[d];
                nd++;
            }
            for (; nd < ND; nd++) {
                nddmaParams_[inp].loopInfo.loopSize[nd] = 1;
                nddmaParams_[inp].loopInfo.loopSrcStride[nd] = 0;
                nddmaParams_[inp].loopInfo.loopDstStride[nd] = inner;
                nddmaParams_[inp].loopInfo.loopLpSize[nd] = 0;
                nddmaParams_[inp].loopInfo.loopRpSize[nd] = 0;
            }
            nddmaOuterIters_[inp] = 1;
            for (int64_t d = k; d < RANK - nddma_dims_; d++)
                nddmaOuterIters_[inp] *= (d == k) ? td_->split.a_i : dstShape[d];
        }
    }

    __aicore__ inline void Process()
    {
        int32_t evMTE2toV = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_V));
        int32_t evVtoMTE2 = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE2));
        int32_t evVtoMTE3 = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE3));
        int32_t evMTE3toMTE2 = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE3_MTE2));

        int64_t start, end;
        GetCoreRange(AscendC::GetBlockIdx(), td_->multicore.tiles_main, td_->multicore.cores_tail, start, end);

        int64_t inner_count = 1;
        for (int64_t d = td_->split.axis + 1; d < RANK; d++)
            inner_count *= td_->max_bro_shape[d];

        int64_t coord[8] = {};
        for (int64_t flat = start; flat < end; flat++) {
            int64_t a_i_seg = GetUBSplitRange(flat % td_->split.a_o, td_->split.a_o, td_->split.a_i,
                                              td_->split.a_i_tail);
            int64_t count = a_i_seg * inner_count;
            FlatToEffectiveCoord(flat, td_->max_bro_shape, RANK, td_->split.axis, td_->split.a_i, td_->split.a_o,
                                 coord);

            if (flat != start)
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(evMTE3toMTE2);

            if constexpr (NEED_CAST) {
                ProcessFP16(coord, a_i_seg, count, evMTE2toV, evVtoMTE2, evVtoMTE3);
            } else {
                ProcessFP32(coord, a_i_seg, count, evMTE2toV, evVtoMTE2, evVtoMTE3);
            }

            if (flat != end - 1)
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(evMTE3toMTE2);
        }
    }

private:
    // ============================================================
    // FP32 路径: P=5，无 Cast，所有数据直接以 float32 搬入/计算/搬出
    // ============================================================
    __aicore__ inline void ProcessFP32(const int64_t* coord, int64_t a_i_seg, int64_t count,
                                        int32_t evMTE2toV, int32_t evVtoMTE2, int32_t evVtoMTE3)
    {
        constexpr int UB0 = 0, UB1 = 1, UB2 = 2, UB3 = 3, UB4 = 4;
        constexpr int IN0 = 0, IN1 = 1, IN2 = 2, IN3 = 3, IN4 = 4;
        constexpr int MUL = 5, MUL1 = 6, MUL2 = 7, MUL3 = 8, ADD2 = 9;
        constexpr int OUT0 = 0, OUT1 = 1, OUT2 = 2;

        // S1a: CopyInBrc IN0→UB0
        CopyInBrc(coord, IN0, UB0, a_i_seg);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
        // S1b: Mul(UB2, UB0, UB0)
        AscendC::Mul(buf_[UB2].template Get<float>(), buf_[UB0].template Get<float>(),
                     buf_[UB0].template Get<float>(), count);

        // S2a: CopyInBrc MUL1→UB1
        CopyInBrc(coord, MUL1, UB1, a_i_seg);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
        // S2b: Mul(UB3, UB0, UB1)
        AscendC::Mul(buf_[UB3].template Get<float>(), buf_[UB0].template Get<float>(),
                     buf_[UB1].template Get<float>(), count);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);

        // S3a: CopyInBrc IN2→UB0
        CopyInBrc(coord, IN2, UB0, a_i_seg);
        // S3b: CopyInBrc MUL→UB1
        CopyInBrc(coord, MUL, UB1, a_i_seg);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
        // S3c: MulAddDst(UB3←UB1·UB0+UB3)
        CallMulAddVF(UB3, UB1, UB0, count);

        // S4a: CopyInBrc MUL3→UB4
        CopyInBrc(coord, MUL3, UB4, a_i_seg);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
        // S4b: Mul(UB4, UB2, UB4)
        AscendC::Mul(buf_[UB4].template Get<float>(), buf_[UB2].template Get<float>(),
                     buf_[UB4].template Get<float>(), count);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);

        // S5a: CopyInBrc IN1→UB0
        CopyInBrc(coord, IN1, UB0, a_i_seg);
        // S5b: CopyInBrc MUL2→UB2
        CopyInBrc(coord, MUL2, UB2, a_i_seg);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
        // S5c: MulAddDst(UB4←UB0·UB2+UB4)
        CallMulAddVF(UB4, UB0, UB2, count);

        // S6: Sqrt(UB0, UB4)
        AscendC::Sqrt(buf_[UB0].template Get<float>(), buf_[UB4].template Get<float>(), count);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);

        // S7a: CopyInBrc ADD2→UB2
        CopyInBrc(coord, ADD2, UB2, a_i_seg);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
        // S7b: Add(UB1, UB0, UB2)
        AscendC::Add(buf_[UB1].template Get<float>(), buf_[UB0].template Get<float>(),
                     buf_[UB2].template Get<float>(), count);

        // S8a: Muls(UB3, UB3, 1.0)
        AscendC::Muls(buf_[UB3].template Get<float>(), buf_[UB3].template Get<float>(), static_cast<float>(1.0),
                      count);
        // S8b: Div(UB2, UB3, UB1)
        AscendC::Div(buf_[UB2].template Get<float>(), buf_[UB3].template Get<float>(),
                     buf_[UB1].template Get<float>(), count);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);

        // S9a: CopyInBrc IN4→UB0
        CopyInBrc(coord, IN4, UB0, a_i_seg);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
        // S9b: Mul(UB1, UB2, UB0)
        AscendC::Mul(buf_[UB1].template Get<float>(), buf_[UB2].template Get<float>(),
                     buf_[UB0].template Get<float>(), count);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);

        // S10a: CopyInBrc IN3→UB0
        CopyInBrc(coord, IN3, UB0, a_i_seg);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
        // S10b: Sub(UB2, UB0, UB1)
        AscendC::Sub(buf_[UB2].template Get<float>(), buf_[UB0].template Get<float>(),
                     buf_[UB1].template Get<float>(), count);

        // CopyOut: UB4→OUT0, UB3→OUT1, UB2→OUT2
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(evVtoMTE3);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(evVtoMTE3);
        CopyOutOne(coord, OUT0, UB4, a_i_seg);
        CopyOutOne(coord, OUT1, UB3, a_i_seg);
        CopyOutOne(coord, OUT2, UB2, a_i_seg);
    }

    // ============================================================
    // FP16 路径: CopyIn→Cast→VF→Cast→CopyOut, P=6
    //   UB0-UB4: fp32 计算 buffer
    //   UB5(TEMP): fp16 i/o 临时 buffer
    // ============================================================
    __aicore__ inline void ProcessFP16(const int64_t* coord, int64_t a_i_seg, int64_t count,
                                        int32_t evMTE2toV, int32_t evVtoMTE2, int32_t evVtoMTE3)
    {
        constexpr int UB0 = 0, UB1 = 1, UB2 = 2, UB3 = 3, UB4 = 4;
        constexpr int TEMP = 5;
        constexpr int IN0 = 0, IN1 = 1, IN2 = 2, IN3 = 3, IN4 = 4;
        constexpr int MUL = 5, MUL1 = 6, MUL2 = 7, MUL3 = 8, ADD2 = 9;
        constexpr int OUT0 = 0, OUT1 = 1, OUT2 = 2;

        // S1a: CopyInBrc IN0(fp16)→TEMP, Cast TEMP→UB0(fp32)
        CopyInBrc(coord, IN0, TEMP, a_i_seg);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
        AscendC::Cast(buf_[UB0].template Get<float>(), buf_[TEMP].template Get<T>(),
                      AscendC::RoundMode::CAST_NONE, count);
        // S1b: Mul(UB2, UB0, UB0)
        AscendC::Mul(buf_[UB2].template Get<float>(), buf_[UB0].template Get<float>(),
                     buf_[UB0].template Get<float>(), count);
        // WAR: S1a Cast(V)读完TEMP → S2a CopyInBrc(MTE2)可覆写TEMP
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);

        // S2a: CopyInBrc MUL1(fp16)→TEMP, Cast TEMP→UB1(fp32)
        CopyInBrc(coord, MUL1, TEMP, a_i_seg);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
        AscendC::Cast(buf_[UB1].template Get<float>(), buf_[TEMP].template Get<T>(),
                      AscendC::RoundMode::CAST_NONE, count);
        // S2b: Mul(UB3, UB0, UB1)
        AscendC::Mul(buf_[UB3].template Get<float>(), buf_[UB0].template Get<float>(),
                     buf_[UB1].template Get<float>(), count);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);

        // S3a+S3b 双 CopyInBrc: TEMP+UB4 分别搬入 IN2/MUL，避免 TEMP 竞争
        CopyInBrc(coord, IN2, TEMP, a_i_seg);
        CopyInBrc(coord, MUL, UB4, a_i_seg);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
        AscendC::Cast(buf_[UB0].template Get<float>(), buf_[TEMP].template Get<T>(),
                      AscendC::RoundMode::CAST_NONE, count);
        AscendC::Cast(buf_[UB1].template Get<float>(), buf_[UB4].template Get<T>(),
                      AscendC::RoundMode::CAST_NONE, count);
        // S3c: MulAddDst(UB3←UB1·UB0+UB3)
        CallMulAddVF(UB3, UB1, UB0, count);

        // S4a: CopyInBrc MUL3(fp16)→TEMP, Cast TEMP→UB4(fp32)
        CopyInBrc(coord, MUL3, TEMP, a_i_seg);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
        AscendC::Cast(buf_[UB4].template Get<float>(), buf_[TEMP].template Get<T>(),
                      AscendC::RoundMode::CAST_NONE, count);
        // S4b: Mul(UB4, UB2, UB4)
        AscendC::Mul(buf_[UB4].template Get<float>(), buf_[UB2].template Get<float>(),
                     buf_[UB4].template Get<float>(), count);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);

        // S5a+S5b 双 CopyInBrc: TEMP+UB1 分别搬入 IN1/MUL2，避免 TEMP 竞争
        CopyInBrc(coord, IN1, TEMP, a_i_seg);
        CopyInBrc(coord, MUL2, UB1, a_i_seg);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
        AscendC::Cast(buf_[UB0].template Get<float>(), buf_[TEMP].template Get<T>(),
                      AscendC::RoundMode::CAST_NONE, count);
        AscendC::Cast(buf_[UB2].template Get<float>(), buf_[UB1].template Get<T>(),
                      AscendC::RoundMode::CAST_NONE, count);
        // S5c: MulAddDst(UB4←UB0·UB2+UB4)
        CallMulAddVF(UB4, UB0, UB2, count);

        // S6: Sqrt(UB0, UB4)
        AscendC::Sqrt(buf_[UB0].template Get<float>(), buf_[UB4].template Get<float>(), count);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);

        // S7a: CopyInBrc ADD2(fp16)→TEMP, Cast TEMP→UB2(fp32)
        CopyInBrc(coord, ADD2, TEMP, a_i_seg);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
        AscendC::Cast(buf_[UB2].template Get<float>(), buf_[TEMP].template Get<T>(),
                      AscendC::RoundMode::CAST_NONE, count);
        // S7b: Add(UB1, UB0, UB2)
        AscendC::Add(buf_[UB1].template Get<float>(), buf_[UB0].template Get<float>(),
                     buf_[UB2].template Get<float>(), count);

        // S8a: Muls(UB3, UB3, 1.0)
        AscendC::Muls(buf_[UB3].template Get<float>(), buf_[UB3].template Get<float>(), static_cast<float>(1.0),
                      count);
        // S8b: Div(UB2, UB3, UB1)
        AscendC::Div(buf_[UB2].template Get<float>(), buf_[UB3].template Get<float>(),
                     buf_[UB1].template Get<float>(), count);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);

        // S9a: CopyInBrc IN4(fp16)→TEMP, Cast TEMP→UB0(fp32)
        CopyInBrc(coord, IN4, TEMP, a_i_seg);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
        AscendC::Cast(buf_[UB0].template Get<float>(), buf_[TEMP].template Get<T>(),
                      AscendC::RoundMode::CAST_NONE, count);
        // S9b: Mul(UB1, UB2, UB0)
        AscendC::Mul(buf_[UB1].template Get<float>(), buf_[UB2].template Get<float>(),
                     buf_[UB0].template Get<float>(), count);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);

        // S10a: CopyInBrc IN3(fp16)→TEMP, Cast TEMP→UB0(fp32)
        CopyInBrc(coord, IN3, TEMP, a_i_seg);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
        AscendC::Cast(buf_[UB0].template Get<float>(), buf_[TEMP].template Get<T>(),
                      AscendC::RoundMode::CAST_NONE, count);
        // S10b: Sub(UB2, UB0, UB1)
        AscendC::Sub(buf_[UB2].template Get<float>(), buf_[UB0].template Get<float>(),
                     buf_[UB1].template Get<float>(), count);

        // CopyOut: 3 路 fp32 结果各自 Cast 到不同临时 buffer，避免 TEMP 重用竞争
        // CopyOut0: Cast UB4(fp32)→UB0(fp16), CopyOut UB0
        AscendC::Cast(buf_[UB0].template Get<T>(), buf_[UB4].template Get<float>(),
                      AscendC::RoundMode::CAST_RINT, count);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(evVtoMTE3);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(evVtoMTE3);
        CopyOutOne(coord, OUT0, UB0, a_i_seg);
        // CopyOut1: Cast UB3(fp32)→UB1(fp16), CopyOut UB1
        AscendC::Cast(buf_[UB1].template Get<T>(), buf_[UB3].template Get<float>(),
                      AscendC::RoundMode::CAST_RINT, count);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(evVtoMTE3);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(evVtoMTE3);
        CopyOutOne(coord, OUT1, UB1, a_i_seg);
        // CopyOut2: Cast UB2(fp32)→TEMP(fp16), CopyOut TEMP
        AscendC::Cast(buf_[TEMP].template Get<T>(), buf_[UB2].template Get<float>(),
                      AscendC::RoundMode::CAST_RINT, count);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(evVtoMTE3);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(evVtoMTE3);
        CopyOutOne(coord, OUT2, TEMP, a_i_seg);
    }

    __aicore__ inline void CallMulAddVF(int dstSlot, int src0Slot, int src1Slot, int64_t count)
    {
        uint16_t repeatTimes = AscendC::CeilDivision(count, VL);
        __ubuf__ float* dstAddr = (__ubuf__ float*)buf_[dstSlot].template Get<float>().GetPhyAddr();
        __ubuf__ float* src0Addr = (__ubuf__ float*)buf_[src0Slot].template Get<float>().GetPhyAddr();
        __ubuf__ float* src1Addr = (__ubuf__ float*)buf_[src1Slot].template Get<float>().GetPhyAddr();
        asc_vf_call<MulAddVF<float>>(dstAddr, src0Addr, src1Addr, (uint32_t)count, VL, repeatTimes);
    }

    __aicore__ inline void CopyInBrc(const int64_t* coord, int inputIdx, int slot, int64_t a_i_seg)
    {
        int64_t k = td_->split.axis;
        int64_t off = CalcInputOffset(coord, td_->input_strides[inputIdx], RANK);
        const int64_t* dstShape = td_->max_bro_shape;

        auto params = nddmaParams_[inputIdx];
        int64_t k_nd = RANK - 1 - k;
        int64_t inner = 1;
        for (int64_t nd = 0; nd < ND; nd++) {
            if (nd == k_nd)
                params.loopInfo.loopSize[nd] = a_i_seg;
            params.loopInfo.loopDstStride[nd] = inner;
            inner *= params.loopInfo.loopSize[nd];
        }

        static constexpr AscendC::NdDmaConfig cfg = {false, AscendC::NdDmaConfig::unsetPad,
                                                     AscendC::NdDmaConfig::unsetPad, false};

        if constexpr (RANK <= 5) {
            AscendC::DataCopy<T, ND, cfg>(buf_[slot].template Get<T>(), gmIn_[inputIdx][off], params);
        } else {
            AscendC::LocalTensor<T> buf = buf_[slot].template Get<T>();
            int64_t elem_base = off;
            int64_t outer_iters = nddmaOuterIters_[inputIdx];
            if (a_i_seg != td_->split.a_i) {
                outer_iters = outer_iters / td_->split.a_i * a_i_seg;
            }
            for (int64_t oi = 0; oi < outer_iters; oi++) {
                int64_t elem_adj = 0, tmp = oi;
                for (int64_t d = RANK - nddma_dims_ - 1; d >= k; d--) {
                    int64_t sz = (d == k) ? a_i_seg : dstShape[d];
                    elem_adj += (tmp % sz) * td_->input_strides[inputIdx][d];
                    tmp /= sz;
                }
                AscendC::DataCopy<T, ND, cfg>(buf[oi * inner], gmIn_[inputIdx][elem_base + elem_adj], params);
            }
        }
    }

    __aicore__ inline void CopyOutOne(const int64_t* coord, int outputIdx, int slot, int64_t a_i_seg)
    {
        int64_t off = CalcOutputOffset(coord, td_->output_strides[outputIdx], RANK);
        int64_t cnt = CalcOutputTransferCount(td_->output_shapes[outputIdx], RANK, td_->split.axis, a_i_seg);
        AscendC::DataCopyExtParams extParams;
        extParams.blockCount = 1;
        extParams.blockLen = cnt * sizeof(T);
        extParams.srcStride = 0;
        extParams.dstStride = 0;
        AscendC::DataCopyPad(gmOut_[outputIdx][off], buf_[slot].template Get<T>(), extParams);
    }
};

// VF 函数: MulAddDst 包装
template <typename T>
__simd_vf__ inline void MulAddVF(__ubuf__ T* dstAddr, __ubuf__ T* src0Addr, __ubuf__ T* src1Addr, uint32_t count,
                                 uint32_t oneRepeatSize, uint16_t repeatTimes)
{
    AscendC::Reg::RegTensor<T> srcReg0, srcReg1, dstReg;
    AscendC::Reg::MaskReg mask;
    AscendC::Reg::AddrReg aReg;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        aReg = AscendC::Reg::CreateAddrReg<T>(i, oneRepeatSize);
        mask = AscendC::Reg::UpdateMask<T>(count);
        AscendC::Reg::LoadAlign(srcReg0, src0Addr, aReg);
        AscendC::Reg::LoadAlign(srcReg1, src1Addr, aReg);
        AscendC::Reg::LoadAlign(dstReg, dstAddr, aReg);
        AscendC::Reg::MulAddDst(dstReg, srcReg0, srcReg1, mask);
        AscendC::Reg::StoreAlign(dstAddr, dstReg, aReg, mask);
    }
}
