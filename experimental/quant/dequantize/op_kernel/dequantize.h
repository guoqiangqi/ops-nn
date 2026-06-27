/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */

#pragma once
#include "kernel_operator.h"
#include "dequantize_tiling_data.h"
#include "dequantize_tiling_key.h"

__aicore__ inline void DqGetCoreRange(int64_t core_id, int64_t tiles_main, int64_t cores_tail,
    int64_t& start, int64_t& end)
{
    if (core_id < cores_tail) {
        start = core_id * (tiles_main + 1);
        end = start + tiles_main + 1;
    } else {
        start = cores_tail * (tiles_main + 1) + (core_id - cores_tail) * tiles_main;
        end = start + tiles_main;
    }
}

__aicore__ inline int64_t DqGetUBSplitRange(
    int64_t a_o_off, int64_t a_o, int64_t a_i, int64_t a_i_tail)
{
    return (a_o_off == a_o - 1) ? a_i_tail : a_i;
}

__aicore__ inline bool DqFlatToEffectiveCoord(int64_t flat, const int64_t* max_bro_shape,
    int64_t rank, int64_t split_axis, int64_t a_i, int64_t a_o, int64_t* eff_coord)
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

__aicore__ inline int64_t DqCalcInputOffset(
    const int64_t* eff_coord, const int64_t* strides, int64_t rank)
{
    int64_t offset = 0;
    for (int64_t d = 0; d < rank; d++)
        offset += eff_coord[d] * strides[d];
    return offset;
}

__aicore__ inline int64_t DqCalcOutputOffset(
    const int64_t* eff_coord, const int64_t* strides, int64_t rank)
{
    int64_t offset = 0;
    for (int64_t d = 0; d < rank; d++)
        offset += eff_coord[d] * strides[d];
    return offset;
}

__aicore__ inline int64_t DqCalcOutputTransferCount(
    const int64_t* normal_shape, int64_t rank, int64_t split_axis, int64_t a_i_seg)
{
    int64_t split_elems = (normal_shape[split_axis] == 1) ? 1 : a_i_seg;
    int64_t inner_elems = 1;
    for (int64_t d = split_axis + 1; d < rank; d++)
        inner_elems *= normal_shape[d];
    return split_elems * inner_elems;
}

template <typename T>
__simd_vf__ inline void DequantBaseVF(
    __ubuf__ T* dstAddr,
    __ubuf__ T* srcFloatAddr,
    __ubuf__ T* srcMinAddr,
    __ubuf__ T* srcDiffAddr,
    uint32_t count,
    uint32_t oneRepeatSize,
    uint16_t repeatTimes,
    float inv_const,
    float offset_val)
{
    AscendC::Reg::RegTensor<T> regFloat, regMin, regDiff, regTmp;
    AscendC::Reg::MaskReg mask;
    AscendC::Reg::AddrReg aReg;

    for (uint16_t i = 0; i < repeatTimes; ++i) {
        aReg = AscendC::Reg::CreateAddrReg<T>(i, oneRepeatSize);
        mask = AscendC::Reg::UpdateMask<T>(count);

        AscendC::Reg::LoadAlign(regFloat, srcFloatAddr, aReg);
        AscendC::Reg::LoadAlign(regMin, srcMinAddr, aReg);
        AscendC::Reg::LoadAlign(regDiff, srcDiffAddr, aReg);

        AscendC::Reg::Adds(regFloat, regFloat, offset_val, mask);
        AscendC::Reg::Muls(regTmp, regDiff, inv_const, mask);
        AscendC::Reg::Mul(regFloat, regFloat, regTmp, mask);
        AscendC::Reg::Add(regFloat, regFloat, regMin, mask);

        AscendC::Reg::StoreAlign(dstAddr, regFloat, aReg, mask);
    }
}

template <typename T>
__simd_vf__ inline void VF_OffsetA(
    __ubuf__ T* dstAddr,
    __ubuf__ T* srcMinAddr,
    __ubuf__ T* srcDiffAddr,
    uint32_t count,
    uint32_t oneRepeatSize,
    uint16_t repeatTimes,
    float neg_const)
{
    AscendC::Reg::RegTensor<T> regMin, regDiff, regNegRatio, regOne, regProduct;
    AscendC::Reg::MaskReg mask;
    AscendC::Reg::AddrReg aReg;

    for (uint16_t i = 0; i < repeatTimes; ++i) {
        aReg = AscendC::Reg::CreateAddrReg<T>(i, oneRepeatSize);
        mask = AscendC::Reg::UpdateMask<T>(count);

        AscendC::Reg::LoadAlign(regMin, srcMinAddr, aReg);
        AscendC::Reg::LoadAlign(regDiff, srcDiffAddr, aReg);

        AscendC::Reg::Muls(regNegRatio, regMin, neg_const, mask);
        AscendC::Reg::Neg(regNegRatio, regNegRatio, mask);

        AscendC::Reg::Muls(regOne, regDiff, 0.0f, mask);
        AscendC::Reg::Adds(regOne, regOne, 1.0f, mask);
        AscendC::Reg::Div(regOne, regOne, regDiff, mask);

        AscendC::Reg::Mul(regProduct, regNegRatio, regOne, mask);

        AscendC::Reg::Adds(regProduct, regProduct, 0.5f, mask);
        AscendC::Reg::Adds(regProduct, regProduct, 8388608.0f, mask);
        AscendC::Reg::Adds(regProduct, regProduct, -8388608.0f, mask);

        AscendC::Reg::StoreAlign(dstAddr, regProduct, aReg, mask);
    }
}

template <typename T>
__simd_vf__ inline void VF_OffsetB(
    __ubuf__ T* dstAddr,
    __ubuf__ T* srcMinAddr,
    __ubuf__ T* srcDiffAddr,
    __ubuf__ T* srcRoundAddr,
    uint32_t count,
    uint32_t oneRepeatSize,
    uint16_t repeatTimes,
    float inv_const)
{
    AscendC::Reg::RegTensor<T> regMin, regDiff, regRound, regBase;
    AscendC::Reg::MaskReg mask;
    AscendC::Reg::AddrReg aReg;

    for (uint16_t i = 0; i < repeatTimes; ++i) {
        aReg = AscendC::Reg::CreateAddrReg<T>(i, oneRepeatSize);
        mask = AscendC::Reg::UpdateMask<T>(count);

        AscendC::Reg::LoadAlign(regMin, srcMinAddr, aReg);
        AscendC::Reg::LoadAlign(regDiff, srcDiffAddr, aReg);
        AscendC::Reg::LoadAlign(regRound, srcRoundAddr, aReg);
        AscendC::Reg::LoadAlign(regBase, dstAddr, aReg);

        AscendC::Reg::Muls(regDiff, regDiff, inv_const, mask);
        AscendC::Reg::Mul(regRound, regRound, regDiff, mask);
        AscendC::Reg::Add(regRound, regRound, regMin, mask);
        AscendC::Reg::Sub(regBase, regBase, regRound, mask);

        AscendC::Reg::StoreAlign(dstAddr, regBase, aReg, mask);
    }
}

template <typename T>
__simd_vf__ inline void ScaledVF(
    __ubuf__ T* dstAddr,
    __ubuf__ T* srcFloatAddr,
    __ubuf__ T* srcMaxAddr,
    uint32_t count,
    uint32_t oneRepeatSize,
    uint16_t repeatTimes,
    float scale_inv_const)
{
    AscendC::Reg::RegTensor<T> regFloat, regMax;
    AscendC::Reg::MaskReg mask;
    AscendC::Reg::AddrReg aReg;

    for (uint16_t i = 0; i < repeatTimes; ++i) {
        aReg = AscendC::Reg::CreateAddrReg<T>(i, oneRepeatSize);
        mask = AscendC::Reg::UpdateMask<T>(count);

        AscendC::Reg::LoadAlign(regFloat, srcFloatAddr, aReg);
        AscendC::Reg::LoadAlign(regMax, srcMaxAddr, aReg);

        AscendC::Reg::Muls(regMax, regMax, scale_inv_const, mask);
        AscendC::Reg::Mul(regFloat, regFloat, regMax, mask);

        AscendC::Reg::StoreAlign(dstAddr, regFloat, aReg, mask);
    }
}

template <typename T, int64_t RANK>
class DequantizeKernel {
    static constexpr int64_t ND = (RANK <= 5) ? RANK : 5;
    static constexpr uint32_t VL = AscendC::GetVecLen() / sizeof(float);

    AscendC::TPipe pipe_;
    const DequantizeTilingData<RANK>* td_;
    AscendC::GlobalTensor<T> gmIn_x_;
    AscendC::GlobalTensor<float> gmIn_range_[2];
    AscendC::GlobalTensor<float> gmOut_[kMaxOutputSlots];
    static constexpr int kB5 = (sizeof(T) == 4) ? 0 : 3;
    AscendC::TBuf<AscendC::TPosition::VECCALC> buf_[kPhysNodes];
    AscendC::MultiCopyParams<T, ND> nddmaParams_x_;
    AscendC::MultiCopyParams<float, ND> nddmaParams_range_;
    int64_t nddmaOuterIters_x_;
    int64_t nddmaOuterIters_range_;
    int64_t nddma_dims_;

public:
    __aicore__ inline void Init(GM_ADDR inputs[kMaxInputSlots], GM_ADDR outputs[kMaxOutputSlots],
                                const DequantizeTilingData<RANK>* td);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyInBrc(const int64_t* coord, int inputSlot, int bufSlot, int64_t a_i_seg);
    __aicore__ inline void CopyOutOne(const int64_t* coord, int outputIdx, int bufSlot, int64_t a_i_seg);
};

template <typename T, int64_t RANK>
__aicore__ inline void DequantizeKernel<T, RANK>::Init(
    GM_ADDR inputs[kMaxInputSlots], GM_ADDR outputs[kMaxOutputSlots],
    const DequantizeTilingData<RANK>* td)
{
    td_ = td;

    gmIn_x_.SetGlobalBuffer((__gm__ T*)inputs[0]);
    gmIn_range_[0].SetGlobalBuffer((__gm__ float*)inputs[1]);
    gmIn_range_[1].SetGlobalBuffer((__gm__ float*)inputs[2]);
    for (int i = 0; i < kMaxOutputSlots; i++)
        gmOut_[i].SetGlobalBuffer((__gm__ float*)outputs[i]);

    for (int i = 0; i < td_->actual_p; i++)
        pipe_.InitBuffer(buf_[i], td_->per_buf_bytes);

    const int64_t* dstShape = td_->max_bro_shape;
    int64_t k = td_->split.axis;
    nddma_dims_ = (RANK - k <= ND) ? (RANK - k) : ND;

    {
        int64_t inner = 1;
        int64_t nd = 0;
        for (int64_t d = RANK - 1; d >= k && nd < ND; d--) {
            nddmaParams_x_.loopInfo.loopSize[nd]      = (d == k) ? 0 : dstShape[d];
            nddmaParams_x_.loopInfo.loopSrcStride[nd]  = td_->input_strides[0][d];
            nddmaParams_x_.loopInfo.loopDstStride[nd]  = inner;
            nddmaParams_x_.loopInfo.loopLpSize[nd]     = 0;
            nddmaParams_x_.loopInfo.loopRpSize[nd]     = 0;
            inner *= (d == k) ? td_->split.a_i : dstShape[d];
            nd++;
        }
        for (; nd < ND; nd++) {
            nddmaParams_x_.loopInfo.loopSize[nd]      = 1;
            nddmaParams_x_.loopInfo.loopSrcStride[nd]  = 0;
            nddmaParams_x_.loopInfo.loopDstStride[nd]  = inner;
            nddmaParams_x_.loopInfo.loopLpSize[nd]     = 0;
            nddmaParams_x_.loopInfo.loopRpSize[nd]     = 0;
        }
        nddmaOuterIters_x_ = 1;
        for (int64_t d = k; d < RANK - nddma_dims_; d++)
            nddmaOuterIters_x_ *= (d == k) ? td_->split.a_i : dstShape[d];
    }

    {
        int64_t range_slot = (td_->mode == 2) ? 2 : 1;
        int64_t inner = 1;
        int64_t nd = 0;
        for (int64_t d = RANK - 1; d >= k && nd < ND; d--) {
            nddmaParams_range_.loopInfo.loopSize[nd]      = (d == k) ? 0 : dstShape[d];
            nddmaParams_range_.loopInfo.loopSrcStride[nd]  = td_->input_strides[range_slot][d];
            nddmaParams_range_.loopInfo.loopDstStride[nd]  = inner;
            nddmaParams_range_.loopInfo.loopLpSize[nd]     = 0;
            nddmaParams_range_.loopInfo.loopRpSize[nd]     = 0;
            inner *= (d == k) ? td_->split.a_i : dstShape[d];
            nd++;
        }
        for (; nd < ND; nd++) {
            nddmaParams_range_.loopInfo.loopSize[nd]      = 1;
            nddmaParams_range_.loopInfo.loopSrcStride[nd]  = 0;
            nddmaParams_range_.loopInfo.loopDstStride[nd]  = inner;
            nddmaParams_range_.loopInfo.loopLpSize[nd]     = 0;
            nddmaParams_range_.loopInfo.loopRpSize[nd]     = 0;
        }
        nddmaOuterIters_range_ = 1;
        for (int64_t d = k; d < RANK - nddma_dims_; d++) {
            int64_t range_slot2 = (td_->mode == 2) ? 2 : 1;
            nddmaOuterIters_range_ *= (d == k) ? td_->split.a_i : dstShape[d];
        }
    }
}

template <typename T, int64_t RANK>
__aicore__ inline void DequantizeKernel<T, RANK>::Process()
{
    int32_t evMTE2toV    = static_cast<int32_t>(
        GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_V));
    int32_t evVtoMTE3    = static_cast<int32_t>(
        GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE3));
    int32_t evMTE3toMTE2 = static_cast<int32_t>(
        GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE3_MTE2));

    int64_t start, end;
    DqGetCoreRange(AscendC::GetBlockIdx(), td_->multicore.tiles_main,
                   td_->multicore.cores_tail, start, end);

    constexpr int UB0 = 0, UB1 = 1, UB2 = 2, UB3 = 3, UB4 = 4;
    constexpr int IN_X = 0, IN_MIN = 1, IN_MAX = 2;
    constexpr int OUT_Y = 0;

    int64_t inner_count = 1;
    for (int64_t d = td_->split.axis + 1; d < RANK; d++)
        inner_count *= td_->max_bro_shape[d];

    float offset_val;
    float neg_const;
    if constexpr (sizeof(T) == 1) {
        if (td_->x_is_unsigned == 0) {
            offset_val = 128.0f;
        } else {
            offset_val = 0.0f;
        }
        neg_const = 255.0f;
    } else {
        offset_val = 2147483648.0f;
        neg_const = 0.0f;
    }
    float inv_const = td_->scale_inv_const;

    constexpr int IN_FLOAT = (sizeof(T) == 4) ? UB3 : UB0;

    constexpr uint32_t oneRepeatSize = AscendC::GetVecLen() / sizeof(float);

    int64_t coord[8] = {};
    for (int64_t flat = start; flat < end; flat++) {
        int64_t a_i_seg = DqGetUBSplitRange(flat % td_->split.a_o, td_->split.a_o,
                                             td_->split.a_i, td_->split.a_i_tail);
        int64_t count = a_i_seg * inner_count;
        DqFlatToEffectiveCoord(flat, td_->max_bro_shape, RANK,
                               td_->split.axis, td_->split.a_i, td_->split.a_o, coord);

        if (flat != start) AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(evMTE3toMTE2);

        CopyInBrc(coord, IN_X, UB0, a_i_seg);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);

        if constexpr (sizeof(T) == 4) {
            AscendC::Cast(buf_[UB3].template Get<float>(), buf_[UB0].template Get<T>(),
                         AscendC::RoundMode::CAST_RINT, count);
        } else {
            AscendC::Cast(buf_[UB3].template Get<half>(), buf_[UB0].template Get<T>(),
                         AscendC::RoundMode::CAST_NONE, count);
            AscendC::Cast(buf_[UB0].template Get<float>(), buf_[UB3].template Get<half>(),
                         AscendC::RoundMode::CAST_NONE, count);
        }
        AscendC::PipeBarrier<PIPE_ALL>();

        if (td_->mode == 2) {
            CopyInBrc(coord, IN_MAX, UB2, a_i_seg);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);

            __ubuf__ float* dstAddr = (__ubuf__ float*)buf_[kB5].template Get<float>().GetPhyAddr();
            __ubuf__ float* srcFloat = (__ubuf__ float*)buf_[IN_FLOAT].template Get<float>().GetPhyAddr();
            __ubuf__ float* srcMax = (__ubuf__ float*)buf_[UB2].template Get<float>().GetPhyAddr();
            uint16_t rep = AscendC::CeilDivision(count, oneRepeatSize);
            asc_vf_call<ScaledVF<float>>(dstAddr, srcFloat, srcMax,
                count, oneRepeatSize, rep, inv_const);

        } else {
            CopyInBrc(coord, IN_MIN, UB1, a_i_seg);
            CopyInBrc(coord, IN_MAX, UB2, a_i_seg);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);

            AscendC::Sub(buf_[UB2].template Get<float>(), buf_[UB2].template Get<float>(),
                        buf_[UB1].template Get<float>(), count);

            AscendC::Adds(buf_[UB2].template Get<float>(), buf_[UB2].template Get<float>(),
                         1e-20f, count);

            __ubuf__ float* dstAddr = (__ubuf__ float*)buf_[kB5].template Get<float>().GetPhyAddr();
            __ubuf__ float* srcFloat = (__ubuf__ float*)buf_[IN_FLOAT].template Get<float>().GetPhyAddr();
            __ubuf__ float* srcMin = (__ubuf__ float*)buf_[UB1].template Get<float>().GetPhyAddr();
            __ubuf__ float* srcDiff = (__ubuf__ float*)buf_[UB2].template Get<float>().GetPhyAddr();
            uint16_t rep = AscendC::CeilDivision(count, oneRepeatSize);
            asc_vf_call<DequantBaseVF<float>>(dstAddr, srcFloat, srcMin, srcDiff,
                count, oneRepeatSize, rep, inv_const, offset_val);

            if (td_->mode == 1 && sizeof(T) == 1) {
                __ubuf__ float* b4Addr = (__ubuf__ float*)buf_[UB4].template Get<float>().GetPhyAddr();
                asc_vf_call<VF_OffsetA<float>>(b4Addr, srcMin, srcDiff,
                    count, oneRepeatSize, rep, neg_const);

                AscendC::PipeBarrier<PIPE_ALL>();

                asc_vf_call<VF_OffsetB<float>>(dstAddr, srcMin, srcDiff, b4Addr,
                    count, oneRepeatSize, rep, inv_const);
            }
        }

        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(evVtoMTE3);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(evVtoMTE3);

        CopyOutOne(coord, OUT_Y, kB5, a_i_seg);

        if (flat != end - 1)
            AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(evMTE3toMTE2);
    }

    AscendC::PipeBarrier<PIPE_ALL>();
}

template <typename T, int64_t RANK>
__aicore__ inline void DequantizeKernel<T, RANK>::CopyInBrc(
    const int64_t* coord, int inputSlot, int bufSlot, int64_t a_i_seg)
{
    int64_t k = td_->split.axis;
    int64_t off = DqCalcInputOffset(coord, td_->input_strides[inputSlot], RANK);
    const int64_t* dstShape = td_->max_bro_shape;

    static constexpr AscendC::NdDmaConfig cfg = { false, AscendC::NdDmaConfig::unsetPad,
                                                   AscendC::NdDmaConfig::unsetPad, false };

    if (inputSlot == 0) {
        auto params = nddmaParams_x_;
        int64_t k_nd = RANK - 1 - k;
        int64_t inner = 1;
        for (int64_t nd = 0; nd < ND; nd++) {
            if (nd == k_nd) params.loopInfo.loopSize[nd] = a_i_seg;
            params.loopInfo.loopDstStride[nd] = inner;
            inner *= params.loopInfo.loopSize[nd];
        }

        if constexpr (RANK <= 5) {
            AscendC::DataCopy<T, ND, cfg>(
                buf_[bufSlot].template Get<T>(), gmIn_x_[off], params);
        } else {
            AscendC::LocalTensor<T> buf = buf_[bufSlot].template Get<T>();
            int64_t elem_base = off;
            for (int64_t oi = 0; oi < nddmaOuterIters_x_; oi++) {
                int64_t elem_adj = 0, tmp = oi;
                for (int64_t d = RANK - nddma_dims_ - 1; d >= k; d--) {
                    int64_t sz = (d == k) ? a_i_seg : dstShape[d];
                    elem_adj += (tmp % sz) * td_->input_strides[inputSlot][d];
                    tmp /= sz;
                }
                AscendC::DataCopy<T, ND, cfg>(
                    buf[oi * inner], gmIn_x_[elem_base + elem_adj], params);
            }
        }
    } else {
        int rangeIdx = inputSlot - 1;
        auto params = nddmaParams_range_;
        int64_t k_nd = RANK - 1 - k;
        int64_t inner = 1;
        for (int64_t nd = 0; nd < ND; nd++) {
            if (nd == k_nd) params.loopInfo.loopSize[nd] = a_i_seg;
            params.loopInfo.loopDstStride[nd] = inner;
            inner *= params.loopInfo.loopSize[nd];
        }

        if constexpr (RANK <= 5) {
            AscendC::DataCopy<float, ND, cfg>(
                buf_[bufSlot].template Get<float>(), gmIn_range_[rangeIdx][off], params);
        } else {
            AscendC::LocalTensor<float> buf = buf_[bufSlot].template Get<float>();
            int64_t elem_base = off;
            for (int64_t oi = 0; oi < nddmaOuterIters_range_; oi++) {
                int64_t elem_adj = 0, tmp = oi;
                for (int64_t d = RANK - nddma_dims_ - 1; d >= k; d--) {
                    int64_t sz = (d == k) ? a_i_seg : dstShape[d];
                    elem_adj += (tmp % sz) * td_->input_strides[inputSlot][d];
                    tmp /= sz;
                }
                AscendC::DataCopy<float, ND, cfg>(
                    buf[oi * inner], gmIn_range_[rangeIdx][elem_base + elem_adj], params);
            }
        }
    }
}

template <typename T, int64_t RANK>
__aicore__ inline void DequantizeKernel<T, RANK>::CopyOutOne(
    const int64_t* coord, int outputIdx, int bufSlot, int64_t a_i_seg)
{
    int64_t off = DqCalcOutputOffset(coord, td_->output_strides[outputIdx], RANK);
    int64_t cnt = DqCalcOutputTransferCount(td_->output_shapes[outputIdx], RANK,
                                             td_->split.axis, a_i_seg);
    AscendC::DataCopyExtParams extParams;
    extParams.blockCount = 1;
    extParams.blockLen   = cnt * sizeof(float);
    extParams.srcStride  = 0;
    extParams.dstStride  = 0;
    AscendC::DataCopyPad(gmOut_[outputIdx][off], buf_[bufSlot].template Get<float>(), extParams);
}
