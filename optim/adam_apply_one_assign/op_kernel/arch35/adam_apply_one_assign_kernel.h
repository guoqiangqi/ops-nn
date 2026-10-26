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
#include "reg_compute/kernel_reg_compute_intf.h"
#include "adam_rsqrt_table.h"

// Operator-private correction for normal finite operands with exponent delta
// <= -126. The SDK divides normalized mantissas before restoring the exponent;
// that two-rounding composition can misround a subnormal quotient.
namespace AdamTinyDivision {

// No scalar UB access: numerator/denominator are read-only, and only quotient
// lanes in the exact domain are written. Existing SDK bits survive elsewhere.
__simd_vf__ inline void CorrectNormalTinyQuotients(
    __ubuf__ uint32_t* quotient, __ubuf__ uint32_t* numerator,
    __ubuf__ uint32_t* denominator, uint32_t count)
{
    namespace R = AscendC::Reg;
    // Order the preceding SDK stores, our UB reads and WAW quotient stores.
    R::LocalMemBar<R::MemType::VEC_ALL, R::MemType::VEC_ALL>();

    constexpr uint32_t kLanes = AscendC::GetVecLen() / sizeof(uint32_t);
    uint32_t remaining = count;
    const uint32_t repeats = (count + kLanes - 1) / kLanes;
    for (uint32_t packet = 0; packet < repeats; ++packet) {
        R::MaskReg active = R::UpdateMask<uint32_t>(remaining);
        R::MaskReg domain, longDomain, step, test, ge, roundUp;
        R::RegTensor<uint32_t> a, b, ma, mb, ea, eb, constant, sign;
        R::RegTensor<uint32_t> q, r, q2, r2, nextQ, nextR, scratch;
        R::RegTensor<int32_t> shift;
        const uint32_t offset = packet * kLanes;
        // Masked contiguous block loads also cover a short final packet.
        R::LoadAlign<uint32_t, R::DataCopyMode::DATA_BLOCK_COPY>(a, numerator + offset, 1u, active);
        R::LoadAlign<uint32_t, R::DataCopyMode::DATA_BLOCK_COPY>(b, denominator + offset, 1u, active);

        R::Duplicate(constant, 0x7f800000u, active);
        R::And(ea, a, constant, active);
        R::And(eb, b, constant, active);
        R::ShiftRights(ea, ea, int16_t(23), active);
        R::ShiftRights(eb, eb, int16_t(23), active);
        R::Compares<uint32_t, AscendC::CMPMODE::GE>(domain, ea, 1u, active);
        R::Compares<uint32_t, AscendC::CMPMODE::LE>(test, ea, 254u, active);
        R::And(domain, domain, test, active);
        R::Compares<uint32_t, AscendC::CMPMODE::GE>(test, eb, 1u, active);
        R::And(domain, domain, test, active);
        R::Compares<uint32_t, AscendC::CMPMODE::LE>(test, eb, 254u, active);
        R::And(domain, domain, test, active);
        R::Sub(shift, (R::RegTensor<int32_t>&)ea, (R::RegTensor<int32_t>&)eb, active);
        R::Compares<int32_t, AscendC::CMPMODE::LE>(test, shift, -126, active);
        R::And(domain, domain, test, active);
        R::Adds(shift, shift, 149, active); // s = Ea - Eb + 149 <= 23 in domain.
        R::Compares<int32_t, AscendC::CMPMODE::GE>(longDomain, shift, 0, domain);

        R::Duplicate(constant, 0x007fffffu, active);
        R::And(ma, a, constant, active);
        R::And(mb, b, constant, active);
        R::Duplicate(constant, 0x00800000u, active);
        R::Or(ma, ma, constant, active);
        R::Or(mb, mb, constant, active);

        // For s>=0, maintain Ma*2^j = q*Mb+r, 0<=r<Mb after j steps.
        // Ma,Mb have 24 bits; 2*r fits 25 bits and q fits 24 bits.
        R::Duplicate(q, 0u, active);
        R::Duplicate(constant, 1u, active);
        R::Compare<uint32_t, AscendC::CMPMODE::GE>(ge, ma, mb, longDomain);
        R::Select(q, constant, q, ge);
        R::Sub(scratch, ma, mb, active);
        R::Select(r, scratch, ma, ge);
        for (int32_t j = 0; j < 23; ++j) {
            R::Compares<int32_t, AscendC::CMPMODE::GT>(step, shift, j, longDomain);
            // Calculate candidates under active, then select under step. A
            // completed lane must retain its q/r despite ZEROING arithmetic.
            R::ShiftLefts(r2, r, int16_t(1), active);
            R::ShiftLefts(q2, q, int16_t(1), active);
            R::Compare<uint32_t, AscendC::CMPMODE::GE>(ge, r2, mb, step);
            R::Sub(nextR, r2, mb, active);
            R::Select(nextR, nextR, r2, ge);
            R::Adds(nextQ, q2, 1u, active);
            R::Select(nextQ, nextQ, q2, ge);
            R::Select(r, nextR, r, step);
            R::Select(q, nextQ, q, step);
        }

        // Exact round-to-nearest, ties-to-even from the integer remainder.
        R::ShiftLefts(r2, r, int16_t(1), active);
        R::Compare<uint32_t, AscendC::CMPMODE::GT>(roundUp, r2, mb, longDomain);
        R::Compare<uint32_t, AscendC::CMPMODE::EQ>(test, r2, mb, longDomain);
        R::And(scratch, q, constant, active); // q parity; constant is still 1.
        R::Compares<uint32_t, AscendC::CMPMODE::NE>(ge, scratch, 0u, test);
        R::Or(roundUp, roundUp, ge, active);
        R::Adds(nextQ, q, 1u, active);
        R::Select(q, nextQ, q, roundUp);

        // s=-1: quotient units are Ma/(2*Mb). At Ma==Mb the tie rounds
        // to even zero; s<-1 is strictly below half a minimum subnormal.
        R::Compares<int32_t, AscendC::CMPMODE::EQ>(step, shift, -1, domain);
        R::Compare<uint32_t, AscendC::CMPMODE::GT>(ge, ma, mb, step);
        R::Select(q, constant, q, ge);

        // For s<=23, 0<=q<=0x00ffffff. These unsigned bits encode the
        // subnormal range and the complete first normal binade exactly.
        R::Xor(sign, a, b, active);
        R::Duplicate(constant, 0x80000000u, active);
        R::And(sign, sign, constant, active);
        R::Or(q, q, sign, active);
        R::StoreAlign(quotient + offset, q, domain);
    }
    // The next SDK Mul reads the quotient from UB. No scalar UB accesses or
    // V_S/S_V events are introduced; MTE events remain the original ones.
    R::LocalMemBar<R::MemType::VEC_ALL, R::MemType::VEC_ALL>();
}

} // namespace AdamTinyDivision

namespace AdamSqrtResidual {
constexpr AscendC::DivConfig kHalfDiv = {AscendC::DivAlgo::PRECISION_0ULP_FTZ_FALSE};

// Safe normal domain: 2^-102 <= v < 2^127. A nonzero rounded v-g*g
// is at least 2^-126 here; square, half inverse and correction are normal.
// Domain boundaries follow FP32 exponent/spacing limits, not observed cases.
// Preserve the original SDK root bit-for-bit outside this domain.
__simd_vf__ inline void SelectInSafeDomain(__ubuf__ uint32_t* root, __ubuf__ uint32_t* value,
                                         __ubuf__ uint32_t* candidate, uint32_t count)
{
    namespace R = AscendC::Reg;
    R::LocalMemBar<R::MemType::VEC_ALL, R::MemType::VEC_ALL>();
    constexpr uint32_t lanes = AscendC::GetVecLen() / sizeof(uint32_t);
    uint32_t remaining = count;
    for (uint32_t packet = 0; packet < (count + lanes - 1) / lanes; ++packet) {
        R::MaskReg active = R::UpdateMask<uint32_t>(remaining);
        R::MaskReg domain, upper;
        R::RegTensor<uint32_t> x, corrected;
        const uint32_t offset = packet * lanes;
        R::LoadAlign<uint32_t, R::DataCopyMode::DATA_BLOCK_COPY>(x, value + offset, 1u, active);
        R::Compares<uint32_t, AscendC::CMPMODE::GE>(domain, x, 0x0c800000u, active);
        R::Compares<uint32_t, AscendC::CMPMODE::LT>(upper, x, 0x7f000000u, active);
        R::And(domain, domain, upper, active);
        R::LoadAlign<uint32_t, R::DataCopyMode::DATA_BLOCK_COPY>(corrected, candidate + offset, 1u, active);
        R::StoreAlign(root + offset, corrected, domain);
    }
    R::LocalMemBar<R::MemType::VEC_ALL, R::MemType::VEC_ALL>();
}

__aicore__ inline void Correct(const AscendC::LocalTensor<float>& root,
                              const AscendC::LocalTensor<float>& value,
                              const AscendC::LocalTensor<float>& residual,
                              const AscendC::LocalTensor<float>& halfInverse, uint32_t count)
{
    // Each high-level operation materialises a separate FP32 result in existing UB.
    // This tests the final nonfused residual mechanism of the static EXHA sequence,
    // with the existing 0-ULP SDK root as seed. It does not reproduce RSQRTPS.
    AscendC::Mul(residual, root, root, count);
    AscendC::Sub(residual, value, residual, count);
    AscendC::Duplicate(halfInverse, 0.5f, count);
    AscendC::Div<float, kHalfDiv>(halfInverse, halfInverse, root, count);
    AscendC::Mul(residual, residual, halfInverse, count);
    AscendC::Add(residual, root, residual, count);
    // Out-of-domain scratch results may be nonfinite; no such lane overwrites root.
    // The v and m slabs are read-only here; no extra UB allocation or ABI change.
    SelectInSafeDomain((__ubuf__ uint32_t*)root.GetPhyAddr(),
                       (__ubuf__ uint32_t*)value.GetPhyAddr(),
                       (__ubuf__ uint32_t*)residual.GetPhyAddr(), count);
}
} // namespace AdamSqrtResidual

// Required real primitive calibration outputs. No default table or fake seed.

namespace AdamSqrtExha {
// Conditional compatibility with the saved EXHA fast leaf, not proof that the
// frozen full-shape Golden dynamically selected that leaf. Preserve v8r2 on
// every lane outside the range where all explicit arithmetic stays normal.
__simd_vf__ inline void ReplaceInDomain(__ubuf__ uint32_t* root,
                                      __ubuf__ uint32_t* value,
                                      __ubuf__ uint32_t* table, uint32_t count)
{
    namespace R=AscendC::Reg;
    R::LocalMemBar<R::MemType::VEC_ALL,R::MemType::VEC_ALL>();
    constexpr uint32_t lanes=AscendC::GetVecLen()/sizeof(uint32_t);
    uint32_t remaining=count;
    for (uint32_t packet=0;packet<(count+lanes-1)/lanes;++packet) {
        const uint32_t offset=packet*lanes;
        R::MaskReg active=R::UpdateMask<uint32_t>(remaining), domain, test;
        R::RegTensor<uint32_t> bits, mask, mantissa, exponent, parity, normalized;
        R::RegTensor<uint32_t> lo,hi,mid,index,threshold,nextHi,seedBits,one;
        R::RegTensor<int32_t> scale;
        R::RegTensor<float> x,r,half,g0,h0,product,error,gDelta,hDelta,g1,h1,square,residual,delta,candidate;
        R::LoadAlign<uint32_t,R::DataCopyMode::DATA_BLOCK_COPY>(bits,value+offset,1u,active);
        R::Compares<uint32_t,AscendC::CMPMODE::GE>(domain,bits,0x0c800000u,active);
        R::Compares<uint32_t,AscendC::CMPMODE::LT>(test,bits,0x7f000000u,active);
        R::And(domain,domain,test,active);
        R::Duplicate(mask,0x007fffffu,active);
        R::And(mantissa,bits,mask,active);
        R::ShiftRights(exponent,bits,int16_t(23),active);
        R::Duplicate(mask,0xffu,active);
        R::And(exponent,exponent,mask,active);
        R::Duplicate(one,1u,active);
        R::Xor(parity,exponent,one,active);
        R::And(parity,parity,one,active); // (unbiased exponent) modulo 2.
        R::Adds(normalized,parity,127u,active);
        R::ShiftLefts(normalized,normalized,int16_t(23),active);
        R::Or(normalized,normalized,mantissa,active);
        R::Duplicate(lo,0u,active);
        R::Duplicate(hi,AdamRsqrtTable::kRunCount-1u,active);
        for (uint32_t step=0;step<AdamRsqrtTable::kSearchSteps;++step) {
            R::Add(mid,lo,hi,active);
            R::Adds(mid,mid,1u,active);
            R::ShiftRights(mid,mid,int16_t(1),active);
            // Gather's typed vgather2 uses uint32 element indices, as in the
            // repository's arch35 im2col implementation. Runs are interleaved.
            R::ShiftLefts(index,mid,int16_t(1),active);
            R::Gather(threshold,table,index,active);
            R::Compare<uint32_t,AscendC::CMPMODE::GE>(test,normalized,threshold,active);
            R::Select(lo,mid,lo,test);
            R::Adds(nextHi,mid,uint32_t(-1),active);
            R::Select(hi,hi,nextHi,test);
        }
        R::ShiftLefts(index,lo,int16_t(1),active);
        R::Adds(index,index,1u,active);
        R::Gather(seedBits,table,index,active);
        R::Adds(scale,(R::RegTensor<int32_t>&)exponent,-127,active);
        R::Sub(scale,scale,(R::RegTensor<int32_t>&)parity,active);
        R::ShiftRights(scale,scale,int16_t(1),active);
        R::ShiftLefts(scale,scale,int16_t(23),active);
        R::Sub(seedBits,seedBits,(R::RegTensor<uint32_t>&)scale,active);
        R::Move(r,(R::RegTensor<float>&)seedBits);
        R::Move(x,(R::RegTensor<float>&)bits);
        R::Duplicate(half,0.5f,active);
        // Exact saved EXHA ordering: b965766..b965880. Each Mul/Add/Sub is
        // deliberately a separate FP32 operation; none is an FMA substitute.
        R::Mul(g0,x,r,active);
        R::Mul(h0,half,r,active);
        R::Mul(product,g0,h0,active);
        R::Sub(error,half,product,active);
        R::Mul(gDelta,g0,error,active);
        R::Add(g1,g0,gDelta,active);
        R::Mul(hDelta,h0,error,active);
        R::Add(h1,h0,hDelta,active);
        R::Mul(square,g1,g1,active);
        R::Sub(residual,x,square,active);
        R::Mul(delta,residual,h1,active);
        R::Add(candidate,g1,delta,active);
        R::StoreAlign(root+offset,(R::RegTensor<uint32_t>&)candidate,domain);
    }
    R::LocalMemBar<R::MemType::VEC_ALL,R::MemType::VEC_ALL>();
}
} // namespace AdamSqrtExha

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
    return offset; // 元素个数，gmIn_[] 的 index
}

__aicore__ inline int64_t CalcOutputOffset(const int64_t* eff_coord, const int64_t* strides, int64_t rank)
{
    int64_t offset = 0;
    for (int64_t d = 0; d < rank; d++)
        offset += eff_coord[d] * strides[d];
    return offset; // 元素个数，gmOut_[] 的 index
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

// Request gradual underflow and the SDK's 0-ULP paths only for the p-update tail.
// Arithmetic intermediates remain FP32; public tensor dtypes are unchanged.
namespace AdamTailPrecision {
constexpr AscendC::SqrtConfig kSqrt = {AscendC::SqrtAlgo::PRECISION_0ULP_FTZ_FALSE};
constexpr AscendC::DivConfig kDiv = {AscendC::DivAlgo::PRECISION_0ULP_FTZ_FALSE};
}

template <typename T, int64_t RANK>
class AdamKernel {
    static constexpr int64_t ND = (RANK <= 5) ? RANK : 5;
    // GM keeps the public dtype; every arithmetic intermediate is FP32.
    static constexpr bool kPromote = sizeof(T) == sizeof(half);

    AscendC::TPipe pipe_;
    const AdamTilingData<RANK>* td_;
    AscendC::GlobalTensor<T> gmIn_[kMaxInputSlots];
    AscendC::GlobalTensor<T> gmOut_[kMaxOutputSlots];
    AscendC::TBuf<AscendC::TPosition::VECCALC> buf_[kPhysNodes];
    // Separate storage dtype prevents overlapping half/float Cast views.
    AscendC::TBuf<AscendC::TPosition::VECCALC> transferBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> exhaTable_;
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
        if constexpr (kPromote)
            pipe_.InitBuffer(transferBuf_, td_->per_buf_bytes);
        {
            pipe_.InitBuffer(exhaTable_, AdamRsqrtTable::kTableBytes);
            AdamRsqrtTable::Initialize(exhaTable_.Get<uint32_t>());
            const int32_t tableReady = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::S_V));
            AscendC::SetFlag<AscendC::HardEvent::S_V>(tableReady);
            AscendC::WaitFlag<AscendC::HardEvent::S_V>(tableReady);
        }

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
            // outer loop 只覆盖 flat 层和 NDDMA 之间的 gap: d = k .. RANK-nddma_dims-1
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
        int32_t evMTE3toV = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE3_V));

        int64_t start, end;
        GetCoreRange(AscendC::GetBlockIdx(), td_->multicore.tiles_main, td_->multicore.cores_tail, start, end);

        constexpr int UB0 = 0, UB1 = 1, UB2 = 2, UB3 = 3, UB4 = 4;
        constexpr int IN0 = 0, IN1 = 1, IN2 = 2, IN3 = 3, IN4 = 4;
        constexpr int MUL = 5, MUL1 = 6, MUL2 = 7, MUL3 = 8, ADD2 = 9;
        constexpr int OUT0 = 0, OUT1 = 1, OUT2 = 2;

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

            // 上轮 CopyOut(MTE3) 结束 → 本轮 CopyIn(MTE2) 可以开始
            if (flat != start)
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(evMTE3toMTE2);

            // S1a: CopyInBrc IN0→UB0
            // 执行前: 持有=[]
            // 执行中: 持有=[UB0]                    ← MTE2 写 UB0
            // 执行后: 持有=[UB0]                    ← UB0 后续 S1b/S2b 会读, 保留
            CopyInBrc(coord, IN0, UB0, a_i_seg, evMTE2toV, evVtoMTE2);
            // RAW(UB0): MTE2→V
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
            // S1b: Mul(UB2, UB0, UB0)
            // 执行前: 持有=[UB0]
            // 执行中: 持有=[UB0, UB2]               ← V 读 UB0, 写 UB2
            // 执行后: 持有=[UB0, UB2]               ← UB0 后续 S2b 会读, UB2 后续 S4b 会读
            AscendC::Mul(buf_[UB2].Get<float>(), buf_[UB0].Get<float>(), buf_[UB0].Get<float>(), count);

            // S2a: CopyInBrc MUL1→UB1
            // 执行前: 持有=[UB0, UB2]
            // 执行中: 持有=[UB0, UB1, UB2]          ← MTE2 写 UB1
            // 执行后: 持有=[UB0, UB1, UB2]          ← UB1 后续 S2b 会读
            CopyInBrc(coord, MUL1, UB1, a_i_seg, evMTE2toV, evVtoMTE2);
            // RAW(UB1): MTE2→V
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
            // S2b: Mul(UB3, UB0, UB1)
            // 执行前: 持有=[UB0, UB1, UB2]
            // 执行中: 持有=[UB0, UB1, UB2, UB3]     ← V 读 UB0,UB1, 写 UB3
            // 执行后: 持有=[UB2, UB3]               ← UB0,UB1 无未来消费者, 消失
            AscendC::Mul(buf_[UB3].Get<float>(), buf_[UB0].Get<float>(), buf_[UB1].Get<float>(), count);
            // WAR: UB0,UB1 V 读毕 → S3a/b MTE2 可覆写
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);

            // S3a: CopyInBrc IN2→UB0
            // 执行前: 持有=[UB2, UB3]
            // 执行中: 持有=[UB0, UB2, UB3]          ← MTE2 写 UB0
            // 执行后: 持有=[UB0, UB2, UB3]
            CopyInBrc(coord, IN2, UB0, a_i_seg, evMTE2toV, evVtoMTE2);
            // S3b: CopyInBrc MUL→UB1
            // 执行前: 持有=[UB0, UB2, UB3]
            // 执行中: 持有=[UB0, UB1, UB2, UB3]     ← MTE2 写 UB1
            // 执行后: 持有=[UB0, UB1, UB2, UB3]
            CopyInBrc(coord, MUL, UB1, a_i_seg, evMTE2toV, evVtoMTE2);
            // RAW(UB0,UB1): MTE2→V
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
            // S3c: separate FP32 Mul then Add (UB3←UB1·UB0+UB3)
            // 执行前: 持有=[UB0, UB1, UB2, UB3]
            // 执行中: 持有=[UB0, UB1, UB2, UB3]     ← V 读 UB0,UB1,UB3, 写 UB3
            // 执行后: 持有=[UB2, UB3]               ← UB0,UB1 无未来消费者; UB3→output1
            // Materialize the product before Add, matching the separate reference ops.
            // UB0/UB1 have no later consumers, so no sixth FP32 slot is needed.
            AscendC::Mul(buf_[UB0].Get<float>(), buf_[UB1].Get<float>(), buf_[UB0].Get<float>(), count);
            AscendC::Add(buf_[UB3].Get<float>(), buf_[UB0].Get<float>(), buf_[UB3].Get<float>(), count);

            // S4a: CopyInBrc MUL3→UB4
            // 执行前: 持有=[UB2, UB3]
            // 执行中: 持有=[UB2, UB3, UB4]          ← MTE2 写 UB4
            // 执行后: 持有=[UB2, UB3, UB4]          ← UB4 后续 S4b 会读
            CopyInBrc(coord, MUL3, UB4, a_i_seg, evMTE2toV, evVtoMTE2);
            // RAW(UB4): MTE2→V
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
            // S4b: Mul(UB4, UB2, UB4)
            // 执行前: 持有=[UB2, UB3, UB4]
            // 执行中: 持有=[UB2, UB3, UB4]          ← V 读 UB2,UB4, 写 UB4 (in-place)
            // 执行后: 持有=[UB3, UB4]               ← UB2 无未来消费者, 消失; UB4→mul_3
            AscendC::Mul(buf_[UB4].Get<float>(), buf_[UB2].Get<float>(), buf_[UB4].Get<float>(), count);
            // WAR: UB2 V 读毕 → S5b MTE2 可覆写
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);

            // S5a: CopyInBrc IN1→UB0
            // 执行前: 持有=[UB3, UB4]
            // 执行中: 持有=[UB0, UB3, UB4]          ← MTE2 写 UB0
            // 执行后: 持有=[UB0, UB3, UB4]
            CopyInBrc(coord, IN1, UB0, a_i_seg, evMTE2toV, evVtoMTE2);
            // S5b: CopyInBrc MUL2→UB2
            // 执行前: 持有=[UB0, UB3, UB4]
            // 执行中: 持有=[UB0, UB2, UB3, UB4]     ← MTE2 写 UB2
            // 执行后: 持有=[UB0, UB2, UB3, UB4]
            CopyInBrc(coord, MUL2, UB2, a_i_seg, evMTE2toV, evVtoMTE2);
            // RAW(UB0,UB2): MTE2→V
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
            // S5c: separate FP32 Mul then Add (UB4←UB0·UB2+UB4)
            // 执行前: 持有=[UB0, UB2, UB3, UB4]
            // 执行中: 持有=[UB0, UB2, UB3, UB4]     ← V 读 UB0,UB2,UB4, 写 UB4
            // 执行后: 持有=[UB3, UB4]               ← UB0,UB2 无未来消费者; UB4→output0
            AscendC::Mul(buf_[UB0].Get<float>(), buf_[UB0].Get<float>(), buf_[UB2].Get<float>(), count);
            AscendC::Add(buf_[UB4].Get<float>(), buf_[UB0].Get<float>(), buf_[UB4].Get<float>(), count);
            // S5→S6 纯 V→V, 无跨流水线 hazard, 无需 V_MTE2

            // S6: Sqrt(UB0, UB4)
            // 执行前: 持有=[UB3, UB4]
            // 执行中: 持有=[UB0, UB3, UB4]          ← V 读 UB4, 写 UB0
            // 执行后: 持有=[UB0, UB3, UB4]          ← UB0=sqrt_result 后续 S7b 会读; UB4=output0 后续 CopyOut 会读
            AscendC::Sqrt<float, AdamTailPrecision::kSqrt>(buf_[UB0].Get<float>(), buf_[UB4].Get<float>(), count);
            // Both public dtypes use the same FP32 EXHA in-domain; preserve v8r2 elsewhere.
            AdamSqrtResidual::Correct(buf_[UB0].Get<float>(), buf_[UB4].Get<float>(),
                                       buf_[UB1].Get<float>(), buf_[UB2].Get<float>(), static_cast<uint32_t>(count));
            {
                AdamSqrtExha::ReplaceInDomain(
                    (__ubuf__ uint32_t*)buf_[UB0].Get<float>().GetPhyAddr(),
                    (__ubuf__ uint32_t*)buf_[UB4].Get<float>().GetPhyAddr(),
                    (__ubuf__ uint32_t*)exhaTable_.Get<uint32_t>().GetPhyAddr(),
                    static_cast<uint32_t>(count));
            }
            // WAR: UB2 V 读毕(S5c) → S7a MTE2 可覆写
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);

            // S7a: CopyInBrc ADD2→UB2
            // 执行前: 持有=[UB0, UB3, UB4]
            // 执行中: 持有=[UB0, UB2, UB3, UB4]     ← MTE2 写 UB2
            // 执行后: 持有=[UB0, UB2, UB3, UB4]
            CopyInBrc(coord, ADD2, UB2, a_i_seg, evMTE2toV, evVtoMTE2);
            // RAW(UB2): MTE2→V
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
            // S7b: Add(UB1, UB0, UB2)
            // 执行前: 持有=[UB0, UB2, UB3, UB4]
            // 执行中: 持有=[UB0, UB1, UB2, UB3, UB4] ← ★ 峰值 P=5
            // 执行后: 持有=[UB1, UB3, UB4]          ← UB0,UB2 无未来消费者; UB1=add_2 后续 S8b 会读
            AscendC::Add(buf_[UB1].Get<float>(), buf_[UB0].Get<float>(), buf_[UB2].Get<float>(), count);

            // S8a: Muls(UB3, UB3, 1.0)
            // 执行前: 持有=[UB1, UB3, UB4]
            // 执行中: 持有=[UB1, UB3, UB4]          ← V 读 UB3, 写 UB3 (in-place)
            // 执行后: 持有=[UB1, UB3, UB4]
            AscendC::Muls(buf_[UB3].Get<float>(), buf_[UB3].Get<float>(), 1.0f, count);
            // S8b: Div(UB2, UB3, UB1)
            // 执行前: 持有=[UB1, UB3, UB4]
            // 执行中: 持有=[UB1, UB2, UB3, UB4]     ← V 读 UB3,UB1, 写 UB2
            // 执行后: 持有=[UB2, UB3, UB4]          ← UB1 无未来消费者; UB2=truediv 后续 S9b 会读
            AscendC::Div<float, AdamTailPrecision::kDiv>(
                buf_[UB2].Get<float>(), buf_[UB3].Get<float>(), buf_[UB1].Get<float>(), count);
            AdamTinyDivision::CorrectNormalTinyQuotients(
                (__ubuf__ uint32_t*)buf_[UB2].Get<float>().GetPhyAddr(),
                (__ubuf__ uint32_t*)buf_[UB3].Get<float>().GetPhyAddr(),
                (__ubuf__ uint32_t*)buf_[UB1].Get<float>().GetPhyAddr(), static_cast<uint32_t>(count));
            // WAR: UB0 V 读毕(S7b) → S9a MTE2 可覆写
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);

            // S9a: CopyInBrc IN4→UB0
            // 执行前: 持有=[UB2, UB3, UB4]
            // 执行中: 持有=[UB0, UB2, UB3, UB4]     ← MTE2 写 UB0
            // 执行后: 持有=[UB0, UB2, UB3, UB4]
            CopyInBrc(coord, IN4, UB0, a_i_seg, evMTE2toV, evVtoMTE2);
            // RAW(UB0): MTE2→V
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
            // S9b: Mul(UB1, UB2, UB0)
            // 执行前: 持有=[UB0, UB2, UB3, UB4]
            // 执行中: 持有=[UB0, UB1, UB2, UB3, UB4] ← ★ 峰值 P=5
            // 执行后: 持有=[UB1, UB3, UB4]          ← UB0,UB2 无未来消费者; UB1=mul_4 后续 S10b 会读
            AscendC::Mul(buf_[UB1].Get<float>(), buf_[UB2].Get<float>(), buf_[UB0].Get<float>(), count);
            // WAR: UB0 V 读毕 → S10a MTE2 可覆写
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);

            // S10a: CopyInBrc IN3→UB0
            // 执行前: 持有=[UB1, UB3, UB4]
            // 执行中: 持有=[UB0, UB1, UB3, UB4]     ← MTE2 写 UB0
            // 执行后: 持有=[UB0, UB1, UB3, UB4]
            CopyInBrc(coord, IN3, UB0, a_i_seg, evMTE2toV, evVtoMTE2);
            // RAW(UB0): MTE2→V
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
            // S10b: Sub(UB2, UB0, UB1)
            // 执行前: 持有=[UB0, UB1, UB3, UB4]
            // 执行中: 持有=[UB0, UB1, UB2, UB3, UB4] ← ★ 峰值 P=5
            // 执行后: 持有=[UB2, UB3, UB4]          ← UB0,UB1 无未来消费者; UB2=output2
            AscendC::Sub(buf_[UB2].Get<float>(), buf_[UB0].Get<float>(), buf_[UB1].Get<float>(), count);

            // WAR: V 写毕(UB2,UB3,UB4) → MTE3 可读
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(evVtoMTE3);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(evVtoMTE3);

            // CopyOut: MTE3 读 UB4,UB3,UB2 → GM
            // CopyOut0(UB4): 执行后持有=[UB2,UB3] → CopyOut1(UB3): 执行后持有=[UB2] → CopyOut2(UB2): 执行后持有=[]
            CopyOutOne(coord, OUT0, UB4, a_i_seg, evVtoMTE3, evMTE3toV);
            CopyOutOne(coord, OUT1, UB3, a_i_seg, evVtoMTE3, evMTE3toV);
            CopyOutOne(coord, OUT2, UB2, a_i_seg, evVtoMTE3, evMTE3toV);

            if (flat != end - 1)
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(evMTE3toMTE2);
        }
    }

private:
    __aicore__ inline void CopyInBrc(const int64_t* coord, int inputIdx, int slot, int64_t a_i_seg,
                                      int32_t evMTE2toV, int32_t evVtoMTE2)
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

        AscendC::LocalTensor<T> buf;
        if constexpr (kPromote)
            buf = transferBuf_.Get<T>();
        else
            buf = buf_[slot].Get<T>();
        if constexpr (RANK <= 5) {
            AscendC::DataCopy<T, ND, cfg>(buf, gmIn_[inputIdx][off], params);
        } else {
            int64_t elem_base = off;
            for (int64_t oi = 0; oi < nddmaOuterIters_[inputIdx]; oi++) {
                int64_t elem_adj = 0, tmp = oi;
                for (int64_t d = RANK - nddma_dims_ - 1; d >= k; d--) {
                    int64_t sz = (d == k) ? a_i_seg : dstShape[d];
                    elem_adj += (tmp % sz) * td_->input_strides[inputIdx][d];
                    tmp /= sz;
                }
                AscendC::DataCopy<T, ND, cfg>(buf[oi * inner], gmIn_[inputIdx][elem_base + elem_adj], params);
            }
        }
        if constexpr (kPromote) {
            int64_t count = a_i_seg;
            for (int64_t d = k + 1; d < RANK; d++)
                count *= dstShape[d];
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(evMTE2toV);
            AscendC::Cast(buf_[slot].Get<float>(), buf, AscendC::RoundMode::CAST_NONE, count);
            // Finish reading half staging before any subsequent DMA can reuse it.
            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evVtoMTE2);
        }
    }

    __aicore__ inline void CopyOutOne(const int64_t* coord, int outputIdx, int slot, int64_t a_i_seg,
                                      int32_t evVtoMTE3, int32_t evMTE3toV)
    {
        int64_t off = CalcOutputOffset(coord, td_->output_strides[outputIdx], RANK);
        int64_t cnt = CalcOutputTransferCount(td_->output_shapes[outputIdx], RANK, td_->split.axis, a_i_seg);
        AscendC::DataCopyExtParams extParams;
        extParams.blockCount = 1;
        extParams.blockLen = cnt * sizeof(T);
        extParams.srcStride = 0;
        extParams.dstStride = 0;
        if constexpr (kPromote) {
            // Process has finished p in FP32 before the first output conversion.
            AscendC::Cast(transferBuf_.Get<T>(), buf_[slot].Get<float>(), AscendC::RoundMode::CAST_RINT, cnt);
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(evVtoMTE3);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(evVtoMTE3);
            AscendC::DataCopyPad(gmOut_[outputIdx][off], transferBuf_.Get<T>(), extParams);
            // Complete this DMA before the next output Cast overwrites staging.
            AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(evMTE3toV);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(evMTE3toV);
        } else {
            AscendC::DataCopyPad(gmOut_[outputIdx][off], buf_[slot].Get<T>(), extParams);
        }
    }
};
