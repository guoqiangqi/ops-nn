/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef FUSED_WEIGHT_QUANT_MATMUL_VC_H
#define FUSED_WEIGHT_QUANT_MATMUL_VC_H
#include "kernel_operator.h"
#include "c_api/asc_simd.h"
#include "fused_weight_quant_matmul_tiling_data.h"
#include "fused_weight_quant_matmul_fast_vf.h"
namespace FusedWeightQuantMatmul {
using namespace AscendC;
namespace V = AscendC::Reg;
constexpr FixpipeConfig VC_TO_UB{CO2Layout::ROW_MAJOR, true};
constexpr uint32_t BK = 128, BN = 128, BM = 32, W_ELEMS = 8 * 129 * 16;
constexpr uint32_t Q_POS = 0, S_POS = 12288, O_POS = S_POS + 65536;
constexpr uint32_t W_POS = O_POS + 65536, C_POS = W_POS + 4 * W_ELEMS;
constexpr uint32_t Y_POS = C_POS + BM * BN * 4, BIAS_POS = Y_POS + BM * BN * 2;
constexpr uint32_t QS_POS = BIAS_POS + 256, QO_POS = QS_POS + 1024;
static_assert(QO_POS + 512 <= 248 * 1024, "VC UB exceeds the smaller validation device");
constexpr V::CastTrait F0{V::RegLayout::ZERO, V::SatMode::UNKNOWN, V::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr V::CastTrait H0{V::RegLayout::ZERO, V::SatMode::NO_SAT, V::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr V::CastTrait H1{V::RegLayout::ONE, V::SatMode::NO_SAT, V::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr V::CastTrait I16{V::RegLayout::ZERO, V::SatMode::NO_SAT, V::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr V::CastTrait I16H{V::RegLayout::ZERO, V::SatMode::NO_SAT, V::MaskMergeMode::ZEROING, RoundMode::CAST_ROUND};
constexpr V::CastTrait HI8{V::RegLayout::ZERO, V::SatMode::SAT, V::MaskMergeMode::ZEROING, RoundMode::CAST_TRUNC};
template <HardEvent E>
__aicore__ inline void Fence(uint16_t id = 0)
{
    SetFlag<E>(id);
    WaitFlag<E>(id);
}
__aicore__ inline uint32_t Min(uint64_t a, uint64_t b) { return static_cast<uint32_t>(a < b ? a : b); }

// Decode two interleaved 64-lane halves. Gather indexes are element indexes,
// not byte offsets. All addresses reference a bounded, zero-padded UB tile.
__simd_callee__ inline void DequantHalf(V::RegTensor<float>& f, V::RegTensor<uint32_t>& n, __ubuf__ uint32_t* q,
                                        __ubuf__ float* s, __ubuf__ float* o, uint32_t row, uint32_t group,
                                        uint32_t pitch, uint32_t parity, uint32_t oddStride, bool tw, bool nz,
                                        V::MaskReg& mask)
{
    V::RegTensor<uint32_t> ix, tmp, word, shift, base;
    if (nz) {
        V::ShiftRights(tmp, n, int16_t(4), mask);
        if (tw) {
            V::Muls(ix, tmp, uint32_t(256), mask);
            V::ShiftLefts(base, tmp, int16_t(4), mask);
            V::Sub(base, n, base, mask);
            V::Muls(base, base, uint32_t(16), mask);
            V::Add(ix, ix, base, mask);
            V::Adds(ix, ix, uint32_t((row / 16) * 2048 + row % 16), mask);
        } else {
            V::Muls(ix, tmp, uint32_t(2048), mask);
            V::ShiftLefts(base, tmp, int16_t(4), mask);
            V::Sub(base, n, base, mask);
            V::Add(ix, ix, base, mask);
            V::Adds(ix, ix, uint32_t(row * 16), mask);
        }
    } else if (tw) {
        V::Muls(ix, n, uint32_t(192), mask);
        V::Muls(tmp, n, oddStride, mask);
        V::Adds(tmp, tmp, parity, mask);
        V::ShiftRights(base, tmp, int16_t(1), mask);
        V::ShiftLefts(base, base, int16_t(1), mask);
        V::Sub(tmp, tmp, base, mask);
        V::Add(ix, ix, tmp, mask);
        V::Adds(ix, ix, row, mask);
    } else {
        V::Adds(ix, n, uint32_t(row * 192 + ((parity + row * oddStride) & 1)), mask);
    }
    V::ShiftRights(tmp, ix, int16_t(3), mask);
    V::Gather(word, q, tmp, mask);
    V::ShiftLefts(base, tmp, int16_t(3), mask);
    V::Sub(shift, ix, base, mask);
    V::ShiftLefts(shift, shift, int16_t(2), mask);
    V::ShiftRight(word, word, reinterpret_cast<V::RegTensor<int32_t>&>(shift), mask);
    V::ShiftLefts(word, word, int16_t(28), mask);
    auto& signedWord = reinterpret_cast<V::RegTensor<int32_t>&>(word);
    V::ShiftRights(signedWord, signedWord, int16_t(28), mask);
    V::Cast<float, int32_t, H0>(f, signedWord, mask);
    if (tw) {
        V::Muls(ix, n, pitch, mask);
        V::Adds(ix, ix, group, mask);
    } else {
        V::Adds(ix, n, group * 128, mask);
    }
    V::RegTensor<float> scale, offset;
    V::Gather(scale, s, ix, mask);
    V::Gather(offset, o, ix, mask);
    V::Add(f, f, offset, mask);
    V::Mul(f, f, scale, mask);
}
__aicore__ inline void DequantGeneric(__ubuf__ half* out, __ubuf__ int8_t* q, __ubuf__ float* s, __ubuf__ float* o,
                                      uint32_t realK, uint32_t realN, uint32_t firstGroupLeft, uint32_t nextGroupLength,
                                      uint32_t pitch, uint32_t parity, uint32_t oddStride, bool tw, bool nz)
{
    __VEC_SCOPE__
    {
        V::RegTensor<uint32_t> even, odd;
        V::RegTensor<float> fe, fo;
        V::RegTensor<half> he, ho, h;
        auto all = V::CreateMask<uint8_t, V::MaskPattern::ALL>();
        V::Arange(reinterpret_cast<V::RegTensor<int32_t>&>(even), int32_t(0));
        V::Muls(even, even, uint32_t(2), all);
        V::Adds(odd, even, uint32_t(1), all);
        uint32_t ec = (realN + 1) / 2, oc = realN / 2, hc = realN;
        auto em = V::UpdateMask<float>(ec);
        auto om = V::UpdateMask<float>(oc);
        auto hm = V::UpdateMask<half>(hc);
        uint32_t group = 0, left = firstGroupLeft;
        for (uint16_t k = 0; k < realK; k++) {
            if (left == 0) {
                ++group;
                left = nextGroupLength;
            }
            DequantHalf(fe, even, reinterpret_cast<__ubuf__ uint32_t*>(q), s, o, k, group, pitch, parity, oddStride, tw,
                        nz, em);
            DequantHalf(fo, odd, reinterpret_cast<__ubuf__ uint32_t*>(q), s, o, k, group, pitch, parity, oddStride, tw,
                        nz, om);
            V::Cast<half, float, H0>(he, fe, all);
            V::Cast<half, float, H1>(ho, fo, all);
            V::Or(reinterpret_cast<V::RegTensor<uint16_t>&>(h), reinterpret_cast<V::RegTensor<uint16_t>&>(he),
                  reinterpret_cast<V::RegTensor<uint16_t>&>(ho), all);
            V::StoreAlign<half, V::DataCopyMode::DATA_BLOCK_COPY>(out + k * 16, h, 129, hm);
            --left;
        }
    }
}

__aicore__ inline void Epilogue(__ubuf__ float* c, __ubuf__ half* bias, __ubuf__ uint32_t* qs,
                                __ubuf__ uint8_t* outputUb, uint32_t m, uint32_t n, uint32_t flags, bool scalarScale)
{
    __VEC_SCOPE__
    {
        V::RegTensor<float> f, b, scale, offset;
        V::RegTensor<half> bh, h;
        V::RegTensor<uint32_t> lo, hi, bits;
        V::RegTensor<int16_t> i16;
        V::RegTensor<int8_t> i8;
        auto all = V::CreateMask<float, V::MaskPattern::ALL>();
        for (uint16_t row = 0; row < m; row++)
            for (uint16_t col = 0; col < n; col += 64) {
                uint32_t cnt = n - col;
                auto mask = V::UpdateMask<float>(cnt);
                V::LoadAlign(f, c + row * BN + col);
                if (flags & HAS_BIAS) {
                    V::LoadAlign<half, V::LoadDist::DIST_UNPACK_B16>(bh, bias + col);
                    V::Cast<float, half, F0>(b, bh, mask);
                    V::Add(f, f, b, mask);
                }
                if (flags & RELU)
                    V::Maxs(f, f, 0.0f, mask);
                if (flags & OUTPUT_INT8) {
                    if (scalarScale) {
                        V::LoadAlign<uint32_t, V::LoadDist::DIST_BRC_B32>(lo, qs);
                        V::LoadAlign<uint32_t, V::LoadDist::DIST_BRC_B32>(hi, qs + 1);
                    } else
                        V::LoadAlign<uint32_t, V::LoadDist::DIST_DINTLV_B32>(lo, hi, qs + 2 * col);
                    V::Duplicate(bits, uint32_t(0xffffe000), all);
                    V::And(lo, lo, bits, mask);
                    scale = reinterpret_cast<V::RegTensor<float>&>(lo);
                    V::ShiftLefts(hi, hi, int16_t(18), mask);
                    auto& signedHi = reinterpret_cast<V::RegTensor<int32_t>&>(hi);
                    V::ShiftRights(signedHi, signedHi, int16_t(23), mask);
                    V::Cast<float, int32_t, H0>(offset, signedHi, mask);
                    V::Mul(f, f, scale, mask);
                    V::Add(f, f, offset, mask);
                    V::Maxs(f, f, -128.0f, mask);
                    V::Mins(f, f, 127.0f, mask);
                    V::Cast<int16_t, float, I16>(i16, f, mask);
                    V::Cast<half, int16_t, I16H>(h, i16, mask);
                    V::Cast<int8_t, half, HI8>(i8, h, mask);
                    V::StoreAlign<int8_t, V::StoreDist::DIST_PACK4_B32>(
                        reinterpret_cast<__ubuf__ int8_t*>(outputUb) + row * BN + col, i8, mask);
                } else {
                    V::Cast<half, float, H0>(h, f, mask);
                    V::StoreAlign<half, V::StoreDist::DIST_PACK_B32>(
                        reinterpret_cast<__ubuf__ half*>(outputUb) + row * BN + col, h, mask);
                }
            }
    }
}

class VcKernel {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR w, GM_ADDR s, GM_ADDR o, GM_ADDR qs, GM_ADDR bias, GM_ADDR y,
                                const TilingData& t)
    {
        t_ = t;
        x_.SetGlobalBuffer((__gm__ half*)x);
        q_.SetGlobalBuffer((__gm__ int8_t*)w);
        s_.SetGlobalBuffer((__gm__ float*)s);
        o_.SetGlobalBuffer((__gm__ float*)o);
        qs_.SetGlobalBuffer((__gm__ uint64_t*)qs);
        bias_.SetGlobalBuffer((__gm__ half*)bias);
        y_.SetGlobalBuffer((__gm__ uint8_t*)y);
    }
    __aicore__ inline void Process()
    {
        uint32_t core = GetBlockIdx();
        if ASCEND_IS_AIV {
#if defined(FWQM_ENABLE_950_TEST_CONFIG) && FWQM_ENABLE_950_TEST_CONFIG
            if (GetSubBlockIdx() != 0)
                return;
#endif
            core /= GetTaskRation();
        }
        if (core >= t_.usedCoreNum)
            return;
        const uint64_t mt = (t_.m + BM - 1) / BM, nt = (t_.n + BN - 1) / BN;
        for (uint64_t tile = core; tile < t_.batchCount * mt * nt; tile += t_.usedCoreNum) {
            uint64_t batch = tile / (mt * nt);
            yBase_ = batch * t_.m * t_.n;
            nBase_ = (tile % nt) * BN;
            mBase_ = ((tile / nt) % mt) * BM;
            uint64_t xb = 0, wb = 0, b = batch;
            for (int32_t d = int32_t(t_.batchRank) - 1; d >= 0; --d) {
                uint64_t coord = b % t_.batchDims[d];
                b /= t_.batchDims[d];
                xb += coord * t_.xBatchStrides[d];
                wb += coord * t_.weightBatchStrides[d];
            }
            xBase_ = xb * t_.xMatrixStride;
            wBase_ = wb * t_.weightMatrixStride;
            m_ = Min(BM, t_.m - mBase_);
            n_ = Min(BN, t_.n - nBase_);
            mp_ = (m_ + 15) / 16 * 16;
            if ASCEND_IS_AIV {
                Vector();
            } else {
                Cube();
            }
        }
    }

private:
    TilingData t_{};
    GlobalTensor<half> x_, bias_;
    GlobalTensor<int8_t> q_;
    GlobalTensor<float> s_, o_;
    GlobalTensor<uint64_t> qs_;
    GlobalTensor<uint8_t> y_;
    uint64_t xBase_, wBase_, yBase_, mBase_, nBase_;
    uint32_t m_, n_, mp_;
    __aicore__ inline void CopyBytes(LocalTensor<int8_t> dst, uint64_t nibble, uint32_t elements)
    {
        DataCopyExtParams p{1, uint32_t(((nibble & 1) + elements + 1) / 2), 0, 0, 0};
        DataCopyPadExtParams<int8_t> pad{false, 0, 0, 0};
        DataCopyPad(dst, q_[nibble / 2], p, pad);
    }
    __aicore__ inline void Vector()
    {
        LocalTensor<int8_t> qu(TPosition::VECCALC, Q_POS, 12288);
        LocalTensor<float> su(TPosition::VECCALC, S_POS, 16384), ou(TPosition::VECCALC, O_POS, 16384);
        LocalTensor<half> wu(TPosition::VECCALC, W_POS, 2 * W_ELEMS), wl1(TPosition::B1, 0, 2 * BK * BN);
        const bool tw = t_.flags & TRANSPOSE_WEIGHT, nz = t_.flags & WEIGHT_NZ;
        uint32_t stages = (t_.k + BK - 1) / BK;
        for (uint32_t stage = 0; stage < stages; stage++) {
            uint64_t kb = uint64_t(stage) * BK;
            uint32_t kr = Min(BK, t_.k - kb), slot = stage & 1;
            if (stage >= 2) {
                CrossCoreWaitFlag<4, PIPE_V>(2 + slot);
                WaitFlag<HardEvent::MTE3_V>(slot);
            }
            Duplicate(qu, int8_t(0), 12288);
            Duplicate(wu[slot * W_ELEMS], half(0), W_ELEMS);
            uint64_t gb = kb / t_.groupSize;
            uint32_t pc = (kb + kr - 1) / t_.groupSize - gb + 1;
            uint32_t pitch = tw ? ((pc + 7) / 8 * 8) : 128;
            Duplicate(su, 0.0f, tw ? 128 * pitch : pc * 128);
            Duplicate(ou, 0.0f, tw ? 128 * pitch : pc * 128);
            Fence<HardEvent::V_MTE2>();
            uint64_t nibble = wBase_ + (tw ? nBase_ * t_.k + kb : kb * t_.n + nBase_);
            if (nz) {
                uint64_t r0 = tw ? nBase_ : kb, c0 = tw ? kb : nBase_;
                uint32_t rows = tw ? n_ : kr, cols = tw ? kr : n_;
                uint64_t rBlocks = (t_.weightRows + 15) / 16;
                for (uint32_t cb = 0; cb < (cols + 15) / 16; cb++) {
                    uint64_t src = wBase_ + ((c0 / 16 + cb) * rBlocks + r0 / 16) * 256;
                    CopyBytes(qu[cb * 1024], src, ((rows + 15) / 16) * 256);
                }
            } else {
                uint32_t rows = tw ? n_ : kr, cols = tw ? kr : n_;
                uint64_t stride = tw ? t_.k : t_.n;
                for (uint32_t row = 0; row < rows; row++)
                    CopyBytes(qu[row * 96], nibble + row * stride, cols);
            }
            DataCopyPadExtParams<float> pp{false, 0, 0, 0};
            if (tw) {
                for (uint32_t row = 0; row < n_; row++) {
                    DataCopyExtParams p{1, pc * 4, 0, 0, 0};
                    uint64_t off = (nBase_ + row) * t_.groups + gb;
                    DataCopyPad(su[row * pitch], s_[off], p, pp);
                    if (t_.flags & HAS_OFFSET)
                        DataCopyPad(ou[row * pitch], o_[off], p, pp);
                }
            } else {
                for (uint32_t row = 0; row < pc; row++) {
                    DataCopyExtParams p{1, n_ * 4, 0, 0, 0};
                    uint64_t off = (gb + row) * t_.n + nBase_;
                    DataCopyPad(su[row * 128], s_[off], p, pp);
                    if (t_.flags & HAS_OFFSET)
                        DataCopyPad(ou[row * 128], o_[off], p, pp);
                }
            }
            Fence<HardEvent::MTE2_V>();
            auto dst = (__ubuf__ half*)wu[slot * W_ELEMS].GetPhyAddr();
            auto qp = (__ubuf__ int8_t*)qu.GetPhyAddr();
            auto sp = (__ubuf__ float*)su.GetPhyAddr();
            auto op = (__ubuf__ float*)ou.GetPhyAddr();
            if (!tw && !nz && !(t_.n & 1) && kr == BK && n_ == BN && t_.groupSize <= 0xffffffffULL) {
                if (t_.groupSize - kb % t_.groupSize >= BK)
                    FwqmVcFast::RunNTransposeUniform(dst, dst, qp, sp, op, 128, 96, uint32_t(t_.groupSize),
                                                     uint32_t(kb % t_.groupSize), 0, 1);
                else
                    FwqmVcFast::RunNTransposeSimple(dst, dst, qp, sp, op, 128, 96, uint32_t(t_.groupSize),
                                                    uint32_t(kb % t_.groupSize), 0, 1);
            } else
                DequantGeneric(dst, qp, sp, op, kr, n_, Min(BK, t_.groupSize - kb % t_.groupSize),
                               Min(BK, t_.groupSize), pitch, nibble & 1, (tw ? t_.k : t_.n) & 1, tw, nz);
            Fence<HardEvent::V_MTE2>();
            Fence<HardEvent::V_MTE3>(slot);
            asc_copy_ub2l1((__cbuf__ void*)wl1[slot * BK * BN].GetPhyAddr(), (__ubuf__ void*)dst, uint16_t(8),
                           uint16_t(128), uint16_t(1), uint16_t(0));
            SetFlag<HardEvent::MTE3_V>(slot);
            CrossCoreSetFlag<4, PIPE_MTE3>(slot);
        }
        for (uint32_t st = stages > 1 ? stages - 2 : 0; st < stages; st++) {
            CrossCoreWaitFlag<4, PIPE_V>(2 + (st & 1));
            WaitFlag<HardEvent::MTE3_V>(st & 1);
        }
        LocalTensor<half> bu(TPosition::VECCALC, BIAS_POS, 128);
        LocalTensor<uint64_t> qsu(TPosition::VECCALC, QS_POS, 128);
        LocalTensor<float> cu(TPosition::VECCALC, C_POS, BM * BN);
        LocalTensor<uint8_t> yu(TPosition::VECCALC, Y_POS, BM * BN * 2);
        DataCopyPadExtParams<half> bp{false, 0, 0, 0};
        DataCopyPadExtParams<uint64_t> qsp{false, 0, 0, 0};
        if (t_.flags & HAS_BIAS) {
            DataCopyExtParams p{1, n_ * 2, 0, 0, 0};
            DataCopyPad(bu, bias_[nBase_], p, bp);
        }
        if (t_.flags & OUTPUT_INT8) {
            DataCopyExtParams p{1, (t_.quantScaleSize == 1 ? 1 : n_) * 8, 0, 0, 0};
            DataCopyPad(qsu, qs_[t_.quantScaleSize == 1 ? 0 : nBase_], p, qsp);
        }
        Fence<HardEvent::MTE2_V>();
        CrossCoreWaitFlag<4, PIPE_V>(4);
        Epilogue((__ubuf__ float*)cu.GetPhyAddr(), (__ubuf__ half*)bu.GetPhyAddr(),
                 (__ubuf__ uint32_t*)qsu.GetPhyAddr(), (__ubuf__ uint8_t*)yu.GetPhyAddr(), m_, n_, t_.flags,
                 t_.quantScaleSize == 1);
        Fence<HardEvent::V_MTE3>();
        uint32_t es = (t_.flags & OUTPUT_INT8) ? 1 : 2;
        DataCopyExtParams out{uint16_t(m_), n_ * es, (BN - n_) * es / 32, uint32_t((t_.n - n_) * es), 0};
        // UB rows have a full BN stride; blockLen rounds up to32 bytes on UB.
        out.srcStride = (BN * es - ((n_ * es + 31) / 32 * 32)) / 32;
        DataCopyPad(y_[(yBase_ + mBase_ * t_.n + nBase_) * es], yu, out);
        Fence<HardEvent::MTE3_V>();
        CrossCoreSetFlag<4, PIPE_V>(5);
    }
    __aicore__ inline void Cube()
    {
        LocalTensor<half> wl1(TPosition::B1, 0, 2 * BK * BN), al1(TPosition::A1, 2 * BK * BN * 2, 2 * BM * BK);
        LocalTensor<half> a0(TPosition::A2, 0, 32768), b0(TPosition::B2, 0, 32768);
        LocalTensor<float> c0(TPosition::CO1, 0, BM * BN), cu(TPosition::VECCALC, C_POS, BM * BN);
        uint32_t stages = (t_.k + BK - 1) / BK;
        const bool tx = t_.flags & TRANSPOSE_X;
        SetFlag<HardEvent::M_MTE1>(0);
        SetFlag<HardEvent::M_MTE1>(1);
        for (uint32_t stage = 0; stage < stages; stage++) {
            uint32_t slot = stage & 1;
            uint64_t kb = uint64_t(stage) * BK;
            uint32_t kr = Min(BK, t_.k - kb), kp = (kr + 15) / 16 * 16;
            Nd2NzParams p{};
            p.ndNum = 1;
            p.nValue = tx ? kr : m_;
            p.dValue = tx ? m_ : kr;
            p.srcDValue = tx ? t_.m : t_.k;
            p.dstNzC0Stride = tx ? BK : mp_;
            p.dstNzNStride = 1;
            uint64_t off = xBase_ + (tx ? kb * t_.m + mBase_ : mBase_ * t_.k + kb);
            if (stage >= 2)
                WaitFlag<HardEvent::MTE1_MTE2>(slot);
            DataCopy(al1[slot * BM * BK], x_[off], p);
            Fence<HardEvent::MTE2_MTE1>(slot);
            CrossCoreWaitFlag<4, PIPE_MTE1>(slot);
            WaitFlag<HardEvent::M_MTE1>(slot);
            LoadData2DParamsV2 ap{};
            ap.mStep = tx ? kp / 16 : mp_ / 16;
            ap.kStep = tx ? mp_ / 16 : kp / 16;
            ap.srcStride = tx ? BK / 16 : mp_ / 16;
            ap.dstStride = mp_ / 16;
            ap.ifTranspose = tx;
            LoadData(a0[slot * 16384], al1[slot * BM * BK], ap);
            SetFlag<HardEvent::MTE1_MTE2>(slot);
            LoadData2DParamsV2 bp{};
            bp.mStep = kp / 16;
            bp.kStep = BN / 16;
            bp.srcStride = BK / 16;
            bp.dstStride = BN / 16;
            bp.ifTranspose = true;
            LoadData(b0[slot * 16384], wl1[slot * BK * BN], bp);
            CrossCoreSetFlag<4, PIPE_MTE1>(2 + slot);
            Fence<HardEvent::MTE1_M>(slot);
            MmadParams mm{};
            mm.m = m_;
            mm.n = BN;
            mm.k = kp;
            mm.cmatrixInitVal = stage == 0;
            mm.disableGemv = true;
            Mmad(c0, a0[slot * 16384], b0[slot * 16384], mm);
            SetFlag<HardEvent::M_MTE1>(slot);
        }
        for (uint32_t st = stages > 1 ? stages - 2 : 0; st < stages; st++)
            WaitFlag<HardEvent::MTE1_MTE2>(st & 1);
        WaitFlag<HardEvent::M_MTE1>(0);
        WaitFlag<HardEvent::M_MTE1>(1);
        Fence<HardEvent::M_FIX>();
        FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> p{};
        p.mSize = m_;
        p.nSize = BN;
        p.srcStride = mp_;
        p.dstStride = BN;
        p.params.ndNum = 1;
        p.subBlockId = 0;
        Fixpipe<float, float, VC_TO_UB>(cu, c0, p);
        CrossCoreSetFlag<4, PIPE_FIX>(4);
        CrossCoreWaitFlag<4, PIPE_FIX>(5);
        Fence<HardEvent::FIX_M>();
    }
};
} // namespace FusedWeightQuantMatmul
#endif
