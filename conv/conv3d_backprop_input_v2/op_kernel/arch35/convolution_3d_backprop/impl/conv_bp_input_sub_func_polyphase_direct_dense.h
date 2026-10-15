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
 * \file conv_bp_input_sub_func_polyphase_direct_dense.h
 * \brief Direct dense convolution pipeline
 */

#ifndef CONV3D_BP_INPUT_SUB_FUNC_POLYPHASE_DIRECT_DENSE_H
#define CONV3D_BP_INPUT_SUB_FUNC_POLYPHASE_DIRECT_DENSE_H

struct DirectDenseWork {
    uint32_t batchIdx;
    uint32_t groupStart;
    uint32_t liveGroups;
    uint32_t channelStart;
    uint32_t channelCount;
    uint32_t outputStart;
    uint32_t outputWidth;
    uint32_t inputStart;
    uint32_t inputWidth;
};
__aicore__ inline static uint32_t DirectDenseAlign(uint32_t value, uint32_t alignment = 16U)
{
    return (value + alignment - 1U) / alignment * alignment;
}

__aicore__ inline static int64_t DirectDenseFloorDiv(int64_t value, int64_t divisor)
{
    return value >= 0 ? value / divisor : -((-value + divisor - 1) / divisor);
}

__aicore__ inline static int64_t DirectDenseCeilDiv(int64_t value, int64_t divisor)
{
    return -DirectDenseFloorDiv(-value, divisor);
}

__aicore__ inline uint64_t DirectDenseTasks() const
{
    uint64_t tasks = uint64_t(tiling_->mDim) * tiling_->nDim;
    if (!tasks || !tiling_->groupDim || !tiling_->batch || tasks > UINT32_MAX / tiling_->groupDim) {
        return 0U;
    }
    tasks *= tiling_->groupDim;
    return tasks > UINT32_MAX / tiling_->batch ? 0U : tasks * tiling_->batch;
}

__aicore__ inline DirectDenseWork DirectDenseGeometry(uint64_t task) const
{
    DirectDenseWork g;
    uint64_t index = task / tiling_->mDim;
    g.channelStart = index % tiling_->nDim * tiling_->singleCoreCin;
    index /= tiling_->nDim;
    g.groupStart = index % tiling_->groupDim * tiling_->enlarge;
    g.liveGroups = MinU32(tiling_->enlarge, tiling_->oriGroup - g.groupStart);
    g.batchIdx = index / tiling_->groupDim;
    g.channelCount = MinU32(tiling_->singleCoreCin, g.liveGroups * (tiling_->cin / tiling_->oriGroup) - g.channelStart);
    g.outputStart = task % tiling_->mDim * tiling_->singleCoreM;
    g.outputWidth = MinU32(tiling_->singleCoreM, tiling_->wi - g.outputStart);
    int64_t lo = DirectDenseCeilDiv(
        int64_t(g.outputStart) + tiling_->padLeft - int64_t(tiling_->wk - 1) * tiling_->dilationW, tiling_->strideW);
    int64_t hi = DirectDenseFloorDiv(int64_t(g.outputStart) + g.outputWidth - 1 + tiling_->padLeft, tiling_->strideW);
    lo = lo < 0 ? 0 : lo;
    hi = hi >= tiling_->wo ? tiling_->wo - 1 : hi;
    g.inputStart = lo < tiling_->wo ? lo : tiling_->wo;
    g.inputWidth = hi >= lo ? hi - lo + 1 : 0;
    return g;
}
// ZERO conversion retains values in even BF16 slots. The float mask protects
// odd slots; index >> 1 maps each live slot to one output element.
__simd_vf__ inline static void DirectDensePhase(__ubuf__ float* p, __ubuf__ float* bias, __ubuf__ bfloat16_t* y,
                                                uint16_t nc, uint16_t kw, uint16_t m, uint16_t pitch, uint16_t count,
                                                uint16_t phase, uint16_t stride, uint16_t kFirst, uint16_t kStep,
                                                uint16_t taps, int32_t inputFirst, int32_t inputStep, int32_t halo,
                                                bool hasBias)
{
    Reg::RegTensor<int32_t> seq, ix;
    Reg::RegTensor<uint16_t> outIx;
    Reg::RegTensor<float> sum, term, b;
    Reg::RegTensor<bfloat16_t> cast;
    Reg::Arange<int32_t>(seq, int32_t(0));
    Reg::Arange<int16_t>((Reg::RegTensor<int16_t>&)outIx, int16_t(0));
    auto all16 = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
    Reg::ShiftRights(outIx, outIx, int16_t(1), all16);
    Reg::Muls(outIx, outIx, stride, all16);
    for (uint16_t c = 0; c < nc; ++c) {
        for (uint32_t off = 0; off < count; off += 64) {
            uint32_t remaining = count - off;
            auto mask = Reg::UpdateMask<float>(remaining);
            Reg::Duplicate(sum, 0.0f, mask);
            int32_t start = inputFirst + int32_t(off);
            uint16_t k = kFirst;
            for (uint16_t t = 0; t < taps; ++t, k += kStep, start -= inputStep) {
                Reg::Adds(ix, seq, start, mask);
                Reg::MaskReg lower, upper, valid;
                Reg::Compares<int32_t, CMPMODE::GE>(lower, ix, int32_t(0), mask);
                Reg::Compares<int32_t, CMPMODE::LT>(upper, ix, halo, mask);
                Reg::And(valid, lower, upper, mask);
                Reg::Gather(term, p + (uint32_t(c) * kw + k) * m, (Reg::RegTensor<uint32_t>&)ix, valid);
                Reg::Add(sum, sum, term, mask);
            }
            if (hasBias) {
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(b, bias + c);
                Reg::Add(sum, sum, b, mask);
            }
            Reg::Cast<bfloat16_t, float, Convolution3DBackpropFunc::POLYPHASE_INTRIN_CAST_FP32_TO_BF16>(cast, sum,
                                                                                                        mask);
            Reg::Scatter(y + uint32_t(c) * pitch + phase + uint32_t(off) * stride, cast, outIx, mask);
        }
    }
}
__aicore__ inline void DirectDenseEpilogue(const DirectDenseWork& g, uint32_t cBase, uint32_t pOffset, uint32_t yOffset,
                                           uint32_t biasOffset)
{
    LocalTensor<T> output(TPosition::VECIN, yOffset, tiling_->singleCoreCin * DirectDenseAlign(tiling_->singleCoreM));
    LocalTensor<float> p(TPosition::VECIN, pOffset, tiling_->baseM * tiling_->baseN);
    LocalTensor<float> bias(TPosition::VECIN, biasOffset, DirectDenseAlign(tiling_->singleCoreCin, 8));
    Duplicate(output, T(0), output.GetSize());
    PipeBarrier<PIPE_V>();
    for (uint32_t phase = 0; phase < MinU32(g.outputWidth, tiling_->strideW); ++phase) {
        uint32_t first = tiling_->wk, step = 1, taps = 0;
        uint32_t a = tiling_->strideW, b = tiling_->dilationW;
        while (b) {
            uint32_t r = a % b;
            a = b;
            b = r;
        }
        step = tiling_->strideW / a;
        for (uint32_t k = 0; k < MinU32(step, tiling_->wk); ++k) {
            if ((uint64_t(k) * tiling_->dilationW) % tiling_->strideW ==
                (uint64_t(g.outputStart) + phase + tiling_->padLeft) % tiling_->strideW) {
                first = k;
                break;
            }
        }
        if (first < tiling_->wk) {
            taps = (tiling_->wk - 1 - first) / step + 1;
        }
        int64_t input = taps ?
                            (int64_t(g.outputStart) + phase + tiling_->padLeft - int64_t(first) * tiling_->dilationW) /
                                    tiling_->strideW -
                                g.inputStart :
                            0;
        DirectDensePhase((__ubuf__ float*)p.GetPhyAddr() + uint32_t(cBase * tiling_->wk * tiling_->baseM),
                         (__ubuf__ float*)bias.GetPhyAddr(), (__ubuf__ T*)output.GetPhyAddr(), g.channelCount,
                         tiling_->wk, tiling_->baseM, DirectDenseAlign(tiling_->singleCoreM),
                         (g.outputWidth - 1 - phase) / tiling_->strideW + 1, phase, tiling_->strideW, first, step, taps,
                         input, tiling_->dilationW / a, g.inputWidth, HasBias());
    }
}
__aicore__ inline void DirectDenseCopyA(const DirectDenseWork& g, uint32_t start, uint32_t span, uint32_t offset)
{
    const uint32_t ci = tiling_->cout / tiling_->oriGroup;
    const uint32_t validChannels = g.liveGroups * ci;
    LocalTensor<T> a(TPosition::A1, offset, tiling_->baseM * span);
    if (g.inputWidth != tiling_->baseM || start >= validChannels || MinU32(span, validChannels - start) != span) {
        Convolution3DBackpropFunc::PolyphaseZeroL1(a);
        PipeBarrier<PIPE_MTE2>();
    }
    if (g.inputWidth && start < validChannels) {
        Dn2NzParams cp;
        cp.dnNum = 1;
        cp.nValue = g.inputWidth;
        cp.dValue = MinU32(span, validChannels - start);
        cp.srcDnMatrixStride = tiling_->wo;
        cp.srcDValue = tiling_->wo;
        cp.dstNzMatrixStride = tiling_->baseM * 16;
        cp.dstNzC0Stride = tiling_->baseM;
        cp.dstNzNStride = 1;
        const uint64_t channel = uint64_t(g.batchIdx) * tiling_->cout + uint64_t(g.groupStart) * ci + start;
        DataCopy(a, dedyGm_[channel * tiling_->wo + g.inputStart], cp);
    }
}
__aicore__ inline void DirectDenseCopyB(const DirectDenseWork& g, uint32_t start, uint32_t span, uint32_t offset)
{
    const uint32_t ci = tiling_->cout / tiling_->oriGroup, co = tiling_->cin / tiling_->oriGroup;
    LocalTensor<T> b(TPosition::B1, offset, tiling_->baseN * span);
    if (g.channelCount * tiling_->wk != tiling_->baseN || start >= ci || MinU32(span, ci - start) != span) {
        Convolution3DBackpropFunc::PolyphaseZeroL1(b);
        PipeBarrier<PIPE_MTE2>();
    }
    if (start < ci) {
        Dn2NzParams cp;
        cp.dnNum = 1;
        cp.nValue = g.channelCount * tiling_->wk;
        cp.dValue = MinU32(span, ci - start);
        cp.srcDnMatrixStride = uint64_t(co) * tiling_->wk;
        cp.srcDValue = uint64_t(co) * tiling_->wk;
        cp.dstNzMatrixStride = tiling_->baseN * 16;
        cp.dstNzC0Stride = tiling_->baseN;
        cp.dstNzNStride = 1;
        DataCopy(b, filterGm_[((uint64_t(g.groupStart) * ci + start) * co + g.channelStart) * tiling_->wk], cp);
    }
}
// Only E>1 uses this full-resident, block-diagonal B. E=1 retains CopyB above.
__aicore__ inline void DirectDensePrepareGroupB(const DirectDenseWork& g, uint32_t biasOffset, uint32_t& cachedGroup,
                                                uint32_t& cachedChannel)
{
    if (tiling_->enlarge == 1U || !g.inputWidth || (cachedGroup == g.groupStart && cachedChannel == g.channelStart)) {
        return;
    }
    CrossCoreWaitFlag<4, PIPE_V>(3);
    const uint32_t ci = tiling_->cout / tiling_->oriGroup, co = tiling_->cin / tiling_->oriGroup;
    const uint32_t k = tiling_->kValueSegment, n = tiling_->baseN;
    const uint32_t packBytes = DirectDenseAlign(2U * k * n, 32U);
    const uint32_t packOffset = biasOffset + DirectDenseAlign(4U * tiling_->singleCoreCin, 32U);
    LocalTensor<T> dn(TPosition::VECIN, packOffset, k * n);
    LocalTensor<T> nz(TPosition::VECIN, packOffset + packBytes, k * n);
    LocalTensor<uint16_t> index(TPosition::VECIN, packOffset + 2U * packBytes, 128U);
    Duplicate(dn, T(0), k * n);
    SetFlag<HardEvent::V_MTE2>(2);
    WaitFlag<HardEvent::V_MTE2>(2);
    NdDmaParams<T, 3> cp;
    cp.loopInfo.loopSize[0] = co * tiling_->wk;
    cp.loopInfo.loopSize[1] = ci;
    cp.loopInfo.loopSize[2] = g.liveGroups;
    cp.loopInfo.loopSrcStride[0] = 1U;
    cp.loopInfo.loopSrcStride[1] = co * tiling_->wk;
    cp.loopInfo.loopSrcStride[2] = uint64_t(ci) * co * tiling_->wk;
    cp.loopInfo.loopDstStride[0] = 1U;
    cp.loopInfo.loopDstStride[1] = n;
    cp.loopInfo.loopDstStride[2] = ci * n + co * tiling_->wk;
    NdDmaDci();
    DataCopy<T, 3, POLYPHASE_NDDMA_CONFIG>(dn, filterGm_[uint64_t(g.groupStart) * ci * co * tiling_->wk], cp);
    SetFlag<HardEvent::MTE2_V>(2);
    WaitFlag<HardEvent::MTE2_V>(2);
    SetFlag<HardEvent::V_S>(2);
    WaitFlag<HardEvent::V_S>(2);
    for (uint32_t i = 0U; i < 16U; ++i) {
        index.SetValue(i, static_cast<uint16_t>(i * n));
    }
    SetFlag<HardEvent::S_V>(2);
    WaitFlag<HardEvent::S_V>(2);
    auto idx = (__ubuf__ uint16_t*)index.GetPhyAddr();
    Convolution3DBackpropFunc::ExpandGatherIdxByStride<uint16_t>(idx, 7U, 16U, 16U, 16U, 1U);
    PipeBarrier<PIPE_V>();
    Convolution3DBackpropFunc::GatherDn2Nz4Group<T, uint16_t>(idx, (__ubuf__ T*)dn.GetPhyAddr(),
                                                              (__ubuf__ T*)nz.GetPhyAddr(), k / 16U, 1U, n / 8U,
                                                              16U * n, 8U, 16U * n, 16U * n, 128U);
    SetFlag<HardEvent::V_MTE3>(2);
    WaitFlag<HardEvent::V_MTE3>(2);
    LocalTensor<T> b(TPosition::B1, 2U * tiling_->baseM * k, k * n);
    DataCopyParams copy{1U, static_cast<uint16_t>(2U * k * n / 32U), 0U, 0U};
    DataCopy(b, nz, copy);
    CrossCoreSetFlag<4, PIPE_MTE3>(4);
    cachedGroup = g.groupStart;
    cachedChannel = g.channelStart;
}
__aicore__ inline void DirectDenseLoadL0(uint32_t aOffset, uint32_t bOffset, uint32_t aK, uint32_t bK, uint32_t bank)
{
    const uint32_t m = tiling_->baseM, n = tiling_->baseN, k = tiling_->baseK;
    LocalTensor<T> a1(TPosition::A1, aOffset, 1), b1(TPosition::B1, bOffset, 1);
    LocalTensor<T> a2(TPosition::A2, bank * m * k * 2, m * k), b2(TPosition::B2, bank * n * k * 2, n * k);
    LoadData3DParamsV2<T> l;
    l.filterH = 1;
    l.filterW = 1;
    l.filterSizeH = false;
    l.filterSizeW = false;
    l.dilationFilterH = 1;
    l.dilationFilterW = 1;
    l.channelSize = tiling_->singleCoreCout;
    l.l1H = 1;
    l.l1W = m;
    l.padList[0] = 0;
    l.padList[1] = 0;
    l.padList[2] = 0;
    l.padList[3] = 255;
    l.strideH = 1;
    l.strideW = 1;
    l.mStartPt = 0;
    l.mExtension = m;
    l.kStartPt = aK;
    l.kExtension = k;
    l.enTranspose = false;
    l.enSmallK = false;
    l.fMatrixCtrl = false;
    LoadDataRepeatParamWithStride r;
    r.repeatStride = 0;
    r.repeatTime = 1;
    r.repeatMode = 0;
    r.dstStride = m / 16;
    SetLoadDataRepeatWithStride(r);
    LoadDataWithStride(a2, a1, l);
    LoadData2DParamsV2 z;
    z.ifTranspose = false;
    z.srcStride = n / 16;
    z.mStep = n / 16;
    z.dstStride = n / 16;
    z.mStartPosition = 0;
    z.kStep = k / 16;
    z.kStartPosition = bK / 16;
    LoadData(b2, b1, z);
}
template <bool dualAiv>
__aicore__ inline void DirectDenseCube(uint32_t block)
{
    const uint32_t m = tiling_->baseM, n = tiling_->baseN, k0 = tiling_->baseK, ka = tiling_->singleCoreCout,
                   kb = tiling_->stepKb * k0;
    const bool af = tiling_->reserved[2] & 1, bf = tiling_->reserved[2] & 2;
    const uint32_t aBytes = m * ka * 2, bBytes = n * kb * 2, bBase = aBytes * (af ? 1 : 2);
    const uint32_t chunk = af ? (bf ? tiling_->kValueSegment : kb) : ka;
    const uint32_t chunks = (tiling_->kValueSegment + chunk - 1) / chunk;
    const uint32_t pBytes = m * n * 4;
    const uint64_t tasks = DirectDenseTasks();
    uint32_t ordinal = 0;
    uint32_t cachedBGroup = tiling_->oriGroup;
    uint32_t cachedBChannel = tiling_->cin;
    SetFlag<HardEvent::MTE1_MTE2>(7);
    SetFlag<HardEvent::M_MTE1>(0);
    SetFlag<HardEvent::M_MTE1>(1);
    for (uint64_t task = block; task < tasks; task += tiling_->coreNum, ++ordinal) {
        const auto g = DirectDenseGeometry(task);
        const uint32_t outBank = ordinal & 1;
        CrossCoreWaitFlag<4, PIPE_FIX>(outBank);
        if constexpr (dualAiv) {
            CrossCoreWaitFlag<4, PIPE_FIX>(16U + outBank);
        }
        WaitFlag<HardEvent::MTE1_MTE2>(7);
        if (g.inputWidth) {
            const bool bMiss = cachedBGroup != g.groupStart || cachedBChannel != g.channelStart;
            if (tiling_->enlarge > 1U && bMiss) {
                CrossCoreSetFlag<4, PIPE_MTE1>(3);
                CrossCoreWaitFlag<4, PIPE_MTE1>(4);
                cachedBGroup = g.groupStart;
                cachedBChannel = g.channelStart;
            }
            if (af) {
                DirectDenseCopyA(g, 0, ka, 0);
            }
            if (tiling_->enlarge == 1U && bf && bMiss) {
                DirectDenseCopyB(g, 0, kb, bBase);
                cachedBGroup = g.groupStart;
                cachedBChannel = g.channelStart;
            }
            for (uint32_t c = 0; c < MinU32(chunks, 2); ++c) {
                if (!af) {
                    DirectDenseCopyA(g, c * chunk, ka, c * aBytes);
                }
                if (!bf) {
                    DirectDenseCopyB(g, c * chunk, kb, bBase + c * bBytes);
                }
                SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(c));
            }
            uint32_t iteration = 0;
            LocalTensor<float> acc(TPosition::CO1, 0, m * n);
            for (uint32_t c = 0; c < chunks; ++c) {
                const uint32_t bank = c & 1, begin = c * chunk, end = MinU32(begin + chunk, tiling_->kValueSegment);
                WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(bank));
                for (uint32_t kk = begin; kk < end; kk += k0, ++iteration) {
                    const event_t lane = static_cast<event_t>(iteration & 1);
                    WaitFlag<HardEvent::M_MTE1>(lane);
                    DirectDenseLoadL0(af ? 0 : bank * aBytes, bBase + (bf ? 0 : bank * bBytes), af ? kk : kk - begin,
                                      bf ? kk : kk - begin, lane);
                    SetFlag<HardEvent::MTE1_M>(lane);
                    WaitFlag<HardEvent::MTE1_M>(lane);
                    LocalTensor<T> a2(TPosition::A2, uint32_t(lane) * m * k0 * 2, m * k0),
                        b2(TPosition::B2, uint32_t(lane) * n * k0 * 2, n * k0);
                    MmadParams mm;
                    mm.m = m;
                    mm.n = n;
                    mm.k = k0;
                    mm.cmatrixInitVal = iteration == 0;
                    mm.cmatrixSource = false;
                    mm.isBias = false;
                    Mmad(acc, a2, b2, mm);
                    SetFlag<HardEvent::M_MTE1>(lane);
                }
                if (c + 2 < chunks) {
                    SetFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(bank));
                    WaitFlag<HardEvent::MTE1_MTE2>(static_cast<event_t>(bank));
                    if (!af) {
                        DirectDenseCopyA(g, (c + 2) * chunk, ka, bank * aBytes);
                    }
                    if (!bf) {
                        DirectDenseCopyB(g, (c + 2) * chunk, kb, bBase + bank * bBytes);
                    }
                    SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(bank));
                }
            }
            SetFlag<HardEvent::M_FIX>(0);
            WaitFlag<HardEvent::M_FIX>(0);
            LocalTensor<float> p(TPosition::VECIN, outBank * pBytes, m * n);
            Convolution3DBackpropFunc::PolyphaseFixpipeToUb(p, acc, m, n, m, m, QuantMode_t::NoQuant);
            if constexpr (dualAiv) {
                Convolution3DBackpropFunc::PolyphaseFixpipeToUb<float, true>(p, acc, m, n, m, m, QuantMode_t::NoQuant);
            }
            SetFlag<HardEvent::FIX_M>(0);
            WaitFlag<HardEvent::FIX_M>(0);
        }
        SetFlag<HardEvent::MTE1_MTE2>(7);
        CrossCoreSetFlag<4, PIPE_FIX>(outBank);
        if constexpr (dualAiv) {
            CrossCoreSetFlag<4, PIPE_FIX>(16U + outBank);
            CrossCoreWaitFlag<4, PIPE_FIX>(2);
            CrossCoreSetFlag<4, PIPE_FIX>(18);
        }
    }
    WaitFlag<HardEvent::M_MTE1>(0);
    WaitFlag<HardEvent::M_MTE1>(1);
    WaitFlag<HardEvent::MTE1_MTE2>(7);
    CrossCoreWaitFlag<4, PIPE_FIX>(0);
    CrossCoreWaitFlag<4, PIPE_FIX>(1);
    if constexpr (dualAiv) {
        CrossCoreWaitFlag<4, PIPE_FIX>(16);
        CrossCoreWaitFlag<4, PIPE_FIX>(17);
    }
}
__aicore__ inline void DirectDenseBias(const DirectDenseWork& g, uint32_t offset)
{
    if (!HasBias()) {
        return;
    }
    SetFlag<HardEvent::V_MTE2>(1);
    WaitFlag<HardEvent::V_MTE2>(1);
    LocalTensor<float> bias(TPosition::VECIN, offset, DirectDenseAlign(tiling_->singleCoreCin, 8));
    DataCopyExtParams cp{1, uint32_t(g.channelCount * 4), 0, 0, 0};
    DataCopyPadExtParams<float> pad{true, 0, 0, 0.0f};
    DataCopyPad(bias, biasGm_[uint64_t(g.groupStart) * (tiling_->cin / tiling_->oriGroup) + g.channelStart], cp, pad);
    SetFlag<HardEvent::MTE2_V>(0);
    WaitFlag<HardEvent::MTE2_V>(0);
}
__aicore__ inline void DirectDenseStore(const DirectDenseWork& g, uint32_t offset)
{
    const uint32_t pitch = DirectDenseAlign(tiling_->singleCoreM);
    LocalTensor<T> y(TPosition::VECIN, offset, tiling_->singleCoreCin * pitch);
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    DataCopyExtParams cp{static_cast<uint16_t>(g.channelCount), g.outputWidth * 2,
                         (pitch - DirectDenseAlign(g.outputWidth)) / 16, int64_t(tiling_->wi - g.outputWidth) * 2, 0};
    const uint64_t channel = uint64_t(g.batchIdx) * tiling_->cin +
                             uint64_t(g.groupStart) * (tiling_->cin / tiling_->oriGroup) + g.channelStart;
    DataCopyPad(yGm_[channel * tiling_->wi + g.outputStart], y, cp);
}
__aicore__ inline void DirectDenseVector(uint32_t block)
{
    const uint32_t pBytes = tiling_->baseM * tiling_->baseN * 4;
    const uint32_t yBytes = DirectDenseAlign(tiling_->singleCoreCin * DirectDenseAlign(tiling_->singleCoreM) * 2, 32);
    const uint32_t biasOffset = 2 * pBytes + 2 * yBytes;
    const uint64_t tasks = DirectDenseTasks();
    uint32_t cachedBGroup = tiling_->oriGroup, cachedBChannel = tiling_->cin;
    CrossCoreSetFlag<4, PIPE_MTE3>(0);
    CrossCoreSetFlag<4, PIPE_MTE3>(1);
    uint32_t ordinal = 0;
    for (uint64_t task = block; task < tasks; task += tiling_->coreNum, ++ordinal) {
        const auto g = DirectDenseGeometry(task);
        uint32_t bank = ordinal & 1;
        DirectDensePrepareGroupB(g, biasOffset, cachedBGroup, cachedBChannel);
        CrossCoreWaitFlag<4, PIPE_V>(bank);
        DirectDenseBias(g, biasOffset);
        if (!g.inputWidth) {
            LocalTensor<float> p(TPosition::VECIN, bank * pBytes, tiling_->baseM * tiling_->baseN);
            Duplicate(p, 0.0f, p.GetSize());
            PipeBarrier<PIPE_V>();
        }
        DirectDenseEpilogue(g, 0U, bank * pBytes, 2 * pBytes + bank * yBytes, biasOffset);
        DirectDenseStore(g, 2 * pBytes + bank * yBytes);
        CrossCoreSetFlag<4, PIPE_MTE3>(bank);
    }
}
__aicore__ inline void DirectDenseDualVector(uint32_t block)
{
    const uint32_t pBytes = tiling_->baseM * tiling_->baseN * 4;
    const uint32_t yBytes = DirectDenseAlign(tiling_->singleCoreCin * DirectDenseAlign(tiling_->singleCoreM) * 2, 32);
    const uint32_t biasOffset = 2 * pBytes + 2 * yBytes;
    const uint32_t lane = GetSubBlockIdx();
    auto g = DirectDenseGeometry(block);
    CrossCoreSetFlag<4, PIPE_MTE3>(0);
    CrossCoreSetFlag<4, PIPE_MTE3>(1);
    if (!lane) {
        uint32_t cachedBGroup = tiling_->oriGroup, cachedBChannel = tiling_->cin;
        DirectDensePrepareGroupB(g, biasOffset, cachedBGroup, cachedBChannel);
    }
    // B uses the full unsplit group; each lane offsets only its bias/output slice.
    const uint32_t half = (g.channelCount + 1U) / 2U, cBase = lane ? half : 0U;
    g.channelCount = lane ? g.channelCount - half : half;
    g.channelStart += cBase;
    CrossCoreWaitFlag<4, PIPE_V>(0);
    if (g.channelCount) {
        DirectDenseBias(g, biasOffset);
        if (!g.inputWidth) {
            LocalTensor<float> p(TPosition::VECIN, 0, tiling_->baseM * tiling_->baseN);
            Duplicate(p, 0.0f, p.GetSize());
            PipeBarrier<PIPE_V>();
        }
        DirectDenseEpilogue(g, cBase, 0, 2 * pBytes, biasOffset);
    }
    if (lane) {
        CrossCoreWaitFlag<4, PIPE_MTE3>(2);
    }
    if (g.channelCount) {
        DirectDenseStore(g, 2 * pBytes);
    }
    CrossCoreSetFlag<4, PIPE_MTE3>(0);
    if (!lane) {
        CrossCoreSetFlag<4, PIPE_MTE3>(2);
    }
}
__aicore__ inline bool DirectDenseGroupsValid() const
{
    if (tiling_->enlarge == 1U) {
        return true;
    }
    // Host enforces the actual platform resources. Check the packed wire before any flags.
    if (tiling_->cout > 768U || tiling_->cin > 768U || tiling_->oriGroup > 768U || tiling_->strideW > 64U ||
        tiling_->dilationW != 1U) {
        return false;
    }
    const uint64_t ci = tiling_->cout / tiling_->oriGroup, co = tiling_->cin / tiling_->oriGroup;
    const uint64_t c = tiling_->enlarge * co;
    const uint64_t k = DirectDenseAlign(tiling_->enlarge * ci), n = tiling_->baseN;
    const uint64_t m = tiling_->baseM, w = tiling_->singleCoreM, k0 = tiling_->baseK;
    if (c * tiling_->wk > 1024U || n != DirectDenseAlign(c * tiling_->wk) || tiling_->singleCoreCin != c ||
        tiling_->kValueSegment != k || tiling_->singleCoreCout != k || tiling_->nDim != 1U ||
        tiling_->reserved[2] != 3U || tiling_->al1Pbuffer != 1U || tiling_->bl1Pbuffer != 1U || k0 == 0U ||
        k0 % 16U != 0U || k % k0 != 0U || uint64_t(tiling_->stepKa) * k0 != k || uint64_t(tiling_->stepKb) * k0 != k ||
        m == 0U || m > 16384U || m % 16U != 0U || w > 65520U || k * n > UINT16_MAX || n * 15U + 7U > UINT16_MAX ||
        tiling_->group != tiling_->groupDim || tiling_->cinG != c || tiling_->coutG != tiling_->enlarge * ci ||
        tiling_->cin1G != (c + 15U) / 16U || tiling_->cout1G != (tiling_->enlarge * ci + 15U) / 16U ||
        tiling_->singleCoreGroup != 1U || ci * n + co * tiling_->wk >= (1U << 20U)) {
        return false;
    }
    const uint64_t ub = 2U * DirectDenseAlign(4U * m * n, 32U) +
                        2U * DirectDenseAlign(2U * c * DirectDenseAlign(w), 32U) + DirectDenseAlign(4U * c, 32U) +
                        2U * DirectDenseAlign(2U * k * n, 32U) + 256U;
    return ub <= 253952U && 2U * (m + n) * k <= 524288U && 4U * m * k0 <= 65536U && 4U * n * k0 <= 65536U &&
           4U * m * n <= 262144U;
}
template <bool dualAiv>
__aicore__ inline void DirectDenseProcess()
{
    const uint32_t block = GetAicBlockIdx();
    const uint64_t tasks = DirectDenseTasks();
    if (!tasks || !tiling_->coreNum || block >= tiling_->coreNum || block >= tasks || !tiling_->oriGroup ||
        !tiling_->enlarge || tiling_->enlarge > MinU32(16U, tiling_->oriGroup) ||
        tiling_->groupDim != (uint64_t(tiling_->oriGroup) + tiling_->enlarge - 1U) / tiling_->enlarge ||
        tiling_->cout % tiling_->oriGroup != 0U || tiling_->cin % tiling_->oriGroup != 0U || !tiling_->singleCoreCin ||
        !tiling_->singleCoreM || !tiling_->cout || !tiling_->cin || !tiling_->wo || !tiling_->wi || !tiling_->wk ||
        !tiling_->strideW || !tiling_->dilationW) {
        return;
    }
    const uint64_t co = uint64_t(tiling_->cin / tiling_->oriGroup) * tiling_->enlarge;
    if (tiling_->mDim != (uint64_t(tiling_->wi) + tiling_->singleCoreM - 1U) / tiling_->singleCoreM ||
        tiling_->nDim != (co + tiling_->singleCoreCin - 1U) / tiling_->singleCoreCin || !DirectDenseGroupsValid()) {
        return;
    }
    if constexpr (dualAiv) {
        // Both AIV lanes participate only when the complete batch/group work is one wave.
        if (tasks > tiling_->coreNum) {
            return;
        }
        if (block >= tasks) {
            return;
        }
    }
    if ASCEND_IS_AIC_SCALAR {
        DirectDenseCube<dualAiv>(block);
    }
    if ASCEND_IS_AIV_SCALAR {
        if constexpr (dualAiv) {
            DirectDenseDualVector(block);
        } else {
            if (GetSubBlockIdx() != 0U) {
                return;
            }
            DirectDenseVector(block);
        }
    }
}

#endif // CONV3D_BP_INPUT_SUB_FUNC_POLYPHASE_DIRECT_DENSE_H
