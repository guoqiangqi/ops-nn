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
 * \file conv_bp_input_sub_func_polyphase_general_depthwise.h
 * \brief General depthwise polyphase pipeline
 */

#ifndef CONV3D_BP_INPUT_SUB_FUNC_POLYPHASE_GENERAL_DEPTHWISE_H
#define CONV3D_BP_INPUT_SUB_FUNC_POLYPHASE_GENERAL_DEPTHWISE_H

struct GeneralDwWork {
    uint32_t co, nc, j, nj;
    int64_t origin;
};
__aicore__ inline GeneralDwWork GeneralDwGeometry(uint64_t task) const
{
    GeneralDwWork g;
    g.co = task / dwLayout_.mDim * 16U;
    g.nc = MinU32(16U, tiling_->cin - g.co);
    g.j = task % dwLayout_.mDim * tiling_->singleCoreM;
    g.nj = MinU32(tiling_->singleCoreM, dwLayout_.Jtotal - g.j);
    g.origin = int64_t(g.j) + dwLayout_.alphaMin;
    return g;
}
__simd_vf__ inline static void GeneralDwPackVf(__ubuf__ uint16_t* index, __ubuf__ T* raw, __ubuf__ T* nz, uint16_t q,
                                               uint16_t count)
{
    Reg::RegTensor<uint16_t> ix;
    Reg::RegTensor<T> value;
    auto mask = Reg::CreateMask<T, Reg::MaskPattern::ALL>();
    Reg::LoadAlign(ix, index);
    for (uint16_t t = 0; t < count; ++t) {
        uint32_t src = count - 1U - t, dst = uint32_t(t) * 256U;
        Reg::Gather<T, T, uint16_t>(value, raw + src, ix, mask);
        Reg::StoreAlign(nz + dst, value, mask);
        Reg::Gather<T, T, uint16_t>(value, raw + src + 128U * q, ix, mask);
        Reg::StoreAlign(nz + dst + 128U, value, mask);
    }
    Reg::Duplicate(value, T(0), mask);
    for (uint16_t t = count; t < q; ++t) {
        Reg::StoreAlign(nz + uint32_t(t) * 256U, value, mask);
        Reg::StoreAlign(nz + uint32_t(t) * 256U + 128U, value, mask);
    }
}
__aicore__ inline void GeneralDwPack(const GeneralDwWork& g, uint32_t phase, uint32_t offset)
{
    const GeneralDwPhase ph = GetGeneralDwPhase(phase);
    const uint32_t bytes = dwLayout_.phaseB1Bytes, els = bytes / 2U, q = dwLayout_.qmax;
    LocalTensor<T> raw(TPosition::VECIN, 0, els), nz(TPosition::VECIN, bytes, els);
    LocalTensor<uint16_t> index(TPosition::VECIN, 2U * bytes, 128U);
    Duplicate(raw, T(0), els);
    SetFlag<HardEvent::V_MTE2>(0);
    WaitFlag<HardEvent::V_MTE2>(0);
    if (ph.count) {
        NdDmaParams<T, 2> cp;
        cp.loopInfo.loopSize[0] = ph.count;
        cp.loopInfo.loopSrcStride[0] = dwLayout_.step;
        cp.loopInfo.loopDstStride[0] = 1;
        cp.loopInfo.loopSize[1] = g.nc;
        cp.loopInfo.loopSrcStride[1] = tiling_->wk;
        cp.loopInfo.loopDstStride[1] = 17U * q;
        DataCopy<T, 2, POLYPHASE_NDDMA_CONFIG>(raw, filterGm_[uint64_t(g.co) * tiling_->wk + ph.first], cp);
    }
    SetFlag<HardEvent::MTE2_V>(0);
    WaitFlag<HardEvent::MTE2_V>(0);
    SetFilterGatherIndex(index, q, 16U * q);
    GeneralDwPackVf((__ubuf__ uint16_t*)index.GetPhyAddr(), (__ubuf__ T*)raw.GetPhyAddr(), (__ubuf__ T*)nz.GetPhyAddr(),
                    q, ph.count);
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    LocalTensor<T> b1(TPosition::B1, offset, els);
    DataCopy(b1, nz, els);
    SetFlag<HardEvent::MTE3_V>(0);
    WaitFlag<HardEvent::MTE3_V>(0);
}
__aicore__ inline void GeneralDwLoadA(const GeneralDwWork& g)
{
    LocalTensor<T> a1(TPosition::A1, 0, dwLayout_.A1Bytes / 2U);
    Convolution3DBackpropFunc::PolyphaseZeroL1(a1);
    PipeBarrier<PIPE_MTE2>();
    const int64_t lo = g.origin > 0 ? g.origin : 0;
    const int64_t end = g.origin + int64_t(dwLayout_.H), hi = end < int64_t(tiling_->wo) ? end : tiling_->wo;
    if (hi > lo) {
        Dn2NzParams cp;
        cp.dnNum = 1;
        cp.nValue = hi - lo;
        cp.dValue = g.nc;
        cp.srcDnMatrixStride = tiling_->wo;
        cp.srcDValue = tiling_->wo;
        cp.dstNzMatrixStride = dwLayout_.H * 16U;
        cp.dstNzC0Stride = dwLayout_.H;
        cp.dstNzNStride = 1;
        DataCopy(a1[uint32_t(lo - g.origin) * 16U], dedyGm_[uint64_t(g.co) * tiling_->wo + lo], cp);
    }
    SetFlag<HardEvent::MTE2_MTE1>(7);
    WaitFlag<HardEvent::MTE2_MTE1>(7);
}
__aicore__ inline void GeneralDwCompute(uint32_t phase, uint32_t inner, uint32_t bOffset, uint32_t outBank,
                                        uint32_t outInner)
{
    const GeneralDwPhase ph = GetGeneralDwPhase(phase);
    const uint32_t m = tiling_->baseM, kTile = tiling_->baseK, kTotal = 16U * dwLayout_.qmax;
    LocalTensor<T> a1(TPosition::A1, 0, dwLayout_.A1Bytes / 2U),
        b1(TPosition::B1, bOffset, dwLayout_.phaseB1Bytes / 2U);
    LocalTensor<float> c0(TPosition::CO1, 0, m * 16U);
    SetFlag<HardEvent::M_MTE1>(0);
    SetFlag<HardEvent::M_MTE1>(1);
    WaitFlag<HardEvent::FIX_M>(0);
    for (uint32_t k = 0, ordinal = 0; k < kTotal; k += kTile, ++ordinal) {
        const event_t bank = static_cast<event_t>(ordinal & 1U);
        const uint32_t curK = MinU32(kTile, kTotal - k);
        LocalTensor<T> a2(TPosition::A2, uint32_t(bank) * dwLayout_.a2BankBytes, m * kTile);
        LocalTensor<T> b2(TPosition::B2, uint32_t(bank) * dwLayout_.b2BankBytes, 16U * kTile);
        WaitFlag<HardEvent::M_MTE1>(bank);
        LoadData3DParamsV2<T> l;
        l.filterH = 1;
        l.filterW = dwLayout_.qmax;
        l.filterSizeH = false;
        l.filterSizeW = false;
        l.dilationFilterH = 1;
        l.dilationFilterW = dwLayout_.deltaHw;
        l.channelSize = 16;
        l.l1H = 1;
        l.l1W = dwLayout_.H;
        l.padList[0] = 0;
        l.padList[1] = 0;
        l.padList[2] = 0;
        l.padList[3] = 0;
        l.strideH = 1;
        l.strideW = 1;
        l.mStartPt = inner + (ph.count ? ph.alpha - dwLayout_.alphaMin : 0);
        l.mExtension = m;
        l.kStartPt = k;
        l.kExtension = curK;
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
        z.srcStride = 1;
        z.mStep = 1;
        z.dstStride = 1;
        z.mStartPosition = 0;
        z.kStep = curK / 16U;
        z.kStartPosition = k / 16U;
        LoadData(b2, b1, z);
        SetFlag<HardEvent::MTE1_M>(bank);
        WaitFlag<HardEvent::MTE1_M>(bank);
        MmadParams mm;
        mm.m = m;
        mm.n = 16;
        mm.k = curK;
        mm.cmatrixInitVal = k == 0;
        mm.cmatrixSource = false;
        mm.isBias = false;
        Mmad(c0, a2, b2, mm);
        PipeBarrier<PIPE_M>();
        SetFlag<HardEvent::M_MTE1>(bank);
    }
    WaitFlag<HardEvent::M_MTE1>(0);
    WaitFlag<HardEvent::M_MTE1>(1);
    SetFlag<HardEvent::M_FIX>(0);
    WaitFlag<HardEvent::M_FIX>(0);
    const uint32_t base = outBank * dwLayout_.outputBankPitchBytes;
    const uint32_t ix = phase * 16U * dwLayout_.outputM + outInner;
    if (HasBias()) {
        LocalTensor<float> out(TPosition::VECIN, base + ix * 4U, 16U * dwLayout_.outputM);
        Convolution3DBackpropFunc::PolyphaseFixpipeToUb(out, c0, m, 16U, m, dwLayout_.outputM, QuantMode_t::NoQuant);
    } else {
        LocalTensor<T> out(TPosition::VECIN, base + ix * 2U, 16U * dwLayout_.outputM);
        Convolution3DBackpropFunc::PolyphaseFixpipeToUb(out, c0, m, 16U, m, dwLayout_.outputM, QuantMode_t::F322BF16);
    }
    SetFlag<HardEvent::FIX_M>(0);
}
__aicore__ inline void GeneralDwCube(uint32_t block)
{
    const uint32_t P = dwLayout_.phases;
    uint32_t round = 0, outOrdinal = 0, phaseOrdinal = 0;
    SeedAicProtocol();
    SetFlag<HardEvent::FIX_M>(0);
    SetFlag<HardEvent::MTE1_MTE2>(7);
    for (uint64_t task = block; task < dwLayout_.tasks; task += tiling_->coreNum, ++round) {
        const auto g = GeneralDwGeometry(task);
        WaitFlag<HardEvent::MTE1_MTE2>(7);
        GeneralDwLoadA(g);
        if (tiling_->enableFullLoad == 0U) {
            const uint32_t b = round & 1U;
            CrossCoreWaitFlag<4, PIPE_MTE1>(16U + b);
            for (uint32_t inner = 0; inner < g.nj; inner += tiling_->baseM, ++outOrdinal) {
                const uint32_t ob = outOrdinal & 1U;
                CrossCoreWaitFlag<4, PIPE_FIX>(ob);
                for (uint32_t p = 0; p < P; ++p)
                    GeneralDwCompute(p, inner,
                                     dwLayout_.A1Bytes + b * dwLayout_.b1BankBytes + p * dwLayout_.phaseB1Bytes,
                                     ob, 0);
                CrossCoreSetFlag<4, PIPE_FIX>(ob);
            }
            CrossCoreSetFlag<4, PIPE_MTE1>(16U + b);
        } else {
            const uint32_t ob = round & 1U;
            CrossCoreWaitFlag<4, PIPE_FIX>(ob);
            for (uint32_t p = 0; p < P; ++p, ++phaseOrdinal) {
                const uint32_t b = phaseOrdinal & 1U;
                CrossCoreWaitFlag<4, PIPE_MTE1>(16U + b);
                for (uint32_t inner = 0; inner < g.nj; inner += tiling_->baseM)
                    GeneralDwCompute(p, inner, dwLayout_.A1Bytes + b * dwLayout_.b1BankBytes, ob, inner);
                CrossCoreSetFlag<4, PIPE_MTE1>(16U + b);
            }
            CrossCoreSetFlag<4, PIPE_FIX>(ob);
        }
        SetFlag<HardEvent::MTE1_MTE2>(7);
    }
    WaitFlag<HardEvent::MTE1_MTE2>(7);
    WaitFlag<HardEvent::FIX_M>(0);
    DrainAicProtocol();
}
__aicore__ inline void GeneralDwPacker(uint32_t block)
{
    uint32_t ordinal = 0;
    bool valid[2] = {false, false};
    uint32_t co[2] = {0, 0}, nc[2] = {0, 0}, phase[2] = {0, 0};
    for (uint64_t task = block; task < dwLayout_.tasks; task += tiling_->coreNum) {
        const auto g = GeneralDwGeometry(task);
        const uint32_t transfers = tiling_->enableFullLoad == 0U ? 1U : dwLayout_.phases;
        for (uint32_t p = 0; p < transfers; ++p, ++ordinal) {
            const uint32_t b = ordinal & 1U;
            CrossCoreWaitFlag<4, PIPE_MTE3>(b);
            if (!valid[b] || co[b] != g.co || nc[b] != g.nc || phase[b] != p) {
                if (tiling_->enableFullLoad == 0U) {
                    for (uint32_t q = 0; q < dwLayout_.phases; ++q) {
                        GeneralDwPack(g, q,
                                      dwLayout_.A1Bytes + b * dwLayout_.b1BankBytes + q * dwLayout_.phaseB1Bytes);
                    }
                } else {
                    GeneralDwPack(g, p, dwLayout_.A1Bytes + b * dwLayout_.b1BankBytes);
                }
                valid[b] = true;
                co[b] = g.co;
                nc[b] = g.nc;
                phase[b] = p;
            }
            CrossCoreSetFlag<4, PIPE_MTE3>(b);
        }
    }
    CrossCoreWaitFlag<4, PIPE_MTE3>(0);
    CrossCoreWaitFlag<4, PIPE_MTE3>(1);
}
__aicore__ inline void GeneralDwOutput(const GeneralDwWork& g, uint32_t inner, uint32_t count, uint32_t bank)
{
    const uint32_t base = bank * dwLayout_.outputBankPitchBytes, O = dwLayout_.outputM, R = dwLayout_.rowElements;
    LocalTensor<T> src(TPosition::VECIN, base + dwLayout_.phaseBf16OffsetBytes, dwLayout_.phaseElements);
    LocalTensor<T> dst(TPosition::VECIN, base + dwLayout_.outputOffsetBytes, 16U * R);
    if (HasBias()) {
        LocalTensor<float> bias(TPosition::VECIN, base + dwLayout_.biasOffsetBytes, 16U),
            fp(TPosition::VECIN, base, dwLayout_.phaseElements);
        SetFlag<HardEvent::V_MTE2>(1);
        WaitFlag<HardEvent::V_MTE2>(1);
        DataCopyExtParams cp{1, g.nc * 4U, 0, 0, 0};
        DataCopyPadExtParams<float> pad{true, 0, 0, 0.0f};
        DataCopyPad(bias, biasGm_[g.co], cp, pad);
        SetFlag<HardEvent::MTE2_V>(1);
        WaitFlag<HardEvent::MTE2_V>(1);
        Convolution3DBackpropFunc::PolyphaseAddBiasCast(
            (__ubuf__ float*)fp.GetPhyAddr(), (__ubuf__ float*)bias.GetPhyAddr(), (__ubuf__ T*)src.GetPhyAddr(),
            dwLayout_.phases, g.nc, 16U, O);
    }
    if (tiling_->strideW == 2U && dwLayout_.phases == 2U) {
        Convolution3DBackpropFunc::InterleaveKernelSplitNormal<T>(
            (__ubuf__ T*)src.GetPhyAddr(), (__ubuf__ T*)src[16U * O].GetPhyAddr(), (__ubuf__ T*)dst.GetPhyAddr(),
            (__ubuf__ T*)dst[128U].GetPhyAddr(), 128U, 256U, 16U * O / 128U);
    } else if (tiling_->strideW != 2U) {
        LocalTensor<uint16_t> index(TPosition::VECIN, base + dwLayout_.indexOffsetBytes, R);
        for (uint32_t w = 0; w < R; ++w) {
            uint32_t p = w % tiling_->strideW, u = w / tiling_->strideW;
            index.SetValue(w, uint16_t(p < dwLayout_.phases && u < O ? p * 16U * O + u : 0U));
        }
        SetFlag<HardEvent::S_V>(0);
        WaitFlag<HardEvent::S_V>(0);
        Convolution3DBackpropFunc::GatherPhaseMajorToW<1U>(
            (__ubuf__ uint16_t*)index.GetPhyAddr(), (__ubuf__ T*)src.GetPhyAddr(),
            (__ubuf__ T*)dst.GetPhyAddr(), g.nc, O, R);
    }
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    const uint64_t w = uint64_t(g.j + inner) * tiling_->strideW;
    const uint32_t width = MinU32(uint64_t(count) * tiling_->strideW, tiling_->wi - w);
    DataCopyExtParams cp{1, width * 2U, 0, 0, 0};
    for (uint32_t c = 0; c < g.nc; ++c) {
        if (tiling_->strideW == 2U && dwLayout_.phases == 1U) {
            DataCopyPad(yGm_[uint64_t(g.co + c) * tiling_->wi + w], src[c * O], cp);
        } else {
            DataCopyPad(yGm_[uint64_t(g.co + c) * tiling_->wi + w], dst[c * R], cp);
        }
    }
}
__aicore__ inline void GeneralDwVector(uint32_t block)
{
    CrossCoreSetFlag<4, PIPE_MTE3>(0);
    CrossCoreSetFlag<4, PIPE_MTE3>(1);
    uint32_t ordinal = 0, round = 0;
    for (uint64_t task = block; task < dwLayout_.tasks; task += tiling_->coreNum, ++round) {
        const auto g = GeneralDwGeometry(task);
        if (tiling_->enableFullLoad == 0U) {
            for (uint32_t inner = 0; inner < g.nj; inner += tiling_->baseM, ++ordinal) {
                const uint32_t b = ordinal & 1U;
                CrossCoreWaitFlag<4, PIPE_V>(b);
                GeneralDwOutput(g, inner, MinU32(tiling_->baseM, g.nj - inner), b);
                CrossCoreSetFlag<4, PIPE_MTE3>(b);
            }
        } else {
            const uint32_t b = round & 1U;
            CrossCoreWaitFlag<4, PIPE_V>(b);
            GeneralDwOutput(g, 0, g.nj, b);
            CrossCoreSetFlag<4, PIPE_MTE3>(b);
        }
    }
}
__aicore__ inline void GeneralDepthwiseProcess()
{
    PrepareGeneralDwLayout();
    const uint32_t block = GetAicBlockIdx();
    if (block >= tiling_->coreNum) {
        return;
    }
    if ASCEND_IS_AIC_SCALAR {
        GeneralDwCube(block);
    }
    if ASCEND_IS_AIV_SCALAR {
        if (GetSubBlockIdx() == 0U) {
            GeneralDwVector(block);
        } else {
            GeneralDwPacker(block);
        }
    }
}

#endif // CONV3D_BP_INPUT_SUB_FUNC_POLYPHASE_GENERAL_DEPTHWISE_H
