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
 * \file flat_quant.h
 * \brief FlatQuant arch51 kernel (5162 MIX core, basic_api only).
 *        Design & verified hardware contracts: 5162_pr/flat_quant_5162/docs/5162_flatquant_算子方案设计.md
 */
#ifndef FLAT_QUANT_ARCH51_H
#define FLAT_QUANT_ARCH51_H

#include "kernel_operator.h"

namespace FlatQuantNS {
using namespace AscendC;

constexpr uint32_t FQ_FRAC = 16;                 // fractal edge M0/N0/K0 for f16 (C0 = 32B)
constexpr uint32_t FQ_FRAC_ELE = 256;            // elements per 16x16 f16 fractal
constexpr uint32_t FQ_FRAC_BYTES = 512;          // bytes per 16x16 f16 fractal
constexpr uint64_t FQ_L1_ALIGN = 512;            // L1 region alignment, one fractal
constexpr uint32_t FQ_SLICE = 2048;              // quant slice elements (s8 UB 双缓冲 2×2KB)
constexpr uint32_t FQ_FPC_SHIFT = 42;            // f16f16 fixed point shift (frac pos 58 - width 16)
constexpr uint64_t FQ_DEQ_SCALE = 0x37800000ULL; // 2^-16, paired with shiftValue=42
constexpr uint32_t FQ_N_CHUNK = 32;              // max N per s32-output MmadFix (empirical limit)
constexpr uint32_t FQ_N_CHUNK_T = 16;            // round2 (transpose load) N-chunk: single n1' plane
constexpr uint64_t FQ_L0B_SLOT = 8 * 1024;       // L0B ping-pong slot (chunk <= 32*32*2B = 2KB)
constexpr uint64_t FQ_BLK32 = 32;                // C0 block bytes
constexpr uint32_t FQ_F32_PER_REG = 8;           // VL(32B) / sizeof(float)
constexpr uint32_t FQ_H_PER_REG = 16;            // VL(32B) / sizeof(half)

constexpr FixpipeConfig FQ_CFG_ROW_MAJOR_UB = {CO2Layout::ROW_MAJOR, true};

__aicore__ inline void FqQuantSlice(__ubuf__ int8_t* dst, __ubuf__ half* src, __ubuf__ half* recipH,
                                    const uint32_t calCount)
{
    static constexpr Reg::CastTrait H2S8 = {Reg::RegLayout::ZERO, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
                                            RoundMode::CAST_NONE};
    __VEC_SCOPE__
    {
        const uint16_t repsH = static_cast<uint16_t>((calCount + FQ_H_PER_REG - 1) / FQ_H_PER_REG);
        Reg::RegTensor<half> hReg, recipReg;
        Reg::RegTensor<int8_t> s8Reg;
        Reg::MaskReg pregH = Reg::CreateMask<half, Reg::MaskPattern::ALL>();
        Reg::LoadAlign<half, Reg::LoadDist::DIST_BRC_B16>(recipReg, recipH); // lane0 广播，循环外一次
        for (uint16_t j = 0; j < repsH; ++j) {
            Reg::LoadAlign(hReg, src + j * FQ_H_PER_REG);
            Reg::Mul(hReg, hReg, recipReg, pregH);
            Reg::Cast<int8_t, half, H2S8>(s8Reg, hReg, pregH);
            Reg::StoreAlign<int8_t, Reg::StoreDist::DIST_PACK_B16>(dst + j * FQ_H_PER_REG, s8Reg, pregH);
        }
    }
}

__aicore__ inline void FqTokenCoeff(__ubuf__ half* xSrc, uint32_t cnt, __ubuf__ half* recipHOut,
                                    __ubuf__ float* scaleSlot, float tmoc, float cotm)
{
    static constexpr Reg::CastTrait H2F = {Reg::RegLayout::ZERO, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
                                           RoundMode::CAST_NONE};
    static constexpr Reg::CastTrait F2H_SAT = {Reg::RegLayout::ZERO, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
                                               RoundMode::CAST_NONE};
    __VEC_SCOPE__
    {
        Reg::RegTensor<half> xReg, absReg, maxAcc, epsReg;
        Reg::MaskReg pregH = Reg::CreateMask<half, Reg::MaskPattern::ALL>();
        uint32_t sregF = FQ_F32_PER_REG;
        Reg::MaskReg pregF = Reg::UpdateMask<float>(sregF);
        Reg::Duplicate(maxAcc, static_cast<half>(0.0f));
        const uint16_t reps = static_cast<uint16_t>(cnt / FQ_H_PER_REG);
        for (uint16_t i = 0; i < reps; ++i) {
            Reg::LoadAlign(xReg, xSrc + i * FQ_H_PER_REG);
            Reg::Abs(absReg, xReg, pregH);
            Reg::Max(maxAcc, maxAcc, absReg, pregH);
        }
        Reg::Reduce<Reg::ReduceType::MAX>(maxAcc, maxAcc, pregH);
        // scale = raw maxv × cotm（钳位前算，lane0 有效值）
        Reg::RegTensor<float> fReg, scaleReg;
        Reg::Cast<float, half, H2F>(fReg, maxAcc, pregF);
        Reg::Muls(scaleReg, fReg, cotm, pregF);
        Reg::StoreAlign(scaleSlot, scaleReg, pregF);
        // recip = tmoc / max(maxv, 2^-24) → 饱和 f16（lane0 经 BRC_B16 供量化链消费）
        Reg::Duplicate(epsReg, static_cast<half>(5.9604644775390625e-8f)); // 2^-24 = f16 最小次正规数
        Reg::Max(maxAcc, maxAcc, epsReg, pregH);
        Reg::Cast<float, half, H2F>(fReg, maxAcc, pregF);
        Reg::RegTensor<float> tmocReg, recipReg;
        Reg::Duplicate(tmocReg, tmoc);
        Reg::Div(recipReg, tmocReg, fReg, pregF);
        Reg::RegTensor<half> recipHReg;
        Reg::Cast<half, float, F2H_SAT>(recipHReg, recipReg, pregF);
        Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(recipHOut, recipHReg, pregF);
    }
}

// ND[rows,cols] -> A 格式 NZ（K1 外/M1 内）：ndNum=K 切片数，切片内 m1 分形连续。
__aicore__ inline void FqSetNd2NzAFormat(Nd2NzParams& p, uint32_t rows, uint32_t cols)
{
    p.ndNum = static_cast<uint16_t>(cols / FQ_FRAC);
    p.nValue = static_cast<uint16_t>(rows);
    p.dValue = FQ_FRAC;
    p.srcNdMatrixStride = FQ_FRAC; // elements between k slices
    p.srcDValue = cols;            // GM row stride, elements
    p.dstNzC0Stride = static_cast<uint16_t>(rows);
    p.dstNzNStride = 1;                   // m1 fractals contiguous
    p.dstNzMatrixStride = FQ_FRAC * rows; // per k1 slice footprint, elements
}

// MmadFix 控制字拼装（FlatQuant / FlatQuantDecode 共用）
__aicore__ inline MmadFixBitModeParams FqMakeCfg(uint32_t n, bool initVal, bool deqF16)
{
    MmadFixParams p;
    p.n = static_cast<uint16_t>(n);
    p.biasMatrixInitVal = initVal;
    p.biasMatrixBroadcast = false;
    p.biasS32Enable = false;
    if (deqF16) {
        p.preQuantMode = pre_quant_t::DEQF16_Scalar;
        p.postProcHalfEnable = true;
    }
    return MmadFixBitModeParams(p);
}

class FlatQuant {
public:
    static constexpr uint64_t Al(uint64_t bytes) { return (bytes + FQ_L1_ALIGN - 1) / FQ_L1_ALIGN * FQ_L1_ALIGN; }

    struct ChainGeo {
        uint32_t m = 0;         // A 矩阵行数（两轮均 = n1）
        uint32_t kChunk = 0;    // 单轮 K 宽
        uint32_t rounds = 0;    // K 分轮数
        uint32_t nFull = 0;     // 满尺寸 N 分块数
        uint32_t tail = 0;      // 尾块宽度（0 = 无；round2 恒 0）
        uint64_t aStepB = 0;    // 每轮 A 源步进（字节）
        uint64_t wRStepB = 0;   // 每轮 W 源步进（字节）
        uint64_t wQFullB = 0;   // 每个满 N 分块的 W 源步进（字节）
        uint64_t s32PlaneB = 0; // C s32 平面跨距（字节）
        uint64_t f16PlaneB = 0; // C f16 平面跨距（字节）
        uint64_t fmOff = 0;     // ↓ 以下按调用点由 MakeChainRun 现算：A 源 L1 偏移
        uint64_t wOff = 0;      // W 源 L1 偏移
        uint64_t outOff = 0;    // C 目标 L1 偏移
        uint64_t accOff0 = 0;   // s32 累加器乒乓槽 0
        uint64_t accOff1 = 0;   // s32 累加器乒乓槽 1
    };

    // 几何取值统一为 tiling_-> 派生表达式：静态编译（CONST_TILING）下 tiling 实例为
    // static constexpr，全链折叠为立即数；动态编译下为运行期值（不逃逸，SSA 提升后无栈往返）。
    __aicore__ inline uint32_t N1() const { return static_cast<uint32_t>(tiling_->n1); }
    __aicore__ inline uint32_t N2() const { return static_cast<uint32_t>(tiling_->n2); }
    __aicore__ inline uint32_t Cnt() const { return N1() * N2(); }
    __aicore__ inline uint32_t Slice() const
    {
        const uint32_t c = Cnt();
        return (c < FQ_SLICE) ? c : FQ_SLICE;
    }
    __aicore__ inline uint32_t Kc1() const { return static_cast<uint32_t>(tiling_->kChunk1); }
    __aicore__ inline uint32_t Kc2() const { return static_cast<uint32_t>(tiling_->kChunk2); }
    __aicore__ inline uint64_t OffP1() const { return 0; }
    __aicore__ inline uint64_t OffP2() const { return Al(2ULL * N1() * N1()); }
    __aicore__ inline uint64_t OffX(uint32_t i) const
    {
        const uint64_t b = Al(OffP2() + 2ULL * N2() * N2());
        return (i == 0) ? b : b + 2ULL * Cnt();
    }
    __aicore__ inline uint64_t OffTmp(uint32_t i) const
    {
        const uint64_t b = Al(OffX(1) + 2ULL * Cnt());
        return (i == 0) ? b : b + 2ULL * Cnt();
    }
    __aicore__ inline uint64_t OffAcc(uint32_t i) const
    {
        const uint64_t b = Al(OffTmp(1) + 2ULL * Cnt());
        return (i == 0) ? b : b + 4ULL * Cnt();
    }
    __aicore__ inline uint64_t OffXpp(uint32_t i) const
    {
        const uint64_t b = Al(OffAcc(1) + 4ULL * Cnt());
        return (i == 0) ? b : b + 2ULL * Cnt();
    }

    template <bool R2>
    __aicore__ inline ChainGeo MakeChainRun(uint32_t srcIdx, uint32_t outIdx) const
    {
        ChainGeo g;
        const uint32_t n1 = N1();
        const uint32_t n2 = N2();
        const uint32_t kc = R2 ? Kc2() : Kc1();
        const uint32_t kcF = kc / FQ_FRAC;
        g.m = n1;
        g.kChunk = kc;
        if constexpr (R2) {
            // round2：A=P1[n1,n1] × W=Tmp[n1,n2]（转置装载，N 分块固定 16、恒无尾块）
            g.rounds = n1 / kc;
            g.nFull = n2 / FQ_N_CHUNK_T;
            g.tail = 0;
            g.aStepB = (uint64_t)kcF * (n1 / FQ_FRAC) * FQ_FRAC_BYTES;
            g.wRStepB = (uint64_t)kcF * FQ_FRAC_BYTES;
            g.wQFullB = (uint64_t)(n1 / FQ_FRAC) * FQ_FRAC_BYTES;
        } else {
            // round1：A=X[n1,n2] × W=P2[n2,n2]（正装，N 分块 ≤32 列，可能有尾块）
            const uint32_t nFull = n2 / FQ_N_CHUNK;
            g.rounds = n2 / kc;
            g.nFull = nFull;
            g.tail = n2 - nFull * FQ_N_CHUNK;
            g.aStepB = (uint64_t)kcF * (n1 / FQ_FRAC) * FQ_FRAC_BYTES;
            g.wRStepB = (uint64_t)kcF * (n2 / FQ_FRAC) * FQ_FRAC_BYTES;
            g.wQFullB = (uint64_t)(FQ_N_CHUNK / FQ_FRAC) * FQ_FRAC_BYTES;
        }
        g.s32PlaneB = 2ULL * n1 * FQ_BLK32;
        g.f16PlaneB = 1ULL * n1 * FQ_BLK32;
        g.fmOff = R2 ? OffP1() : OffX(srcIdx);           // A 源：round1=X 槽，round2=P1
        g.wOff = R2 ? OffTmp(srcIdx) : OffP2();          // W 源：round1=P2，round2=Tmp 槽
        g.outOff = R2 ? OffXpp(outIdx) : OffTmp(outIdx); // C 目标：round1=Tmp，round2=Xpp
        g.accOff0 = OffAcc(0);
        g.accOff1 = OffAcc(1);
        return g;
    }

    __aicore__ inline FlatQuant() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR p1, GM_ADDR p2, GM_ADDR out, GM_ADDR qscale,
                                const FlatQuantArch51TilingData* tiling)
    {
        tiling_ = tiling;

        xGM_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x));
        p1GM_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(p1));
        p2GM_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(p2));
        outGM_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(out));
        qsGM_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(qscale));

        BuildLoadParams(N1(), N2());
        const uint32_t n1Tail = BuildRoundDescriptors();
        BuildMmadConfigs(n1Tail);

        const uint32_t cnt = Cnt();
        const uint32_t slice = Slice();
        const uint32_t xOff = 2 * cnt;
        const uint32_t recipOff = xOff;
        const uint32_t s8Off = recipOff + FQ_F32_PER_REG * 2;
        const uint32_t scaleOff = s8Off + slice;
        const uint32_t ubEle = scaleOff + 2 * (FQ_F32_PER_REG * 2);

        LocalTensor<half> base(TPosition::VECCALC, 0, ubEle);
        xUb_[0] = base;
        xUb_[1] = base[cnt];
        recipHUb_ = base[recipOff];
        s8Ub_[0] = base[s8Off].template ReinterpretCast<int8_t>();
        s8Ub_[1] = base[s8Off + slice / 2].template ReinterpretCast<int8_t>();
        scaleSlotUb_ = base[scaleOff].template ReinterpretCast<float>();

        eMte2Mte1_ = static_cast<event_t>(AllocMutexID());    // MTE2→MTE1：P 矩阵装载
        eMte2M_ = static_cast<event_t>(AllocMutexID());       // MTE2→M：X tile 装载
        eMMte1Chain_ = static_cast<event_t>(AllocMutexID());  // M→MTE1：round1→round2
        eMMte1L0b_[0] = static_cast<event_t>(AllocMutexID()); // MTE1↔M：L0B[0] 乒乓
        eMMte1L0b_[1] = static_cast<event_t>(AllocMutexID()); // MTE1↔M：L0B[1] 乒乓
        eMFix_ = static_cast<event_t>(AllocMutexID());        // M→FIX：round2→Fixpipe
        eFixV_[0] = static_cast<event_t>(AllocMutexID());     // FIX↔V：xUb_[0] 所有权
        eFixV_[1] = static_cast<event_t>(AllocMutexID());     // FIX↔V：xUb_[1] 所有权
        eVMte3_[0] = static_cast<event_t>(AllocMutexID());    // V↔MTE3：s8Ub_[0] 乒乓
        eVMte3_[1] = static_cast<event_t>(AllocMutexID());    // V↔MTE3：s8Ub_[1] 乒乓
        eSc_[0] = static_cast<event_t>(AllocMutexID()); // V↔MTE3：scale 槽[0] 乒乓（per-token DataCopyPad 直写 GM）
        eSc_[1] = static_cast<event_t>(AllocMutexID()); // V↔MTE3：scale 槽[1] 乒乓
    }

    __aicore__ inline void Process()
    {
        const uint64_t tokStart = static_cast<uint64_t>(GetBlockIdx()) * tiling_->tokensPerCore;
        if (tokStart >= tiling_->totalTokens) {
            return;
        }
        uint64_t tokEnd = tokStart + tiling_->tokensPerCore;
        if (tokEnd > tiling_->totalTokens) {
            tokEnd = tiling_->totalTokens;
        }

        Mutex::Lock<PIPE_MTE2>(eMte2Mte1_);
        Mutex::Lock<PIPE_MTE2>(eMte2M_);
        LoadPMatrices();
        Mutex::Unlock<PIPE_MTE2>(eMte2Mte1_);
        Mutex::Unlock<PIPE_MTE2>(eMte2M_);

        Mutex::Lock<PIPE_MTE1>(eMte2Mte1_);
        Mutex::Lock<PIPE_M>(eMte2M_);
        FixPipeConfigParams fpc;
        fpc.shiftValue = FQ_FPC_SHIFT;
        SetFixPipeConfig(fpc);
        SetFixpipePreQuantFlag(FQ_DEQ_SCALE);
        SetMatrixPara(mp1_);
        Mutex::Unlock<PIPE_M>(eMte2M_);

        Mutex::Lock<PIPE_MTE2>(eMte2M_);
        LoadXTile(tokStart, 0);
        Mutex::Unlock<PIPE_MTE2>(eMte2M_);

        Mutex::Lock<PIPE_M>(eMte2M_);
        Mutex::Lock<PIPE_M>(eMMte1Chain_);
        MmChain<false>(0, 0);
        Mutex::Unlock<PIPE_M>(eMte2M_);
        Mutex::Unlock<PIPE_M>(eMMte1Chain_);

        Mutex::Lock<PIPE_MTE1>(eMMte1Chain_);
        Mutex::Lock<PIPE_M>(eMFix_);
        MmChain<true>(0, 0);
        Mutex::Unlock<PIPE_M>(eMFix_);
        Mutex::Unlock<PIPE_MTE1>(eMMte1Chain_);

        for (uint64_t t = tokStart; t < tokEnd; ++t) {
            const uint32_t par = static_cast<uint32_t>((t - tokStart) & 1);
            Mutex::Lock<PIPE_FIX>(eMFix_);
            Mutex::Lock<PIPE_FIX>(eFixV_[par]);
            FixpipeToUb(par);
            Mutex::Unlock<PIPE_FIX>(eFixV_[par]);
            Mutex::Unlock<PIPE_FIX>(eMFix_);

            if (t + 1 < tokEnd) {
                const uint32_t npar = par ^ 1;
                Mutex::Lock<PIPE_MTE2>(eMte2M_);
                LoadXTile(t + 1, npar);
                Mutex::Unlock<PIPE_MTE2>(eMte2M_);
                Mutex::Lock<PIPE_M>(eMte2M_);
                Mutex::Lock<PIPE_M>(eMMte1Chain_);
                MmChain<false>(npar, npar);
                Mutex::Unlock<PIPE_M>(eMte2M_);
                Mutex::Unlock<PIPE_M>(eMMte1Chain_);
                Mutex::Lock<PIPE_MTE1>(eMMte1Chain_);
                Mutex::Lock<PIPE_M>(eMFix_);
                MmChain<true>(npar, npar);
                Mutex::Unlock<PIPE_M>(eMFix_);
                Mutex::Unlock<PIPE_MTE1>(eMMte1Chain_);
            }

            Mutex::Lock<PIPE_V>(eFixV_[par]);
            QuantToken(t, par);
            Mutex::Unlock<PIPE_V>(eFixV_[par]);
        }
        Mutex::Unlock<PIPE_MTE1>(eMte2Mte1_);
        PipeBarrier<PIPE_ALL>();
        ReleaseBufIds();
    }

    __aicore__ inline void ReleaseBufIds()
    {
        ReleaseMutexID(eMte2Mte1_);
        ReleaseMutexID(eMte2M_);
        ReleaseMutexID(eMMte1Chain_);
        ReleaseMutexID(eMMte1L0b_[0]);
        ReleaseMutexID(eMMte1L0b_[1]);
        ReleaseMutexID(eMFix_);
        ReleaseMutexID(eFixV_[0]);
        ReleaseMutexID(eFixV_[1]);
        ReleaseMutexID(eVMte3_[0]);
        ReleaseMutexID(eVMte3_[1]);
        ReleaseMutexID(eSc_[0]);
        ReleaseMutexID(eSc_[1]);
    }

private:
    __aicore__ inline void BuildLoadParams(const uint32_t n1, const uint32_t n2)
    {
        FqSetNd2NzAFormat(ndX_, n1, n2);
        FqSetNd2NzAFormat(ndP1_, n1, n1);

        dnP2_.dnNum = 1;
        dnP2_.nValue = static_cast<uint16_t>(n2);
        dnP2_.dValue = n2;
        dnP2_.srcDnMatrixStride = 0;
        dnP2_.srcDValue = n2;
        dnP2_.dstNzC0Stride = static_cast<uint16_t>(n2);
        dnP2_.dstNzNStride = 1;
        dnP2_.dstNzMatrixStride = 0;
        fpOut_ = FixpipeParamsV516(static_cast<uint16_t>(n2), static_cast<uint16_t>(n1), static_cast<uint16_t>(n1),
                                   static_cast<uint32_t>(n2));
    }

    // 返回 round1 尾块宽度，供 BuildMmadConfigs 预编码尾部控制字。
    __aicore__ inline uint32_t BuildRoundDescriptors()
    {
        const uint32_t n1 = N1();
        const uint32_t n2 = N2();
        const uint32_t kc1 = Kc1();
        const uint32_t kc2 = Kc2();
        const uint32_t kcF1 = kc1 / FQ_FRAC;           // round1 每轮 k 分形数
        const uint32_t kcF2 = kc2 / FQ_FRAC;           // round2 每轮 k 分形数
        const uint32_t ncFullF = FQ_N_CHUNK / FQ_FRAC; // 满 N 分块的分形数
        const uint32_t wPlaneF1 = n2 / FQ_FRAC;        // round1 W 源平面跨距（分形）
        const uint32_t wPlaneF2 = n1 / FQ_FRAC;        // round2 W 源平面跨距（分形）

        ld1Full_ = LoadData2DParamsV2(0, 0, static_cast<uint16_t>(ncFullF), static_cast<uint16_t>(kcF1),
                                      static_cast<int32_t>(wPlaneF1), static_cast<uint16_t>(ncFullF), false, 0);
        // 转置装载 dstStride 必须为 1（取 kcF 会在分形间留洞）
        ld2_ = LoadData2DParamsV2(0, 0, static_cast<uint16_t>(kcF2), 1, static_cast<int32_t>(wPlaneF2), 1, true, 0);

        // 描述符按需构造（静态编译下条件折叠，死描述符零指令；不赌 DCE）
        const bool multi = (n2 / kc1) > 1 || (n1 / kc2) > 1; // 任一轮多轮才需要 s32 步长字
        if (multi) {
            strideS32_ = MmadStrideParaParams(static_cast<uint16_t>(n1), static_cast<uint16_t>(2 * n1));
        }
        strideF16_ = MmadStrideParaParams(static_cast<uint16_t>(n1), static_cast<uint16_t>(n1));
        mp1_ = MatrixParaParams(static_cast<uint16_t>(n1), static_cast<uint16_t>(kc1), 0);
        if (kc1 != kc2) { // 仅 kc 不同才重发 SetMatrixPara（见 MmChainT）
            mp2_ = MatrixParaParams(static_cast<uint16_t>(n1), static_cast<uint16_t>(kc2), 0);
        }

        const uint32_t nFull1 = n2 / FQ_N_CHUNK;
        const uint32_t tail = n2 - nFull1 * FQ_N_CHUNK;
        if (tail != 0) {
            ld1Tail_ = LoadData2DParamsV2(0, 0, 1, static_cast<uint16_t>(kcF1), static_cast<int32_t>(wPlaneF1), 1,
                                          false, 0);
        }
        return tail;
    }

    __aicore__ inline void BuildMmadConfigs(const uint32_t n1Tail)
    {
        const uint32_t n1Full = FQ_N_CHUNK;
        const uint32_t n2Full = FQ_N_CHUNK_T;
        // 控制字按需构造：单轮形态只用 Single（First/Mid/Last 仅在多轮时被 MmChainT 引用）
        const bool multi1 = (N2() / Kc1()) > 1;
        const bool multi2 = (N1() / Kc2()) > 1;
        p1Single_ = FqMakeCfg(n1Full, true, true);
        if (multi1) {
            p1First_ = FqMakeCfg(n1Full, true, false);
            p1Mid_ = FqMakeCfg(n1Full, false, false);
            p1Last_ = FqMakeCfg(n1Full, false, true);
        }
        p2Single_ = FqMakeCfg(n2Full, true, true);
        if (multi2) {
            p2First_ = FqMakeCfg(n2Full, true, false);
            p2Mid_ = FqMakeCfg(n2Full, false, false);
            p2Last_ = FqMakeCfg(n2Full, false, true);
        }
        if (n1Tail != 0) {
            p1SingleT_ = FqMakeCfg(n1Tail, true, true);
            if (multi1) {
                p1FirstT_ = FqMakeCfg(n1Tail, true, false);
                p1MidT_ = FqMakeCfg(n1Tail, false, false);
                p1LastT_ = FqMakeCfg(n1Tail, false, true);
            }
        }
    }

    __aicore__ inline void LoadPMatrices()
    {
        LocalTensor<half> p1L1(TPosition::A1, OffP1(), N1() * N1());
        DataCopy(p1L1, p1GM_, ndP1_);
        LocalTensor<half> p2L1(TPosition::B1, OffP2(), N2() * N2());
        DataCopy(p2L1, p2GM_, dnP2_);
    }

    __aicore__ inline void LoadXTile(uint64_t t, uint32_t par)
    {
        LocalTensor<half> xL1(TPosition::A1, OffX(par), Cnt());
        DataCopy(xL1, xGM_[t * Cnt()], ndX_);
    }

    template <bool R2>
    __aicore__ inline void MmChain(uint32_t srcIdx, uint32_t outIdx)
    {
        if ((R2 ? (N1() / Kc2()) : (N2() / Kc1())) == 1) {
            MmChainT<R2, true>(srcIdx, outIdx);
        } else {
            MmChainT<R2, false>(srcIdx, outIdx);
        }
    }

    template <bool R2, bool SINGLE>
    __aicore__ inline void MmChainT(uint32_t srcIdx, uint32_t outIdx)
    {
        const ChainGeo g = MakeChainRun<R2>(srcIdx, outIdx);
        constexpr bool single = SINGLE;

        // mp1_=(n1,kc1) 与 mp2_=(n1,kc2) 仅 kc 不同；kc 相同则等值可跳过重发
        if (Kc1() != Kc2()) {
            SetMatrixPara(R2 ? mp2_ : mp1_);
        }

        SetMmadStridePara(single ? strideF16_ : strideS32_);

        const uint32_t nChunkFull = R2 ? FQ_N_CHUNK_T : FQ_N_CHUNK;
        const uint32_t mKChunk = g.m * g.kChunk;
        const uint32_t mNcFull = g.m * nChunkFull;
        const uint32_t mNcTail = g.m * g.tail;
        const uint32_t kcNcFull = g.kChunk * nChunkFull;
        const uint32_t kcNcTail = g.kChunk * g.tail;
        const uint64_t s32StepFull = static_cast<uint64_t>(nChunkFull / FQ_FRAC) * g.s32PlaneB;
        const uint64_t f16StepFull = static_cast<uint64_t>(nChunkFull / FQ_FRAC) * g.f16PlaneB;
        const uint64_t s32StepTail = static_cast<uint64_t>(g.tail / FQ_FRAC) * g.s32PlaneB;
        const uint64_t f16StepTail = static_cast<uint64_t>(g.tail / FQ_FRAC) * g.f16PlaneB;

        uint64_t wBase = g.wOff; // per-round W base (incremental)
        uint64_t aOff = g.fmOff; // per-round A offset (incremental)
        uint32_t ci = ciGlobal_;
        for (uint32_t r = 0; r < g.rounds; ++r) {
            const bool first = (r == 0);
            const bool last = (r == g.rounds - 1);
            if (last && !single) {
                SetMmadStridePara(strideF16_);
            }
            const uint64_t accPrev = ((r - 1) & 1) ? g.accOff1 : g.accOff0;
            const uint64_t accCur = (r & 1) ? g.accOff1 : g.accOff0;

            const MmadFixBitModeParams* cfgFull;
            const MmadFixBitModeParams* cfgTail;
            if (R2) {
                cfgFull = single ? &p2Single_ : (first ? &p2First_ : (last ? &p2Last_ : &p2Mid_));
                cfgTail = cfgFull;
            } else {
                cfgFull = single ? &p1Single_ : (first ? &p1First_ : (last ? &p1Last_ : &p1Mid_));
                cfgTail = single ? &p1SingleT_ : (first ? &p1FirstT_ : (last ? &p1LastT_ : &p1MidT_));
            }
            uint64_t wOffQ = wBase;
            uint64_t cOffS32 = 0;
            uint64_t cOffF16 = 0;

            for (uint32_t q = 0; q < g.nFull; ++q) {
                const uint32_t slot = ci & 1;
                Mutex::Lock<PIPE_MTE1>(eMMte1L0b_[slot]);
                LocalTensor<half> b2(TPosition::B2, slot * FQ_L0B_SLOT, kcNcFull);
                LocalTensor<half> wSrc(TPosition::B1, wOffQ, kcNcFull);
                LoadData(b2, wSrc, R2 ? ld2_ : ld1Full_);
                Mutex::Unlock<PIPE_MTE1>(eMMte1L0b_[slot]);

                Mutex::Lock<PIPE_M>(eMMte1L0b_[slot]);
                LocalTensor<half> a(TPosition::A1, aOff, mKChunk);
                if (single) {
                    LocalTensor<half> outL1(TPosition::C1, g.outOff + cOffF16, mNcFull);
                    MmadFix(outL1, a, b2, *cfgFull);
                } else {
                    // 多轮链的累加器跨轮依赖（bias 读前轮 C 写回、下轮覆写）必须显式开硬件
                    // 依赖链：Mmad 间可重叠执行，L0B 乒乓令牌不保护 acc（真机/camodel 竞争，
                    // PVModel 串行建模不可见）。链 id 按 acc 32 列粒度：round1 块 q → q&3；
                    // round2 16 列块 q' → (q'>>1)&3（与其 round1 列链对齐，nq≤8 恰用满 ID_0~3）。
                    MmadFixBitModeParams cfgDep = *cfgFull;
                    cfgDep.SetDependEnable(true);
                    cfgDep.SetInstrId(static_cast<instr_id_t>((R2 ? (q >> 1) : q) & 3));
                    if (first) {
                        LocalTensor<int32_t> acc(TPosition::C1, g.accOff0 + cOffS32, mNcFull);
                        MmadFix(acc, a, b2, cfgDep);
                    } else {
                        LocalTensor<int32_t> prev(TPosition::C1, accPrev + cOffS32, mNcFull);
                        if (last) {
                            LocalTensor<half> outL1(TPosition::C1, g.outOff + cOffF16, mNcFull);
                            MmadFix(outL1, a, b2, prev, cfgDep);
                        } else {
                            LocalTensor<int32_t> acc(TPosition::C1, accCur + cOffS32, mNcFull);
                            MmadFix(acc, a, b2, prev, cfgDep);
                        }
                    }
                }
                Mutex::Unlock<PIPE_M>(eMMte1L0b_[slot]);
                ++ci;
                wOffQ += g.wQFullB;
                cOffS32 += s32StepFull;
                cOffF16 += f16StepFull;
            }

            if (g.tail != 0) {
                const uint32_t slot = ci & 1;
                Mutex::Lock<PIPE_MTE1>(eMMte1L0b_[slot]);
                LocalTensor<half> b2(TPosition::B2, slot * FQ_L0B_SLOT, kcNcTail);
                LocalTensor<half> wSrc(TPosition::B1, wOffQ, kcNcTail);
                LoadData(b2, wSrc, ld1Tail_);
                Mutex::Unlock<PIPE_MTE1>(eMMte1L0b_[slot]);

                Mutex::Lock<PIPE_M>(eMMte1L0b_[slot]);
                LocalTensor<half> a(TPosition::A1, aOff, mKChunk);
                if (single) {
                    LocalTensor<half> outL1(TPosition::C1, g.outOff + cOffF16, mNcTail);
                    MmadFix(outL1, a, b2, *cfgTail);
                } else {
                    MmadFixBitModeParams cfgDep = *cfgTail; // 尾块（仅 round1）：链 id = nFull&3
                    cfgDep.SetDependEnable(true);
                    cfgDep.SetInstrId(static_cast<instr_id_t>(g.nFull & 3));
                    if (first) {
                        LocalTensor<int32_t> acc(TPosition::C1, g.accOff0 + cOffS32, mNcTail);
                        MmadFix(acc, a, b2, cfgDep);
                    } else {
                        LocalTensor<int32_t> prev(TPosition::C1, accPrev + cOffS32, mNcTail);
                        if (last) {
                            LocalTensor<half> outL1(TPosition::C1, g.outOff + cOffF16, mNcTail);
                            MmadFix(outL1, a, b2, prev, cfgDep);
                        } else {
                            LocalTensor<int32_t> acc(TPosition::C1, accCur + cOffS32, mNcTail);
                            MmadFix(acc, a, b2, prev, cfgDep);
                        }
                    }
                }
                Mutex::Unlock<PIPE_M>(eMMte1L0b_[slot]);
                ++ci;
                cOffS32 += s32StepTail;
                cOffF16 += f16StepTail;
            }
            wBase += g.wRStepB;
            aOff += g.aStepB;
        }
        ciGlobal_ = ci;
    }

    __aicore__ inline void FixpipeL1ToUb(uint64_t l1Off, uint32_t par)
    {
        LocalTensor<half> src(TPosition::C1, l1Off, Cnt());
        Fixpipe<half, half, FQ_CFG_ROW_MAJOR_UB>(xUb_[par], src, fpOut_);
    }

    __aicore__ inline void FixpipeToUb(uint32_t par) { FixpipeL1ToUb(OffXpp(par), par); }

    template <uint32_t BUF>
    __aicore__ inline void EmitQuantSlice(__ubuf__ int8_t* s8Ptr, __ubuf__ half* xSrc, __ubuf__ half* recipH,
                                          uint64_t outOff, uint32_t n)
    {
        Mutex::Lock<PIPE_V>(eVMte3_[BUF]);
        FqQuantSlice(s8Ptr, xSrc, recipH, n);
        Mutex::Unlock<PIPE_V>(eVMte3_[BUF]);
        Mutex::Lock<PIPE_MTE3>(eVMte3_[BUF]);
        DataCopy(outGM_[outOff], s8Ub_[BUF], n);
        Mutex::Unlock<PIPE_MTE3>(eVMte3_[BUF]);
    }

    __aicore__ inline void QuantToken(uint64_t t, uint32_t par)
    {
        const uint32_t cnt = Cnt();
        const uint32_t slice = Slice();
        __ubuf__ half* xBase = reinterpret_cast<__ubuf__ half*>(xUb_[par].GetPhyAddr());
        __ubuf__ half* recipHP = reinterpret_cast<__ubuf__ half*>(recipHUb_.GetPhyAddr());

        const uint32_t sp = static_cast<uint32_t>(t & 1);
        DataCopyExtParams scp;
        scp.blockCount = 1;
        scp.blockLen = sizeof(float);
        scp.srcStride = 0;
        scp.dstStride = 0;
        scp.rsv = 0;
        Mutex::Lock<PIPE_V>(eSc_[sp]);
        FqTokenCoeff(xBase, cnt, recipHP,
                     reinterpret_cast<__ubuf__ float*>(scaleSlotUb_[sp * FQ_F32_PER_REG].GetPhyAddr()),
                     tiling_->typeMaxOverClip, tiling_->clipOverTypeMax);
        Mutex::Unlock<PIPE_V>(eSc_[sp]);
        Mutex::Lock<PIPE_MTE3>(eSc_[sp]);
        DataCopyPad(qsGM_[t], scaleSlotUb_[sp * FQ_F32_PER_REG], scp);
        Mutex::Unlock<PIPE_MTE3>(eSc_[sp]);

        __ubuf__ int8_t* s8Ptr0 = reinterpret_cast<__ubuf__ int8_t*>(s8Ub_[0].GetPhyAddr());
        __ubuf__ int8_t* s8Ptr1 = reinterpret_cast<__ubuf__ int8_t*>(s8Ub_[1].GetPhyAddr());
        const uint64_t outBase = t * cnt;

        EmitQuantSlice<0>(s8Ptr0, xBase, recipHP, outBase, (cnt < slice) ? cnt : slice);
        uint32_t done = (cnt < slice) ? cnt : slice;
        while (done + 2 * slice <= cnt) {
            EmitQuantSlice<1>(s8Ptr1, xBase + done, recipHP, outBase + done, slice);
            done += slice;
            EmitQuantSlice<0>(s8Ptr0, xBase + done, recipHP, outBase + done, slice);
            done += slice;
        }
        if (done < cnt) {
            const uint32_t ns = cnt - done;
            if ((done / slice) & 1) {
                EmitQuantSlice<1>(s8Ptr1, xBase + done, recipHP, outBase + done, ns);
            } else {
                EmitQuantSlice<0>(s8Ptr0, xBase + done, recipHP, outBase + done, ns);
            }
        }
    }

    const FlatQuantArch51TilingData* tiling_ = nullptr;
    uint32_t ciGlobal_ = 0; // 全局 L0B chunk 序号：令牌乒乓槽位选择

    Nd2NzParams ndX_;
    Nd2NzParams ndP1_;
    Dn2NzParams dnP2_;
    LoadData2DParamsV2 ld1Full_;
    LoadData2DParamsV2 ld1Tail_;
    LoadData2DParamsV2 ld2_;
    FixpipeParamsV516 fpOut_;
    MmadStrideParaParams strideS32_;
    MmadStrideParaParams strideF16_;
    MatrixParaParams mp1_;
    MatrixParaParams mp2_;
    MmadFixBitModeParams p1First_;
    MmadFixBitModeParams p1Mid_;
    MmadFixBitModeParams p1Last_;
    MmadFixBitModeParams p1Single_;
    MmadFixBitModeParams p1FirstT_;
    MmadFixBitModeParams p1MidT_;
    MmadFixBitModeParams p1LastT_;
    MmadFixBitModeParams p1SingleT_;
    MmadFixBitModeParams p2First_;
    MmadFixBitModeParams p2Mid_;
    MmadFixBitModeParams p2Last_;
    MmadFixBitModeParams p2Single_;

    GlobalTensor<half> xGM_;
    GlobalTensor<half> p1GM_;
    GlobalTensor<half> p2GM_;
    GlobalTensor<int8_t> outGM_;
    GlobalTensor<float> qsGM_;
    LocalTensor<half> xUb_[2];
    LocalTensor<half> recipHUb_;
    LocalTensor<int8_t> s8Ub_[2];
    LocalTensor<float> scaleSlotUb_;

    event_t eMte2Mte1_;
    event_t eMte2M_;
    event_t eMMte1Chain_;
    event_t eMMte1L0b_[2];
    event_t eMFix_;
    event_t eFixV_[2];
    event_t eVMte3_[2];
    event_t eSc_[2];
};

} // namespace FlatQuantNS

#endif // FLAT_QUANT_ARCH51_H
