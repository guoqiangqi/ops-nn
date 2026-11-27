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
 * \file flat_quant_decode.h
 * \brief FlatQuant arch51 decode 极简路径（tiling key 8：totalTokens==1 且 n1/n2 ≤ 32）。
 *        数值路径与通用路径（flat_quant.h）完全一致，仅流水线结构裁剪。
 */
#ifndef FLAT_QUANT_ARCH51_DECODE_H
#define FLAT_QUANT_ARCH51_DECODE_H

#include "flat_quant.h"

namespace FlatQuantNS {

// decode 前提（host tiling 保证）：单 token、n1/n2 ≤ 32 ⇒ kc1==n2、kc2==n1（两轮均单轮）、
// round1 单块（n2 ≤ 32）、单 slice（cnt ≤ 1024 < FQ_SLICE）。
// 线性流水：P/X 装载 → round1(X×P2→Tmp) → round2(P1×Tmp→Xpp，16 列分块) → Fixpipe
//          → 因子 VF → 量化 VF → scale/s8 DMA。
// 对比通用路径删除：token 循环、x''/s8/L0B 乒乓（单份缓冲）、s32 累加器区（单轮 f16 直出）、
// 深流水 prologue；令牌 12 → 7。L1 单份布局 [P1][P2][X][Tmp][Xpp]。
class FlatQuantDecode {
public:
    static constexpr uint64_t Al(uint64_t bytes) { return (bytes + FQ_L1_ALIGN - 1) / FQ_L1_ALIGN * FQ_L1_ALIGN; }

    __aicore__ inline uint32_t N1() const { return static_cast<uint32_t>(tiling_->n1); }
    __aicore__ inline uint32_t N2() const { return static_cast<uint32_t>(tiling_->n2); }
    __aicore__ inline uint32_t Cnt() const { return N1() * N2(); }
    __aicore__ inline uint32_t Kc1() const { return static_cast<uint32_t>(tiling_->kChunk1); }
    __aicore__ inline uint32_t Kc2() const { return static_cast<uint32_t>(tiling_->kChunk2); }
    __aicore__ inline uint64_t OffP1() const { return 0; }
    __aicore__ inline uint64_t OffP2() const { return Al(2ULL * N1() * N1()); }
    __aicore__ inline uint64_t OffX() const { return Al(OffP2() + 2ULL * N2() * N2()); }
    __aicore__ inline uint64_t OffTmp() const { return Al(OffX() + 2ULL * Cnt()); }
    __aicore__ inline uint64_t OffXpp() const { return Al(OffTmp() + 2ULL * Cnt()); }

    __aicore__ inline FlatQuantDecode() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR p1, GM_ADDR p2, GM_ADDR out, GM_ADDR qscale,
                                const FlatQuantArch51TilingData* tiling)
    {
        tiling_ = tiling;
        xGM_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x));
        p1GM_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(p1));
        p2GM_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(p2));
        outGM_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(out));
        qsGM_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(qscale));

        const uint32_t n1 = N1();
        const uint32_t n2 = N2();
        const uint32_t cnt = Cnt();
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

        const uint32_t kcF1 = Kc1() / FQ_FRAC;
        const uint32_t kcF2 = Kc2() / FQ_FRAC;
        const uint32_t nFrac1 = n2 / FQ_FRAC; // round1 单块 = n2 全宽
        ld1_ = LoadData2DParamsV2(0, 0, static_cast<uint16_t>(nFrac1), static_cast<uint16_t>(kcF1),
                                  static_cast<int32_t>(nFrac1), static_cast<uint16_t>(nFrac1), false, 0);
        // 转置装载 dstStride 必须为 1（取 kcF 会在分形间留洞）
        ld2_ = LoadData2DParamsV2(0, 0, static_cast<uint16_t>(kcF2), 1, static_cast<int32_t>(n1 / FQ_FRAC), 1, true, 0);

        // 两轮均单轮 f16 直出：同一 f16 步长字，无 s32 步长字
        strideF16_ = MmadStrideParaParams(static_cast<uint16_t>(n1), static_cast<uint16_t>(n1));
        mp1_ = MatrixParaParams(static_cast<uint16_t>(n1), static_cast<uint16_t>(Kc1()), 0);
        if (Kc1() != Kc2()) { // 仅 kc 不同才需 round2 重发
            mp2_ = MatrixParaParams(static_cast<uint16_t>(n1), static_cast<uint16_t>(Kc2()), 0);
        }
        cfg1_ = FqMakeCfg(n2, true, true);           // round1：n=n2 单块，FIRST+deq（单轮）
        cfg2_ = FqMakeCfg(FQ_N_CHUNK_T, true, true); // round2：16 列块
        fpOut_ = FixpipeParamsV516(static_cast<uint16_t>(n2), static_cast<uint16_t>(n1), static_cast<uint16_t>(n1),
                                   static_cast<uint32_t>(n2));

        // UB 单份：[x'' cnt][recipH 1 槽][s8 cnt][scale 槽]（half 计）
        const uint32_t recipOff = cnt;
        const uint32_t s8Off = recipOff + FQ_F32_PER_REG * 2;
        const uint32_t scaleOff = s8Off + cnt / 2;
        const uint32_t ubEle = scaleOff + 2 * FQ_F32_PER_REG;
        LocalTensor<half> base(TPosition::VECCALC, 0, ubEle);
        xUb_ = base;
        recipHUb_ = base[recipOff];
        s8Ub_ = base[s8Off].template ReinterpretCast<int8_t>();
        scaleSlotUb_ = base[scaleOff].template ReinterpretCast<float>();

        eP_ = static_cast<event_t>(AllocMutexID());   // MTE2→MTE1：P 入 L1（M 读 P1 由 eX_ 次序隐含）
        eX_ = static_cast<event_t>(AllocMutexID());   // MTE2→M：X 入 L1
        eC1_ = static_cast<event_t>(AllocMutexID());  // M→MTE1：round1 Tmp 就绪
        eL0b_ = static_cast<event_t>(AllocMutexID()); // MTE1↔M：L0B 单槽复用
        eFix_ = static_cast<event_t>(AllocMutexID()); // M→FIX：round2 Xpp 就绪
        eFv_ = static_cast<event_t>(AllocMutexID());  // FIX↔V：xUb_ 所有权
        eVm_ = static_cast<event_t>(AllocMutexID());  // V↔MTE3：scale 槽 + s8
    }

    __aicore__ inline void Process()
    {
        const uint64_t t = static_cast<uint64_t>(GetBlockIdx()) * tiling_->tokensPerCore;
        if (t >= tiling_->totalTokens) {
            return;
        }
        const uint32_t n1 = N1();
        const uint32_t n2 = N2();
        const uint32_t cnt = Cnt();

        // MTE2：P1/P2 先于 X（同管道有序 ⇒ eX_ 就绪隐含 P 就绪）
        Mutex::Lock<PIPE_MTE2>(eP_);
        Mutex::Lock<PIPE_MTE2>(eX_);
        LocalTensor<half> p1L1(TPosition::A1, OffP1(), n1 * n1);
        DataCopy(p1L1, p1GM_, ndP1_);
        LocalTensor<half> p2L1(TPosition::B1, OffP2(), n2 * n2);
        DataCopy(p2L1, p2GM_, dnP2_);
        LocalTensor<half> xL1(TPosition::A1, OffX(), cnt);
        DataCopy(xL1, xGM_[t * cnt], ndX_);
        Mutex::Unlock<PIPE_MTE2>(eP_);
        Mutex::Unlock<PIPE_MTE2>(eX_);

        Mutex::Lock<PIPE_MTE1>(eP_); // P 驻留 L1：round1 W=P2、round2 A=P1

        // M：配置 + round1 X[n1,n2]×P2[n2,n2] → Tmp（f16 单轮直出）
        Mutex::Lock<PIPE_M>(eX_);
        FixPipeConfigParams fpc;
        fpc.shiftValue = FQ_FPC_SHIFT;
        SetFixPipeConfig(fpc);
        SetFixpipePreQuantFlag(FQ_DEQ_SCALE);
        SetMatrixPara(mp1_);
        SetMmadStridePara(strideF16_); // 两轮单轮 f16 输出，步长字相同、只发一次
        Mutex::Unlock<PIPE_M>(eX_);    // M 管道顺序执行，后续 Mmad 隐含在 X 就绪之后

        Mutex::Lock<PIPE_MTE1>(eL0b_);
        LocalTensor<half> b2(TPosition::B2, 0, Kc1() * n2);
        LocalTensor<half> wSrc1(TPosition::B1, OffP2(), Kc1() * n2);
        LoadData(b2, wSrc1, ld1_);
        Mutex::Unlock<PIPE_MTE1>(eL0b_);

        Mutex::Lock<PIPE_M>(eL0b_);
        Mutex::Lock<PIPE_M>(eC1_);
        LocalTensor<half> a1(TPosition::A1, OffX(), n1 * Kc1());
        LocalTensor<half> tmpL1(TPosition::C1, OffTmp(), cnt);
        MmadFix(tmpL1, a1, b2, cfg1_);
        Mutex::Unlock<PIPE_M>(eC1_);
        Mutex::Unlock<PIPE_M>(eL0b_);

        // round2：P1[n1,n1] × Tmp[n1,n2] → Xpp（转置装载，16 列分块）
        if (Kc1() != Kc2()) {
            SetMatrixPara(mp2_); // M 管道顺序发射，无需令牌
        }
        Mutex::Lock<PIPE_MTE1>(eC1_);
        Mutex::Lock<PIPE_M>(eFix_);
        const uint32_t nq = n2 / FQ_N_CHUNK_T;
        const uint64_t wQStep = static_cast<uint64_t>(n1 / FQ_FRAC) * FQ_FRAC_BYTES;
        const uint64_t outStep = static_cast<uint64_t>(n1) * FQ_BLK32; // f16 平面跨距
        for (uint32_t q = 0; q < nq; ++q) {
            Mutex::Lock<PIPE_MTE1>(eL0b_);
            LocalTensor<half> b2q(TPosition::B2, 0, Kc2() * FQ_N_CHUNK_T);
            LocalTensor<half> wSrc2(TPosition::B1, OffTmp() + q * wQStep, Kc2() * FQ_N_CHUNK_T);
            LoadData(b2q, wSrc2, ld2_);
            Mutex::Unlock<PIPE_MTE1>(eL0b_);

            Mutex::Lock<PIPE_M>(eL0b_);
            LocalTensor<half> a2(TPosition::A1, OffP1(), n1 * Kc2());
            LocalTensor<half> xppQ(TPosition::C1, OffXpp() + q * outStep, n1 * FQ_N_CHUNK_T);
            MmadFix(xppQ, a2, b2q, cfg2_);
            Mutex::Unlock<PIPE_M>(eL0b_);
        }
        Mutex::Unlock<PIPE_M>(eFix_);
        Mutex::Unlock<PIPE_MTE1>(eC1_);
        Mutex::Unlock<PIPE_MTE1>(eP_);

        // Fixpipe：Xpp → UB x''
        Mutex::Lock<PIPE_FIX>(eFix_);
        Mutex::Lock<PIPE_FIX>(eFv_);
        LocalTensor<half> xppL1(TPosition::C1, OffXpp(), cnt);
        Fixpipe<half, half, FQ_CFG_ROW_MAJOR_UB>(xUb_, xppL1, fpOut_);
        Mutex::Unlock<PIPE_FIX>(eFv_);
        Mutex::Unlock<PIPE_FIX>(eFix_);

        // V：因子 + 量化（复用通用路径 VF），完成后 MTE3 一次出数
        __ubuf__ half* xBase = reinterpret_cast<__ubuf__ half*>(xUb_.GetPhyAddr());
        __ubuf__ half* recipHP = reinterpret_cast<__ubuf__ half*>(recipHUb_.GetPhyAddr());
        Mutex::Lock<PIPE_V>(eFv_);
        Mutex::Lock<PIPE_V>(eVm_);
        FqTokenCoeff(xBase, cnt, recipHP, reinterpret_cast<__ubuf__ float*>(scaleSlotUb_.GetPhyAddr()),
                     tiling_->typeMaxOverClip, tiling_->clipOverTypeMax);
        FqQuantSlice(reinterpret_cast<__ubuf__ int8_t*>(s8Ub_.GetPhyAddr()), xBase, recipHP, cnt);
        Mutex::Unlock<PIPE_V>(eVm_);
        Mutex::Unlock<PIPE_V>(eFv_);

        DataCopyExtParams scp;
        scp.blockCount = 1;
        scp.blockLen = sizeof(float);
        scp.srcStride = 0;
        scp.dstStride = 0;
        scp.rsv = 0;
        Mutex::Lock<PIPE_MTE3>(eVm_);
        DataCopyPad(qsGM_[t], scaleSlotUb_, scp);
        DataCopy(outGM_[t * cnt], s8Ub_, cnt);
        Mutex::Unlock<PIPE_MTE3>(eVm_);

        PipeBarrier<PIPE_ALL>();
        ReleaseBufIds();
    }

    __aicore__ inline void ReleaseBufIds()
    {
        ReleaseMutexID(eP_);
        ReleaseMutexID(eX_);
        ReleaseMutexID(eC1_);
        ReleaseMutexID(eL0b_);
        ReleaseMutexID(eFix_);
        ReleaseMutexID(eFv_);
        ReleaseMutexID(eVm_);
    }

private:
    const FlatQuantArch51TilingData* tiling_ = nullptr;

    Nd2NzParams ndX_;
    Nd2NzParams ndP1_;
    Dn2NzParams dnP2_;
    LoadData2DParamsV2 ld1_;
    LoadData2DParamsV2 ld2_;
    FixpipeParamsV516 fpOut_;
    MmadStrideParaParams strideF16_;
    MatrixParaParams mp1_;
    MatrixParaParams mp2_;
    MmadFixBitModeParams cfg1_;
    MmadFixBitModeParams cfg2_;

    GlobalTensor<half> xGM_;
    GlobalTensor<half> p1GM_;
    GlobalTensor<half> p2GM_;
    GlobalTensor<int8_t> outGM_;
    GlobalTensor<float> qsGM_;
    LocalTensor<half> xUb_;
    LocalTensor<half> recipHUb_;
    LocalTensor<int8_t> s8Ub_;
    LocalTensor<float> scaleSlotUb_;

    event_t eP_;
    event_t eX_;
    event_t eC1_;
    event_t eL0b_;
    event_t eFix_;
    event_t eFv_;
    event_t eVm_;
};

} // namespace FlatQuantNS

#endif // FLAT_QUANT_ARCH51_DECODE_H
