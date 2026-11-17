/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file gru_grad_band_arch35.h
 * \brief 带化主循环、门梯度合并/散写直排、dhPrev 物化的类外定义。
 */
#ifndef _GRU_GRAD_BAND_ARCH35_
#define _GRU_GRAD_BAND_ARCH35_

template <typename DTYPE>
__aicore__ inline void GruGradKernel<DTYPE>::VecProcessBand()
{
    this->dhFromHInHp_ = true;
    const int64_t mStart = this->mStart_, mCnt = this->mCnt_;
    const int64_t hA = ((this->H + this->alignMask) / this->alignPara) * this->alignPara;
    // H>=128: 二分带(hAb=H/2, 双带 GEMM 并行; 域门要求 H%128==0 保证 hAb%VL==0);
    // H<128: 单带全宽(hAb=H, 仅 Tail 重叠)
    const bool singleBand = this->H < BAND_H_ALIGN * BAND_NUM;
    const int64_t hAb = singleBand ? this->H : this->H / BAND_NUM;
    const uint32_t vfVL = static_cast<uint32_t>(AscendC::GetVecLen() / sizeof(float));
    // 偏置输出恒走 ProcessBiasReduce GM 归约：原 biasInline UB 部分和全宽直写
    // 在多 AIV 有行时构成多写竞争且缺他核行贡献（db=全 (T,B) 行求和），已弃用。
    // 全宽 M3 的 cp 跨迭代恒定——外提（逐步免 ~10 条标量装配）
    DataCopyExtParams cpBand(static_cast<uint16_t>(mCnt), static_cast<uint32_t>(GRU_GATE_SIZE * this->H * FLOAT_BYTES),
                             0, 0, 0); // [rows,3H] 全宽
    // 首步: 现行全 H 路径（dy+dh 首步装载 + 非预取门装载 + scatter + M3）
    this->ProcessVector(this->T - 1);
    this->DcciStepSlices(this->T - 1);
    // biasInline 域: 对齐带形状 fp32 用 T 循环内 UB 逐步累加替代 finalize GM 全量归约
    // (A5 消融: bias 占 launch 24-43%; 融合流水后仍余 ~136µs GM 装载地板)。
    // 累加器驻 vbGradH 尾 [mCnt*hA, +6hA)——T 循环期空闲(仅 epilogue Accumulate 用 [0,mCnt*hA)),
    // 通用 prologue 亦只碰 [0,mCnt*hA), 无冲突。部分和落 dwInputGm 槽(slot=blockIdx,
    // convert 终态覆写), 域条件: hA==H(免压缩) && 槽区 <= I*3H && !isSeqLength。
    {
        const int64_t blockDim_ = static_cast<int64_t>(GetBlockNum()) * AIV_PER_AIC;
        const int64_t nSlots_ = (this->B < blockDim_) ? this->B : blockDim_;
        // hA≠H(错位形状)扩展: 自然 [6hA] 槽(hA 恒 8 对齐, 压缩 [g*H] 切片慢路径下
        // Add 源 UB 不对齐 507015)。容量: dwInput+dwHidden 拼接暂存(convert 均终态覆写):
        // 槽 [0,bSlot) 落 dwInput, 其余落 dwHidden 起点; 精确界 = floor 之和
        const int64_t w3a = GRU_GATE_SIZE * hA;
        const int64_t slotFloats = 2 * w3a;
        const int64_t bSlot_ = this->I * GRU_GATE_SIZE * this->H / slotFloats;
        this->biasInline_ = this->tiling->isBias == 1 && this->bandPath_ &&
            this->tiling->isSeqLength == 0 && mCnt * hA + 2 * slotFloats <= this->allocLength &&
            nSlots_ <= bSlot_ + this->H * GRU_GATE_SIZE * this->H / slotFloats;
        // 双带(H≥128, H%128==0)扩展: dgate M 侧钳位修复后 db 源头数据已正确
        // (原 H=128 db 错误实为 B≥49 mStep tier bug 的症状, ac4a87a456 修复)。
        // 双带 staging 在 band1 VF 后全宽就绪(带0/带1 列区 [g*H+bandOff,+hAb) 不相交),
        // 统一 M3 后累加与单带同构。
        if constexpr (sizeof(DTYPE) != FLOAT_BYTES) {
            this->biasInline_ = false;
        }
        if (this->biasInline_ && mCnt > 0) {
            Duplicate(this->ubGradH[mCnt * hA], 0.0f, GRU_GATE_SIZE * hA);
            Duplicate(this->ubGradH[mCnt * hA + GRU_GATE_SIZE * hA], 0.0f, GRU_GATE_SIZE * hA);
        }
    }
    if (this->s1Usable_) {
        // 带化主循环——B0/B1/C2V 信号替换为 SyncAll<false>×2 + 规约。
        // 迭代序: #2(t+1) → Reduce(t+1)[dhPrevF32 物化] → 带VF/M3/Dcci → #1(t) → Tail(t)。
        AscendC::SyncAll<false>();
        this->ProcessVectorTail(this->T - 1);
        for (int64_t tIdx = this->T - 2; tIdx >= 0;
             tIdx--) { // 自次末步 T-2 起倒推（首步 T-1 无 GEMM 前驱，已单独处理）
            const bool isReverse = (this->tiling->direction != 0);
            const int64_t gateIdx = isReverse ? (this->T - 1 - tIdx) : tIdx;
            const int64_t gmOffGi = (gateIdx * this->B + mStart) * this->H * GRU_GATE_SIZE;
            AscendC::SyncAll<false>(); // #2(t+1): 部分和全簇就绪
            this->ReduceS1();
            if (mCnt > 0) {
                this->ConsumePrefetchSwaps();
                CopyInRow(this->dhPrevF32Gm, this->ubTmp3, mStart * this->H, mCnt, hAb, hAb, this->H - hAb);
                SyncM2toV();
                asc_vf_call<GateGradsBandVF<float>>(
                    (__ubuf__ float*)this->ubTmp.GetPhyAddr(), (__ubuf__ float*)this->ubTmp2.GetPhyAddr(),
                    (__ubuf__ float*)this->ubHPrev.GetPhyAddr(), (__ubuf__ float*)this->ubDHPrevFromH.GetPhyAddr(),
                    (__ubuf__ float*)this->ubTmp3.GetPhyAddr(), (__ubuf__ float*)this->ubNDy.GetPhyAddr(),
                    (__ubuf__ float*)this->ubGate.GetPhyAddr(), (__ubuf__ float*)this->ubUpdate.GetPhyAddr(),
                    (__ubuf__ float*)this->ubNew.GetPhyAddr(), (__ubuf__ float*)this->ubHPrev.GetPhyAddr(),
                    (__ubuf__ float*)this->ubHN.GetPhyAddr(), (__ubuf__ float*)this->ubReset.GetPhyAddr(),
                    static_cast<uint32_t>(mCnt), static_cast<uint32_t>(hA), static_cast<uint32_t>(hAb), 0, vfVL);
                SyncVtoM2();
                CopyInRow(this->dhPrevF32Gm, this->ubTmp3, mStart * this->H + hAb, mCnt, hAb, hAb, this->H - hAb);
                SyncM2toV();
                asc_vf_call<GateGradsBandVF<float>>(
                    (__ubuf__ float*)this->ubTmp.GetPhyAddr(), (__ubuf__ float*)this->ubTmp2.GetPhyAddr(),
                    (__ubuf__ float*)this->ubHPrev.GetPhyAddr(), (__ubuf__ float*)this->ubDHPrevFromH.GetPhyAddr(),
                    (__ubuf__ float*)this->ubTmp3.GetPhyAddr(), (__ubuf__ float*)this->ubNDy.GetPhyAddr(),
                    (__ubuf__ float*)this->ubGate.GetPhyAddr(), (__ubuf__ float*)this->ubUpdate.GetPhyAddr(),
                    (__ubuf__ float*)this->ubNew.GetPhyAddr(), (__ubuf__ float*)this->ubHPrev.GetPhyAddr(),
                    (__ubuf__ float*)this->ubHN.GetPhyAddr(), (__ubuf__ float*)this->ubReset.GetPhyAddr(),
                    static_cast<uint32_t>(mCnt), static_cast<uint32_t>(hA), static_cast<uint32_t>(hAb),
                    static_cast<uint32_t>(hAb), vfVL);
                this->hpPreserved_ = true;
                SyncVtoM3();
                if constexpr (sizeof(DTYPE) == FLOAT_BYTES) {
                    DataCopyPad(this->workGm.dGiGm[gmOffGi], this->ubTmp, cpBand);
                    DataCopyPad(this->workGm.dGhGm[gmOffGi], this->ubTmp2, cpBand);
                }
                SyncM3toV();
            }
            this->DcciStepSlices(tIdx);
            AscendC::SyncAll<false>(); // #1(t): dGh(t) 全簇就绪 → AIC 切片 GEMM
            this->ProcessVectorTail(tIdx);
        }
        AscendC::SyncAll<false>(); // #2(0)
        this->ReduceS1();
        this->AccumulateDhPrev(0);
        this->VecProcessFinalize();
        return;
    }
    ggsync::VecSignalCube();
    this->ProcessVectorTail(this->T - 1, !this->aivGemmDomain_);
    if (this->aivGemmDomain_) {
        this->RunAivGemmStep(this->T - 1); // 首拍 gemmRes(T-1)=dGh(T-1)×w_hh(GM 版, generic 首步输出)
        this->PrefetchNextStep(this->T - 1); // 首拍预取(T-2 门面)前移至循环前
    }
    for (int64_t tIdx = this->T - 2; tIdx >= 0; tIdx--) { // 自次末步 T-2 起倒推（首步 T-1 无 GEMM 前驱，已单独处理）
        const bool isReverse = (this->tiling->direction != 0);
        const int64_t gateIdx = isReverse ? (this->T - 1 - tIdx) : tIdx;
        const int64_t gmOffGi = (gateIdx * this->B + mStart) * this->H * GRU_GATE_SIZE;
        // aivGemm 域: gemmRes(t+1) 已由上一拍循环尾的 staging matvec 写入 ubGemmRes
        // (首拍由循环前 GM matvec 供 dGh(T-1))——无 B0 等待/AIC 往返/跨步串行链。
        // aivGemm 域: gemmRes(t+1)=dGh(t+1)×w_hh 由 matvec 直供 ubGemmRes(行距 hA),
        // 无 B0 等待/AIC 往返; 否则等待 B0 并从 dhPrevF32Gm 装载。
        if (!this->aivGemmDomain_) {
            ggsync::VecWaitCubeBand(); // B0: GEMM(t+1) 带0 就绪
        }
        if (mCnt > 0) {
            this->ConsumePrefetchSwaps();
            // 带 0: gemmRes M2 + 折叠 VF（与 AIC 带1 GEMM 重叠窗口）
            // hAbP: gemmRes staging 行距 32B 对齐(hAb≠align8 时奇数行 LoadAlign 错位
            // → AICORE EXCEPTION 507015, T100B64 实证); VF 宽度参数同步取 hAbP,
            // pad 通道闭环 garbage 不入有效 lanes(全 elementwise, 无跨拍归约)。
            const int64_t hAbP = ((hAb + 7) / 8) * 8;
            if (this->aivGemmDomain_) {
                this->RunAivGemmStep(tIdx + 1); // dGh(t+1)×w_hh → ubGemmRes(hA 距==hAbP)
                // 预取前移: 下一拍门/ dy/hp 在循环顶发射(不依赖本拍计算), 获整步
                // 时间窗与 VF/M3/matvec 重叠——原尾贴下一拍 SyncM2toV, 7-10μs
                // 慢路径排空全暴露(域内空转主项)
                this->PrefetchNextStep(tIdx);
            } else {
                CopyInRow(this->dhPrevF32Gm, this->ubTmp3, mStart * this->H, mCnt, hAb, hAbP, this->H - hAb);
                SyncM2toV();
            }
            // 首带迭代(tIdx=T-2)的 dhFromH(T-1) 位置按首步路径分派:
            //   merged 首步(hAlign8) → dhFromHInHp_=true, 经换出在 ubGate;
            //   generic 首步(hA≠H)   → dhFromHInHp_=false, 留于 ubDHPrevFromH(hA 距)。
            // 读/写同缓冲(后者 _hpSave 亦为 ubDHPrevFromH)按 chunk 先读后写, V 管内序安全。
            __ubuf__ float* dhfhIn =
                (tIdx == this->T - 2 && !this->dhFromHInHp_)
                    ? (__ubuf__ float*)this->ubDHPrevFromH.GetPhyAddr()
                    : (__ubuf__ float*)this->ubGate.GetPhyAddr();
            asc_vf_call<GateGradsBandVF<float>>(
                (__ubuf__ float*)this->ubTmp.GetPhyAddr(),         // dGi staging 全宽
                (__ubuf__ float*)this->ubTmp2.GetPhyAddr(),        // dGh staging 全宽
                (__ubuf__ float*)this->ubHPrev.GetPhyAddr(),       // dhFromH(t) 带写出（就地）
                (__ubuf__ float*)this->ubDHPrevFromH.GetPhyAddr(), // hp 保留带写
                (__ubuf__ float*)(this->aivGemmDomain_ ? this->ubGemmRes.GetPhyAddr()
                                                       : this->ubTmp3.GetPhyAddr()), // gemmRes 带
                (__ubuf__ float*)this->ubNDy.GetPhyAddr(),         // dy(t) 带
                dhfhIn,                                            // dhFromH(t+1) 带
                (__ubuf__ float*)this->ubUpdate.GetPhyAddr(),      // z
                (__ubuf__ float*)this->ubNew.GetPhyAddr(),         // n
                (__ubuf__ float*)this->ubHPrev.GetPhyAddr(),       // hp(t)
                (__ubuf__ float*)this->ubHN.GetPhyAddr(),          // hn
                (__ubuf__ float*)this->ubReset.GetPhyAddr(),       // r
                static_cast<uint32_t>(mCnt), static_cast<uint32_t>(hA), static_cast<uint32_t>(hAbP), 0, vfVL);
            SyncVtoM2(); // 带0 VF 的 ubTmp3 读 → 带1 M2 写 WAR（V→M2 定向）
        }
        if (!singleBand) ggsync::VecWaitCubeBand1(); // B1——末带 Fixpipe 落地（早于 C2V）; 单带时无带1
        if (!singleBand && mCnt > 0) {
            // 带 1 gemmRes M2 预发射：装载延迟藏进 B1→C2V 间隔（band1 关键段缩短）
            CopyInRow(this->dhPrevF32Gm, this->ubTmp3, mStart * this->H + hAb, mCnt, hAb, hAb, this->H - hAb);
        }
        if (!this->aivGemmDomain_) {
            ggsync::VecWaitCube(); // C2V: GEMM(t+1) 全就绪(域内无 AIC 逐步 set, 跳过)
        }
        if (!singleBand && mCnt > 0) { // 单带时带1 VF 不存在, 带0 已覆盖全宽
            // 带 1: 折叠 VF + 全宽 M3（staging 两带列区均已写齐）
            SyncM2toV();
            asc_vf_call<GateGradsBandVF<float>>(
                (__ubuf__ float*)this->ubTmp.GetPhyAddr(), (__ubuf__ float*)this->ubTmp2.GetPhyAddr(),
                (__ubuf__ float*)this->ubHPrev.GetPhyAddr(), (__ubuf__ float*)this->ubDHPrevFromH.GetPhyAddr(),
                (__ubuf__ float*)this->ubTmp3.GetPhyAddr(), (__ubuf__ float*)this->ubNDy.GetPhyAddr(),
                (__ubuf__ float*)this->ubGate.GetPhyAddr(), (__ubuf__ float*)this->ubUpdate.GetPhyAddr(),
                (__ubuf__ float*)this->ubNew.GetPhyAddr(), (__ubuf__ float*)this->ubHPrev.GetPhyAddr(),
                (__ubuf__ float*)this->ubHN.GetPhyAddr(), (__ubuf__ float*)this->ubReset.GetPhyAddr(),
                static_cast<uint32_t>(mCnt), static_cast<uint32_t>(hA), static_cast<uint32_t>(hAb),
                static_cast<uint32_t>(hAb), vfVL);
            this->hpPreserved_ = true;
            SyncVtoM3();
            if constexpr (sizeof(DTYPE) == FLOAT_BYTES) {
                this->M3BandPlanes(gmOffGi, cpBand, hA);
            }
            SyncM3toV();
        }
        if (singleBand && mCnt > 0) {
            // 单带: 带0 VF 已覆盖全宽, 此处仅需全宽 M3 写出
            SyncVtoM3();
            if constexpr (sizeof(DTYPE) == FLOAT_BYTES) {
                this->M3BandPlanes(gmOffGi, cpBand, hA);
            }
            SyncM3toV();
        }
        // bias 逐步累加: staging [mCnt,3hA] 行和 → vbGradH 尾累加器。
        // M3(MTE3 读完 staging)后 V 管空闲窗口, 与下一步 VF 同管序安全。
        if (this->biasInline_ && mCnt > 0) {
            for (int64_t r = 0; r < mCnt; ++r) {
                Add(this->ubGradH[mCnt * hA], this->ubGradH[mCnt * hA], this->ubTmp[r * GRU_GATE_SIZE * hA],
                    GRU_GATE_SIZE * hA);
                Add(this->ubGradH[mCnt * hA + GRU_GATE_SIZE * hA],
                    this->ubGradH[mCnt * hA + GRU_GATE_SIZE * hA], this->ubTmp2[r * GRU_GATE_SIZE * hA],
                    GRU_GATE_SIZE * hA);
            }
        }
        this->DcciStepSlices(tIdx);
        if (this->aivGemmDomain_) { // 轮次节流 ack: AIC 消费上轮 V2C 后回 set, 交替握手防位覆写
            ggsync::VecWaitCubeBand();
        }
        ggsync::VecSignalCube();
        this->ProcessVectorTail(tIdx, !this->aivGemmDomain_);
    }
    // 尾步 epilogue: 消费 GEMM(0) 的 B0/B1/C2V（flag 平衡）+ dhPrev(0) 物化（现行 Accumulate 复用，
    // 读 ubHPrev 的 dhFromH(0) + dhPrevF32(0) 全量 M2）
    if (this->aivGemmDomain_) {
        this->RunAivGemmStep(0); // gemmRes(0)=dGh(0)×w_hh → ubGemmRes(Accumulate 消费)
    } else {
        ggsync::VecWaitCubeBand();
        if (!singleBand) ggsync::VecWaitCubeBand1(); // 单带时无带1
        ggsync::VecWaitCube();
    }
    // 带 VF 的 dhFromH(0) 落 ubHPrev(dhfhOut)——epilogue Accumulate 的缓冲选择
    // 须按带路径覆盖(首步 generic 留下的 dhFromHInHp_=false 指向 ubDHPrevFromH 已过期)
    this->dhFromHInHp_ = true;
    this->AccumulateDhPrev(0);
    // bias 部分和 → dwInputGm 槽 [slot*6hA, +3hA)=ih | [+3hA,+6hA)=hh
    // (slot=blockIdx, row-AIV 稠密 [0,nSlots); convert 终态覆写暂存区)
    if (this->biasInline_ && mCnt > 0) {
        const int64_t slot = static_cast<int64_t>(GetBlockIdx());
        const int64_t w3a = GRU_GATE_SIZE * hA;
        const int64_t slotFloats = 2 * w3a;
        const int64_t cap1 = this->I * GRU_GATE_SIZE * this->H;
        const int64_t bSlot = cap1 / slotFloats;
        const int64_t off = (slot < bSlot) ? (slot * slotFloats) : ((slot - bSlot) * slotFloats);
        GlobalTensor<DTYPE>& scratch = (slot < bSlot) ? this->outputGm.dwInputGm : this->outputGm.dwHiddenGm;
        CopyOutRow(scratch, this->ubGradH[mCnt * hA], off, 1, w3a, 0, w3a);
        CopyOutRow(scratch, this->ubGradH[mCnt * hA + w3a], off + w3a, 1, w3a, 0, w3a);
    }
    this->VecProcessFinalize();
}

// bias inline 归并: 部分和(dwInputGm 槽) + prologue GM 行(generic 首步) → db 输出。
// 由 mStart==0 核执行; 槽区可见性由 WriteWNzImage ENTIRE DCCI + SyncAll 背书(归并位于其后)。
template <typename DTYPE>
__aicore__ inline void GruGradKernel<DTYPE>::BiasMergeInline(int64_t hA)
{
    const int64_t blockDim = static_cast<int64_t>(GetBlockNum()) * AIV_PER_AIC;
    const int64_t nSlots = (this->B < blockDim) ? this->B : blockDim;
    const int64_t w3 = GRU_GATE_SIZE * hA;
    Duplicate(this->ubTmp, 0.0f, w3);
    Duplicate(this->ubTmp3, 0.0f, w3);
    const int64_t w3a = GRU_GATE_SIZE * hA;
    const int64_t slotFloats = 2 * w3a;
    const int64_t cap1 = this->I * GRU_GATE_SIZE * this->H;
    const int64_t bSlot = cap1 / slotFloats;
    const int64_t kSlots = 4; // 批量装载: 行距 = w3a(ih|hh 半区连续, gmStride=0 间隙语义)
    for (int64_t half = 0; half < 2; ++half) { // [0]: dwInput 槽区, [1]: dwHidden 溢出槽区
        const int64_t sLo = (half == 0) ? 0 : bSlot;
        const int64_t sHi = (half == 0) ? (bSlot < nSlots ? bSlot : nSlots) : nSlots; // 越界槽读未写垃圾
        GlobalTensor<DTYPE>& scratch = (half == 0) ? this->outputGm.dwInputGm : this->outputGm.dwHiddenGm;
        for (int64_t s0 = sLo; s0 < sHi; s0 += kSlots) {
            const int64_t cnt = (sHi - s0 < kSlots) ? (sHi - s0) : kSlots;
            CopyInRow(scratch, this->ubTmp2, (s0 - sLo) * slotFloats, 2 * cnt, w3a, w3a, 0);
            SyncM2toV();
            for (int64_t i = 0; i < 2 * cnt; ++i) { // 行 [ih 3hA | hh 3hA] 交替 → acc per-gate 切片
                const LocalTensor<float>& accIh = (i & 1) == 0 ? this->ubTmp : this->ubTmp3;
                for (int64_t g = 0; g < GRU_GATE_SIZE; ++g) {
                    Add(accIh[g * hA], accIh[g * hA], this->ubTmp2[i * w3a + g * hA], this->H);
                }
            }
            SyncVtoM2();
        }
    }
    // prologue 行补加(generic 首步 rows, GM [gateIdx0*B, +B) 每门列切片)
    // 行分批: B*H 可能超 staging(H=128: 64×128=8192 > 8176 溢出 16 元, 实证数据错)
    const bool isReverse = (this->tiling->direction != 0);
    const int64_t gateIdx0 = isReverse ? 0 : (this->T - 1);
    const int64_t base = gateIdx0 * this->B * GRU_GATE_SIZE * this->H;
    const int64_t rowBatch = this->allocLength / this->H;
    const int64_t hAl = (this->H + 7) / 8 * 8; // UB 行距 32B 对齐(hA≠H 慢路径)
    for (int64_t g = 0; g < GRU_GATE_SIZE; ++g) {
        for (int64_t r0 = 0; r0 < this->B; r0 += rowBatch) {
            const int64_t rCnt = (this->B - r0 < rowBatch) ? (this->B - r0) : rowBatch;
            CopyInRow(this->workGm.dGiGm, this->ubTmp2, base + r0 * GRU_GATE_SIZE * this->H + g * this->H, rCnt,
                      this->H, hAl, (GRU_GATE_SIZE - 1) * this->H);
            SyncM2toV();
            for (int64_t r = 0; r < rCnt; ++r) {
                Add(this->ubTmp[g * hA], this->ubTmp[g * hA], this->ubTmp2[r * hAl], this->H);
            }
            SyncVtoM2();
            CopyInRow(this->workGm.dGhGm, this->ubTmp2, base + r0 * GRU_GATE_SIZE * this->H + g * this->H, rCnt,
                      this->H, hAl, (GRU_GATE_SIZE - 1) * this->H);
            SyncM2toV();
            for (int64_t r = 0; r < rCnt; ++r) {
                Add(this->ubTmp3[g * hA], this->ubTmp3[g * hA], this->ubTmp2[r * hAl], this->H);
            }
            SyncVtoM2();
        }
    }
    SyncVtoM3();
    for (int64_t g = 0; g < GRU_GATE_SIZE; ++g) { // 压缩写出 [g*hA,+H) → [g*H,+H)
        CopyOutRow(this->outputGm.dbInputGm, this->ubTmp[g * hA], g * this->H, 1, this->H, 0, w3);
        CopyOutRow(this->outputGm.dbHiddenGm, this->ubTmp3[g * hA], g * this->H, 1, this->H, 0, w3);
    }
    SyncM3toV();
}

// 带化 M3: per-gate CopyOutRow——每个门独立从 hA-padded staging 读正确偏移,
// 写 GM 正确列偏移。解决 hA≠H 时门边界与连续读不对齐的根本问题(H=20/43 实证:
// [drp 24|dzp 24|dhn 24] 连续读 [0,60) 拿到 [drp 20|pad 4|dzp 20|pad 4|dhn 12])
// 每 gate: CopyOutRow(gm[gmOffGi+gH], ub[g×hA], rows, H, gmStride=2H, rowAlign=hA)
// H==hA 时退化为原始连续写(无 pad, 序无影响)。
template <typename DTYPE>
__aicore__ inline void GruGradKernel<DTYPE>::M3BandPlanes(int64_t gmOffGi, const DataCopyExtParams& cpBand,
                                                          int64_t hAligned)
{
    // 双带(H>=BAND_H_ALIGN*BAND_NUM): staging 门块含 bandOff 交错, full-row 会越写邻行, 保持 per-gate
    if (hAligned == this->H && this->H < BAND_H_ALIGN * BAND_NUM) {
        // datacopy 优化(批量合并): 对齐形状(hA==H) staging 行=GM 行布局,
        // 每平面 1 次多行 full-row store(blockLen=3H*4 32B 对齐走快路径,
        // srcStride/dstStride=0)——6 次 per-gate store → 2 次, 描述符标量 -67%。
        CopyOutRow(this->workGm.dGhGm, this->ubTmp2[0],
                   gmOffGi, cpBand.blockCount, GRU_GATE_SIZE * this->H,
                   0, GRU_GATE_SIZE * hAligned, true);
        CopyOutRow(this->workGm.dGiGm, this->ubTmp[0],
                   gmOffGi, cpBand.blockCount, GRU_GATE_SIZE * this->H,
                   0, GRU_GATE_SIZE * hAligned, true);
        return;
    }
    for (int64_t g = 0; g < GRU_GATE_SIZE; ++g) {
        CopyOutRow(this->workGm.dGhGm, this->ubTmp2[g * hAligned],
                   gmOffGi + g * this->H, cpBand.blockCount, this->H,
                   2 * this->H, GRU_GATE_SIZE * hAligned, true);
        CopyOutRow(this->workGm.dGiGm, this->ubTmp[g * hAligned],
                   gmOffGi + g * this->H, cpBand.blockCount, this->H,
                   2 * this->H, GRU_GATE_SIZE * hAligned, true);
    }
}

template <typename DTYPE>
__aicore__ inline void GruGradKernel<DTYPE>::InitDhPrev()
{
    if (!this->tiling->isSeqLength) {
        return;
    }
    const int64_t bTile = this->vecBTile_, hTile = this->vecHTile_;
    int64_t mStart = 0, mCnt = 0;
    if (!this->GetCoreRows(mStart, mCnt)) {
        return;
    }
    int64_t bTiles = (mCnt + bTile - 1) / bTile;
    int64_t hTiles = (H + hTile - 1) / hTile;
    for (int64_t bT = 0; bT < bTiles; bT++) {
        int64_t bOff = bT * bTile, bRows = bTile;
        if (bT == bTiles - 1)
            bRows = mCnt - bOff;
        for (int64_t hT = 0; hT < hTiles; hT++) {
            int64_t hOff = hT * hTile, hLen = hTile;
            if (hT == hTiles - 1)
                hLen = H - hOff;
            int64_t hAligned = ((hLen + this->alignMask) / this->alignPara) * this->alignPara;
            CopyInRow(this->inputGm.dhGm, this->ubTmp, (mStart + bOff) * H + hOff, bRows, hLen, hAligned, 0);
            SyncM2toM3();
            CopyOutRow(this->workGm.dhPrevWsGm, this->ubTmp, (mStart + bOff) * H + hOff, bRows, hLen, 0, hAligned);
            SyncM3toM2();
        }
    }
}

template <typename DTYPE>
__aicore__ inline bool GruGradKernel<DTYPE>::GateGradsMergedOk(int64_t bRows, int64_t hLen, int64_t hAligned)
{
    if constexpr (sizeof(DTYPE) != FLOAT_BYTES) {
        return false;
    } else {
        // 仅单 hTile（hLen==H）：多 tile 时 r/z/n 门列区带间隔不连续，装配布局不成立。
        // 且要求 3H 行距 32B 对齐（H%8==0）：整行 [rows,3H] 写出走多行快路径；
        // 非对齐 H 的 per-row DataCopyPad 尾块会越界写破坏下一行首元素（H=85 实证，
        // GM 行距 3H 无对齐余量），回退原逐门路径（其尾块溢出落在本行 padding 内无害）。
        // 形状侧判定 Init 缓存；容量比较改预除上界（hLen==H 时 hAligned==hiddenSizeAligned）。
        return hLen == this->H && this->mergedShapeOk_ && bRows <= this->stagingCapRows_;
    }
}

template <typename DTYPE>
__aicore__ inline void GruGradKernel<DTYPE>::ComputeGateGradsMerged(int64_t gmOffGi, int64_t batchHOff, int64_t bRows,
                                                                    int64_t hLen, int64_t hAligned)
{
    const int64_t cnt = bRows * hAligned;
    SyncM2toV(); // 门/梯度 MTE2 装载完成
    // VF 寄存器级重写——基线多组 UB 往返 V 指令收敛为少数载入/存储 + 寄存器算子
    // 中间量全程驻留向量寄存器不落 UB。
    // 数值与 基线链逐位一致（GateGradsVF 内同指令序同操作数配对）；ubHN(hn→dGh_n)与
    // ubHPrev(hp→dhFromH) 就地覆写，下游 staging/快路径消费契约不变。
    // 可用性判据：asc_vf_call 若在本编译目标未展开（非 3510），输出缓冲持旧值 →
    {
        const uint32_t vfCnt = static_cast<uint32_t>(cnt);
        const uint32_t vfVL = static_cast<uint32_t>(AscendC::GetVecLen() / sizeof(float));
        const uint16_t vfRep = static_cast<uint16_t>(
            AscendC::CeilDivision(static_cast<int32_t>(vfCnt), static_cast<int32_t>(vfVL)));
        asc_vf_call<GateGradsVF<float>>((__ubuf__ float*)this->ubTmp2.GetPhyAddr(),        // drp = dhn·hn·r·(1−r)
                                        (__ubuf__ float*)this->ubTmp3.GetPhyAddr(),        // dzp = A·(hp−n)·z
                                        (__ubuf__ float*)this->ubDHPrevFromH.GetPhyAddr(), // dhn = A·(1−n²)
                                        (__ubuf__ float*)this->ubHN.GetPhyAddr(), // dGh_n = r·dhn（就地覆写 hn）
                                        (__ubuf__ float*)this->ubHPrev.GetPhyAddr(), // dhFromH = gradH·z（就地覆写 hp）
                                        (__ubuf__ float*)this->ubGradH.GetPhyAddr(),  // gradH
                                        (__ubuf__ float*)this->ubUpdate.GetPhyAddr(), // z
                                        (__ubuf__ float*)this->ubNew.GetPhyAddr(),    // n
                                        (__ubuf__ float*)this->ubHPrev.GetPhyAddr(),  // hp
                                        (__ubuf__ float*)this->ubHN.GetPhyAddr(),     // hn
                                        (__ubuf__ float*)this->ubReset.GetPhyAddr(),  // r
                                        vfCnt, vfVL, vfRep);
    }
    SyncVtoM2();
    // UB 装配: staging_dGi(ubTmp) = [drp|dzp|dhn], staging_dGh(ubReset) = [drp|dzp|dGh_n]
    // （staging_dGh 由 ubGate 迁至 ubReset：ubGate 现专持 1.0 常量不被覆写）
    const uint16_t blkLen = static_cast<uint16_t>(hAligned * FLOAT_BYTES / BLOCK_BYTES);
    // dstGap：z/n 两门列区跨距 = (GRU_GATE_SIZE-1)*hAligned 个 fp32（32B 块单位）
    const uint16_t dstGap = static_cast<uint16_t>((GRU_GATE_SIZE - 1) * hAligned * FLOAT_BYTES / BLOCK_BYTES);
    const DataCopyParams dp(static_cast<uint16_t>(bRows), blkLen, 0, dstGap);
    DataCopy(this->ubTmp[GATE_IDX_RESET * hAligned], this->ubTmp2, dp);      // 门 r
    DataCopy(this->ubTmp[GATE_IDX_UPDATE * hAligned], this->ubTmp3, dp);     // 门 z
    DataCopy(this->ubTmp[GATE_IDX_NEW * hAligned], this->ubDHPrevFromH, dp); // 门 n
    DataCopy(this->ubReset[GATE_IDX_RESET * hAligned], this->ubTmp2, dp);    // 门 r
    DataCopy(this->ubReset[GATE_IDX_UPDATE * hAligned], this->ubTmp3, dp);   // 门 z
    DataCopy(this->ubReset[GATE_IDX_NEW * hAligned], this->ubHN, dp);        // 门 n
    SyncM2toM3();
    // 整行连续写出: [rows, 3H] 平面一次 MTE3（列偏移 3×hOff 已含在 gmOffGi）。
    // V->MTE2->MTE3 传递序已建立，CopyOutRow 内部同步经 vSyncPreDone 跳过。
    CopyOutRow(this->workGm.dGiGm, this->ubTmp, gmOffGi, bRows, GRU_GATE_SIZE * hLen,
               this->H * GRU_GATE_SIZE - GRU_GATE_SIZE * hLen, GRU_GATE_SIZE * hAligned);
    CopyOutRow(this->workGm.dGhGm, this->ubReset, gmOffGi, bRows, GRU_GATE_SIZE * hLen,
               this->H * GRU_GATE_SIZE - GRU_GATE_SIZE * hLen, GRU_GATE_SIZE * hAligned);
    CopyOutRow(this->workGm.dhFromHGm, this->ubHPrev, batchHOff, bRows, hLen, 0, hAligned);
    SyncM3toV();
}

template <typename DTYPE>
__aicore__ inline bool GruGradKernel<DTYPE>::GateGradsScatterOk(int64_t bRows, int64_t hLen, int64_t hAligned)
{
    if constexpr (sizeof(DTYPE) != FLOAT_BYTES) {
        return false;
    } else {
        // scatter 前置（单 hTile + H%8==0 + staging 容量）之上加整拍约束 hA%VL==0：
        // scatter 循环无尾拍掩码（CreateMask 全满），StoreAlign 地址恒 32B 对齐。
        // 非整拍域回退逐门路径。整拍判定 Init 缓存。
        return GateGradsMergedOk(bRows, hLen, hAligned) && this->scatterVOk_;
    }
}

template <typename DTYPE>
__aicore__ inline void GruGradKernel<DTYPE>::ComputeGateGradsScatter(int64_t gmOffGi, int64_t batchHOff, int64_t bRows,
                                                                     int64_t hLen, int64_t hAligned)
{
    // 快路径（预取视图乒乓 + hp 乒乓消费）下 Accumulate 同步后无新 MTE2——
    // 其 SyncM2toV 传递覆盖本 VF 全部输入（gradH=V 链内序、门/hp=上步预取 MTE2 管内序），
    // 免重复事件对；LoadGates/ReadHPrev 的 MTE2 分支已标脏，此处补同步。
    if (this->vfMte2Dirty_) {
        SyncM2toV(); // 门/梯度 MTE2 装载完成
    }
    {
        const uint32_t vfVL = static_cast<uint32_t>(AscendC::GetVecLen() / sizeof(float));
        asc_vf_call<GateGradsScatterVF<float>>(
            (__ubuf__ float*)this->ubTmp.GetPhyAddr(),         // dGi staging [drp|dzp|dhn]
            (__ubuf__ float*)this->ubTmp2.GetPhyAddr(),        // dGh staging [drp|dzp|dGh_n]
            (__ubuf__ float*)this->ubHPrev.GetPhyAddr(),       // dhFromH（就地覆写 hp）
            (__ubuf__ float*)this->ubDHPrevFromH.GetPhyAddr(), // hp 保留面（Tail 消费）
            (__ubuf__ float*)this->ubGradH.GetPhyAddr(),       // gradH
            (__ubuf__ float*)this->ubUpdate.GetPhyAddr(),      // z
            (__ubuf__ float*)this->ubNew.GetPhyAddr(),         // n
            (__ubuf__ float*)this->ubHPrev.GetPhyAddr(),       // hp
            (__ubuf__ float*)this->ubHN.GetPhyAddr(),          // hn
            (__ubuf__ float*)this->ubReset.GetPhyAddr(),       // r
            static_cast<uint32_t>(bRows), static_cast<uint32_t>(hAligned), vfVL);
    }
    this->hpPreserved_ = true; // 本步 hp 已保留（Tail 单 tile 域消费）
    SyncVtoM3();               // VF scatter → MTE3（替代 V→M2→M3 传递链）
    // 整行连续写出: [rows, 3H] 平面一次 MTE3；vSyncPreDone——上方已建立 V→M3 序。
    // dGi/dGh 同参共享一份 cp（bRows/块长/行距逐步恒定, 原 2× 装配 → 1×）。
    if constexpr (sizeof(DTYPE) == FLOAT_BYTES) {
        const int64_t blockLen = GRU_GATE_SIZE * hLen * FLOAT_BYTES;
        const int64_t pitchBytes = GRU_GATE_SIZE * hAligned * FLOAT_BYTES;
        DataCopyExtParams cp(static_cast<uint16_t>(bRows), static_cast<uint32_t>(blockLen),
                             (pitchBytes - blockLen) / BLOCK_BYTES,
                             static_cast<int64_t>(this->H * GRU_GATE_SIZE - GRU_GATE_SIZE * hLen) * FLOAT_BYTES, 0);
        DataCopyPad(this->workGm.dGiGm[gmOffGi], this->ubTmp, cp);
        DataCopyPad(this->workGm.dGhGm[gmOffGi], this->ubTmp2, cp);
    } else {
        CopyOutRow(this->workGm.dGiGm, this->ubTmp, gmOffGi, bRows, GRU_GATE_SIZE * hLen,
                   this->H * GRU_GATE_SIZE - GRU_GATE_SIZE * hLen, GRU_GATE_SIZE * hAligned, true);
        CopyOutRow(this->workGm.dGhGm, this->ubTmp2, gmOffGi, bRows, GRU_GATE_SIZE * hLen,
                   this->H * GRU_GATE_SIZE - GRU_GATE_SIZE * hLen, GRU_GATE_SIZE * hAligned, true);
    }
    // DhPrevUbPath 快路径下 dhFromHGm 无 GM 读者（Accumulate 直取 ubHPrev、
    // DcciStepSlices 已跳过）——MTE3 盲写出链。慢路径（多 bTile/变长）保留 GM 写。
    if (!this->DhPrevUbPath()) {
        CopyOutRow(this->workGm.dhFromHGm, this->ubHPrev, batchHOff, bRows, hLen, 0, hAligned, true);
    }
    SyncM3toV();
}

template <typename DTYPE>
__aicore__ inline void GruGradKernel<DTYPE>::AccumulateDhPrev(int64_t tIdx)
{
    const int64_t bTile = this->vecBTile_, hTile = this->vecHTile_;
    int64_t mStart = 0, mCnt = 0;
    if (!this->GetCoreRows(mStart, mCnt)) {
        return;
    }
    if (this->tiling->isSeqLength) {
        const bool isReverse = (this->tiling->direction != 0);
        int64_t gateIdx = isReverse ? (this->T - 1 - tIdx) : tIdx;
        int64_t curBatch = this->inputGm.batchSizesGm.GetValue(gateIdx);
        if (mStart >= curBatch) {
            return;
        }
        if (mStart + mCnt > curBatch) {
            mCnt = curBatch - mStart;
        }
    }
    if (this->aivGemmDomain_) {
        const int64_t hA = ((this->H + this->alignMask) / this->alignPara) * this->alignPara;
        Add(this->ubGradH, this->dhFromHInHp_ ? this->ubHPrev : this->ubDHPrevFromH,
            this->ubGemmRes, mCnt * hA);
        return;
    }
    if (this->DhPrevUbPath()) {
        const int64_t hAligned = ((this->H + this->alignMask) / this->alignPara) * this->alignPara;
        CopyInRow(this->dhPrevF32Gm, this->ubTmp, mStart * this->H, mCnt, this->H, hAligned, 0);
        SyncM2toV();
        // dhFromH 常驻缓冲按计算路径选择（合并路径在 ubHPrev，旧路径在 ubDHPrevFromH）
        Add(this->ubGradH, this->dhFromHInHp_ ? this->ubHPrev : this->ubDHPrevFromH, this->ubTmp, mCnt * hAligned);
        return;
    }
    int64_t bTiles = (mCnt + bTile - 1) / bTile;
    int64_t hTiles = (H + hTile - 1) / hTile;
    for (int64_t bT = 0; bT < bTiles; bT++) {
        int64_t bOff = bT * bTile, bRows = bTile;
        if (bT == bTiles - 1)
            bRows = mCnt - bOff;
        for (int64_t hT = 0; hT < hTiles; hT++) {
            int64_t hOff = hT * hTile, hLen = hTile;
            if (hT == hTiles - 1)
                hLen = H - hOff;
            int64_t hAligned = ((hLen + this->alignMask) / this->alignPara) * this->alignPara;
            // dhPrevF32 为 fp32 workspace：直接 fp32 搬入（rowAlign 为 fp32 元素距）
            CopyInRow(this->dhPrevF32Gm, this->ubTmp, (mStart + bOff) * H + hOff, bRows, hLen, hAligned, 0);
            CopyInRow(this->workGm.dhFromHGm, this->ubTmp2, (mStart + bOff) * H + hOff, bRows, hLen, hAligned, 0);
            SyncM2toV();
            Add(this->ubTmp3, this->ubTmp, this->ubTmp2, bRows * hAligned);
            SyncVtoM3();
            CopyOutRow(this->workGm.dhPrevWsGm, this->ubTmp3, (mStart + bOff) * H + hOff, bRows, hLen, 0, hAligned);
            SyncM3toM2();
        }
    }
}

template <typename DTYPE>
__aicore__ inline void GruGradKernel<DTYPE>::StoreDhPrev()
{
    const int64_t bTile = this->vecBTile_, hTile = this->vecHTile_;
    int64_t mStart = 0, mCnt = 0;
    if (!this->GetCoreRows(mStart, mCnt)) {
        return;
    }
    if (this->aivGemmDomain_) {
        const int64_t hAligned = ((this->H + this->alignMask) / this->alignPara) * this->alignPara;
        CopyOutRow(this->outputGm.dhPrevGm, this->ubGradH, mStart * this->H, mCnt, this->H, 0, hAligned);
        return;
    }
    if (this->DhPrevUbPath()) {
        const int64_t hAligned = ((this->H + this->alignMask) / this->alignPara) * this->alignPara;
        CopyOutRow(this->outputGm.dhPrevGm, this->ubGradH, mStart * this->H, mCnt, this->H, 0, hAligned);
        return;
    }
    int64_t bTiles = (mCnt + bTile - 1) / bTile;
    int64_t hTiles = (H + hTile - 1) / hTile;
    for (int64_t bT = 0; bT < bTiles; bT++) {
        int64_t bOff = bT * bTile, bRows = bTile;
        if (bT == bTiles - 1)
            bRows = mCnt - bOff;
        for (int64_t hT = 0; hT < hTiles; hT++) {
            int64_t hOff = hT * hTile, hLen = hTile;
            if (hT == hTiles - 1)
                hLen = H - hOff;
            int64_t hAligned = ((hLen + this->alignMask) / this->alignPara) * this->alignPara;
            CopyInRow(this->workGm.dhPrevWsGm, this->ubTmp, (mStart + bOff) * H + hOff, bRows, hLen, hAligned, 0);
            SyncM2toM3();
            CopyOutRow(this->outputGm.dhPrevGm, this->ubTmp, (mStart + bOff) * H + hOff, bRows, hLen, 0, hAligned);
            SyncM3toM2();
        }
    }
}

#endif // _GRU_GRAD_BAND_ARCH35_
