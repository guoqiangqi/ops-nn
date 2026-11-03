/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// =============================================================================
// norm/normalize_batch/op_kernel/arch35/normalize_batch_kernel.h
// =============================================================================
//
// ROLE: NormalizeBatch kernel 模板类（Ascend 950 / arch35，RegBase 向量路径）。
//
// 数学语义（对齐 canndev TIK 实现 ops/built-in/tbe/impl/normalize_batch.py）：
//   L  = clamp(seq_len[n], 1, d)                  统计长度（运行时钳制）
//   N  = L（per_feature）/ c*L（all_features）
//   E(x)  = sum(x[0:L]) / N                       统计只用前 L 个元素
//   var   = |E(x^2) - E(x)^2| * N/(N-1)           无偏修正 + abs 防负（N<2 时 var=0）
//   y     = (x - E(x)) / (sqrt(var) + eps)        ★ eps 加在 sqrt 之后；整行 d 都被归一化
//
// 模板（TPL 双 bool 轴）：
//   IS_ALL_FEATURES=0 + IS_BIG_D=0：per_feature 行驻 UB 单遍（x 读 1 次）
//   IS_ALL_FEATURES=0 + IS_BIG_D=1：per_feature d 分段两遍（x 读 2 次）
//   IS_ALL_FEATURES=1 + IS_BIG_D=0：all_features 平面驻 UB 单遍（x 读 1 次）
//   IS_ALL_FEATURES=1 + IS_BIG_D=1：all_features 行 × d 分段两遍（x 读 2 次）
//
// 流水/同步（全显式事件，正确性优先）：
//   CopyIn(MTE2) → TQueBind EnQue/DeQue(MTE2→V) → VF 统计 → V_S → 标量 mean/rstd
//   → VF 归一化 → V_MTE3 → CopyOut(MTE3) → Free → MTE3_MTE2（buffer 复用）
//   seq_len 一次拷入 + MTE2_S 后标量 GetValue。
//
// UB 布局：rowStride = CeilAlign(d, VL) 保证行内 LoadAlign 整 VL 读取不越过行缓冲
// 末尾；[d, rowStride) 与 [L, d) 的垃圾数据由掩码保证不影响语义。
// =============================================================================

#ifndef OPS_NORM_NORMALIZE_BATCH_KERNEL_H_
#define OPS_NORM_NORMALIZE_BATCH_KERNEL_H_

#include "kernel_operator.h"
#include "normalize_batch_tiling_struct.h"

namespace NsNormalizeBatch {
using namespace AscendC;

// ─── 常量（fp32 路径）───
constexpr uint32_t NB_VL_BYTES = 256;                       // VL = 256B（dav 3510）
constexpr uint32_t NB_VL_F32 = NB_VL_BYTES / sizeof(float); // 64 lane / rep
constexpr uint32_t NB_UB_BLOCK_BYTES = 32;                  // UB datablock 32B

// ════════════════════════════════════════════════════════════════════════════
// NormalizeBatchKernel<T, IS_ALL_FEATURES, IS_BIG_D>
//   T 当前仅 float（def 侧只注册 DT_FLOAT；fp16/bf16 扩展时需加 Cast 链）
// ════════════════════════════════════════════════════════════════════════════
template <typename T, bool IS_ALL_FEATURES, bool IS_BIG_D>
class NormalizeBatchKernel {
public:
    __aicore__ inline NormalizeBatchKernel() = default;

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR seqLen, GM_ADDR y, const NormalizeBatchTilingData* tilingData,
                                TPipe* pipe)
    {
        tilingData_ = tilingData;
        pipe_ = pipe;
        xGm_.SetGlobalBuffer((__gm__ T*)x);
        seqLenGm_.SetGlobalBuffer((__gm__ int32_t*)seqLen);
        yGm_.SetGlobalBuffer((__gm__ T*)y);

        blockIdx_ = static_cast<int64_t>(GetBlockIdx());
        nDim_ = tilingData->nDim;
        cDim_ = tilingData->cDim;
        dDim_ = tilingData->dDim;
        rowStride_ = tilingData->rowStride;
        eachLoopDNum_ = tilingData->eachLoopDNum;
        epsilon_ = tilingData->epsilon;

        usedCoreNum_ = static_cast<int64_t>(tilingData->usedCoreNum);
        normalCoreProcessNum_ = tilingData->normalCoreProcessNum;
        // 末核承载尾块；usedCoreNum < 物理核数时多余核 batchCount_ = 0
        batchCount_ = (blockIdx_ == usedCoreNum_ - 1) ? tilingData->tailCoreProcessNum : normalCoreProcessNum_;
        batchStart_ = blockIdx_ * normalCoreProcessNum_;

        // 防御性夹紧（host 侧 FloorDiv 已保证 tail ≥ normal ≥ 1；此夹紧兜底 tiling 回归）：
        // 起始越界 → count=0；否则 count 不越过 batch 总量，杜绝 GM 越界读写
        totalBatch_ = IS_ALL_FEATURES ? nDim_ : (nDim_ * cDim_);
        const int64_t remain = totalBatch_ - batchStart_;
        batchCount_ = (remain > 0) ? ((batchCount_ < remain) ? batchCount_ : remain) : 0;

        // ─── UB buffer ───
        pipe_->InitBuffer(dataQue_, 2, static_cast<uint32_t>(tilingData->dataBufElems * sizeof(T)));
        pipe_->InitBuffer(seqLenBuf_, static_cast<uint32_t>(tilingData->seqLenBufSize));
        pipe_->InitBuffer(scalarBuf_, static_cast<uint32_t>(tilingData->scalarBufSize));
        scalarUb_ = scalarBuf_.Get<float>();

        // seq_len 整体拷入（GM 基址对齐；n*4B 单块），MTE2→S 后标量可读
        seqLenUb_ = seqLenBuf_.Get<int32_t>();
        DataCopyExtParams seqParams = {static_cast<uint16_t>(1), static_cast<uint32_t>(nDim_ * sizeof(int32_t)), 0, 0,
                                       0};
        DataCopyPadExtParams<int32_t> seqPad = {false, 0, 0, 0};
        DataCopyPad(seqLenUb_, seqLenGm_, seqParams, seqPad);
        PipeMte2S();
    }

    __aicore__ inline void Process()
    {
        if (blockIdx_ >= usedCoreNum_) {
            return;
        }
        for (int64_t b = 0; b < batchCount_; ++b) {
            const int64_t unit = batchStart_ + b;
            if constexpr (IS_ALL_FEATURES) {
                if constexpr (IS_BIG_D) {
                    PlaneTwoPass(unit);
                } else {
                    PlaneOnePass(unit);
                }
            } else {
                const int64_t nIdx = unit / cDim_;
                const int64_t cIdx = unit - nIdx * cDim_;
                if constexpr (IS_BIG_D) {
                    RowTwoPass(nIdx, cIdx);
                } else {
                    RowOnePass(nIdx, cIdx);
                }
            }
        }
    }

private:
    // ─── 流水事件（全显式，正确性优先）───
    // 固定事件 ID（范式同 l2_normalize_grad 的 EVENT_IDx）：FetchEventID 只窥探不占位，
    // 多次调用存在 ID 复用不确定性；每通道固定 ID 0，Set/Wait 成对即时完成，复用安全。
    static constexpr event_t NB_EVT_ID0 = static_cast<event_t>(0);

    __aicore__ inline void PipeVS()
    {
        SetFlag<HardEvent::V_S>(NB_EVT_ID0);
        WaitFlag<HardEvent::V_S>(NB_EVT_ID0);
    }

    __aicore__ inline void PipeVMte3()
    {
        SetFlag<HardEvent::V_MTE3>(NB_EVT_ID0);
        WaitFlag<HardEvent::V_MTE3>(NB_EVT_ID0);
    }

    __aicore__ inline void PipeMte3Mte2()
    {
        SetFlag<HardEvent::MTE3_MTE2>(NB_EVT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(NB_EVT_ID0);
    }

    __aicore__ inline void PipeMte2S()
    {
        SetFlag<HardEvent::MTE2_S>(NB_EVT_ID0);
        WaitFlag<HardEvent::MTE2_S>(NB_EVT_ID0);
    }

    // ─── 搬运 ───
    __aicore__ inline void CopyInRange(const LocalTensor<T>& buf, uint32_t ubElemOff, int64_t gmElemOff,
                                       uint32_t elemCnt)
    {
        DataCopyExtParams params = {static_cast<uint16_t>(1), elemCnt * static_cast<uint32_t>(sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padParams = {false, 0, 0, 0};
        DataCopyPad(buf[ubElemOff], xGm_[gmElemOff], params, padParams);
    }

    __aicore__ inline void CopyOutRange(const LocalTensor<T>& buf, uint32_t ubElemOff, int64_t gmElemOff,
                                        uint32_t elemCnt)
    {
        DataCopyExtParams params = {static_cast<uint16_t>(1), elemCnt * static_cast<uint32_t>(sizeof(T)), 0, 0, 0};
        DataCopyPad(yGm_[gmElemOff], buf[ubElemOff], params);
    }

    // ─── 统计段累加（平移域）：base[0:validCnt) 的 Σ(x−c) / Σ(x−c)² 累进 UB 标量槽 ───
    // c 为统计单元的平移量（取单元首元素，≈mean）：var = (Σ(x−c)² − (Σ(x−c))²/N)·N/(N−1)
    // 直接算 E(x²)−E(x)² 在 |mean|≫std 时（如 L=1、双元素接近）float32 发生严重抵消，
    // var 仅剩 1~2 位有效数字（TTK ST 实测 rstd 偏 0.3%+ 触发容差失败）；平移后两项
    // 与方差同量级，抵消消失（Cauchy-Schwarz 保证 S1c²/N ≤ S2c）。
    // 段间累加全程 V 域（BRC 广播读槽 + 加 + 写回）；V→S 回读由调用方每单元做一次。
    __aicore__ inline void StatsFromUb(__ubuf__ T* base, uint32_t validCnt, bool isFirst, float negShift)
    {
        const uint16_t chunkCnt = static_cast<uint16_t>((validCnt + NB_VL_F32 - 1) /
                                                        NB_VL_F32); // VF：循环变量/边界均 uint16_t
        __ubuf__ float* sumSlot = (__ubuf__ float*)scalarUb_.GetPhyAddr();
        __ubuf__ float* sumsqSlot = (__ubuf__ float*)scalarUb_.GetPhyAddr() + (NB_UB_BLOCK_BYTES / sizeof(float));
        __VEC_SCOPE__
        {
            AscendC::Reg::RegTensor<float> xReg;
            AscendC::Reg::RegTensor<float> sqReg;
            AscendC::Reg::RegTensor<float> sumAcc;
            AscendC::Reg::RegTensor<float> sqAcc;
            AscendC::Reg::RegTensor<float> dstSumReg;
            AscendC::Reg::RegTensor<float> dstSqReg;
            AscendC::Reg::RegTensor<float> accReg;
            AscendC::Reg::RegTensor<float> zeroReg;
            AscendC::Reg::MaskReg allMask = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
            // 尾块掩码外垃圾 lane 显式清零后全掩码累加（范式同 foreach_norm：不依赖掩码外保持语义）
            AscendC::Reg::MaskReg oneMask = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::VL1>();
            AscendC::Reg::Duplicate(zeroReg, 0.0f, allMask);
            AscendC::Reg::Duplicate(sumAcc, 0.0f, allMask);
            AscendC::Reg::Duplicate(sqAcc, 0.0f, allMask);
            for (uint16_t i = 0; i < chunkCnt; ++i) {
                uint32_t remain = validCnt - static_cast<uint32_t>(i) * NB_VL_F32;
                uint32_t cnt = (remain > NB_VL_F32) ? NB_VL_F32 : remain;
                AscendC::Reg::MaskReg m = AscendC::Reg::UpdateMask<float>(cnt);
                AscendC::Reg::LoadAlign(xReg, base + static_cast<uint32_t>(i) * NB_VL_F32);
                AscendC::Reg::Select(xReg, xReg, zeroReg, m); // 掩码外 lane 置 0，垃圾不入和
                AscendC::Reg::Adds(xReg, xReg, negShift, m); // 平移到 c 邻域（掩码外已为 0，保持 0−c 后再清）
                AscendC::Reg::Select(xReg, xReg, zeroReg, m); // 再清掩码外 lane（Adds 只该动有效 lane）
                AscendC::Reg::Add(sumAcc, xReg, sumAcc, allMask);
                AscendC::Reg::Mul(sqReg, xReg, xReg, allMask);
                AscendC::Reg::Add(sqAcc, sqReg, sqAcc, allMask);
            }
            // 两次 Reduce 全部完成后统一存储（独立目的寄存器，消除背靠背 store 调度冒险）
            AscendC::Reg::Reduce<AscendC::Reg::ReduceType::SUM>(dstSumReg, sumAcc, allMask);
            AscendC::Reg::Reduce<AscendC::Reg::ReduceType::SUM>(dstSqReg, sqAcc, allMask);
            // 累进标量槽：首段直接写，后续段 BRC 广播读槽 + lane0 加 + 写回（V 域跨段累加）
            if (isFirst) {
                AscendC::Reg::StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(sumSlot, dstSumReg,
                                                                                                 oneMask);
                AscendC::Reg::StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(sumsqSlot, dstSqReg,
                                                                                                 oneMask);
            } else {
                // 跨 __VEC_SCOPE__ 的 VF store→VF load（前段 StoreAlign 写槽 → 本段 BRC 读槽）
                // 必须显式内存屏障（范式同 l2_normalize_grad 的 LocalMemBar）：
                // 无屏障时 load 可能读到未排干的陈旧槽值，多段场景偶发统计量垃圾。
                AscendC::Reg::LocalMemBar<AscendC::Reg::MemType::VEC_STORE, AscendC::Reg::MemType::VEC_LOAD>();
                AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(accReg, sumSlot);
                AscendC::Reg::Add(accReg, accReg, dstSumReg, oneMask);
                AscendC::Reg::StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(sumSlot, accReg,
                                                                                                 oneMask);
                AscendC::Reg::LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(accReg, sumsqSlot);
                AscendC::Reg::Add(accReg, accReg, dstSqReg, oneMask);
                AscendC::Reg::StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(sumsqSlot, accReg,
                                                                                                 oneMask);
            }
        }
    }

    // ─── 统计单元收口：V→S 一次回读 sum/sumsq ───
    __aicore__ inline void ReadStatsSlots(float& sum, float& sumsq)
    {
        PipeVS();
        sum = scalarUb_.GetValue(0);
        sumsq = scalarUb_.GetValue(NB_UB_BLOCK_BYTES / sizeof(float));
    }

    // ─── 归一化：base[0:cnt) 原位 (x+neMeanHi+neMeanLo)*rstd（整行 d 都处理，含 [L, d) 段）───
    // 双 float 补偿加：近常量数据下 (x−mean) 强消没，单条 Adds 的舍入在半 ULP(mean) 量级，
    // 拆 hi/lo 两连 Adds 后舍入降到 ULP(x−mean) 量级（误差随 rstd 放大前先压 3~4 个数量级）。
    __aicore__ inline void NormalizeInUb(__ubuf__ T* base, uint32_t cnt, float neMeanHi, float neMeanLo, float rstd)
    {
        const uint16_t chunkCnt = static_cast<uint16_t>((cnt + NB_VL_F32 - 1) / NB_VL_F32);
        __VEC_SCOPE__
        {
            AscendC::Reg::RegTensor<float> xReg;
            for (uint16_t i = 0; i < chunkCnt; ++i) { // VF 约束：循环变量必须 uint16_t
                uint32_t remain = cnt - static_cast<uint32_t>(i) * NB_VL_F32;
                uint32_t c = (remain > NB_VL_F32) ? NB_VL_F32 : remain;
                AscendC::Reg::MaskReg m = AscendC::Reg::UpdateMask<float>(c);
                AscendC::Reg::LoadAlign(xReg, base + static_cast<uint32_t>(i) * NB_VL_F32);
                AscendC::Reg::Adds(xReg, xReg, neMeanHi, m);
                AscendC::Reg::Adds(xReg, xReg, neMeanLo, m); // Fast2Sum 残差补偿
                AscendC::Reg::Muls(xReg, xReg, rstd, m);
                AscendC::Reg::StoreAlign(base + static_cast<uint32_t>(i) * NB_VL_F32, xReg, m);
            }
        }
    }

    // ─── 标量统计（平移域收口）：mean = c + S1c/N；var = (S2c − S1c²/N)·N/(N−1) ───
    // abs 防负 + N<2 保护 / rstd = 1/(std+eps)（★ eps 加在 sqrt 之后，对齐 TIK）───
    // mean 以 hi/lo 双 float 返回：近常量数据（std≪|mean|）时 rstd 极大，mean 的
    // fp32 表示误差（半 ULP）会被放大数万倍（TTK ST 实测 near-const 族 matched_ratio
    // 92%~97%），Fast2Sum 残差消除该误差（范式同 l2_normalize_grad double-float）。
    __aicore__ inline void ComputeMeanRstd(float shift, float s1c, float s2c, int64_t n, float& neMeanHi,
                                           float& neMeanLo, float& rstd)
    {
        if (n < 1) {
            n = 1; // ClampSeqLen 已保证 ≥1，双保险
        }
        const float nF = static_cast<float>(n);
        const float r = s1c / nF;
        const float meanHi = shift + r;
        const float meanLo = (shift - meanHi) + r; // Fast2Sum 残差（|shift| ≥ |r| 时精确）
        float var = 0.0f;
        if (n >= 2) {
            var = s2c / nF - (s1c / nF) * (s1c / nF);     // 平移域：两项与 var 同量级，无抵消
            var = (var < 0.0f) ? -var : var;              // abs 防负（对齐 TIK vabs）
            var = var * (nF / static_cast<float>(n - 1)); // 无偏修正 N/(N-1)
        }
        const float stdDev = sqrt(var);
        rstd = 1.0f / (stdDev + epsilon_); // ★ eps 加在 sqrt 之后（对齐 TIK）
        neMeanHi = -meanHi;
        neMeanLo = -meanLo;
    }

    // ─── seq_len 运行时钳制 [1, d]（TIK 无防御，950 版补上）───
    __aicore__ inline int64_t ClampSeqLen(int64_t nIdx)
    {
        int64_t len = static_cast<int64_t>(seqLenUb_.GetValue(nIdx));
        if (len < 1) {
            len = 1;
        }
        if (len > dDim_) {
            len = dDim_;
        }
        return len;
    }

    // ══════════════════ per_feature：单行 (n, c, :) ══════════════════

    // SmallD：行驻 UB 单遍（x 读 1 次）
    __aicore__ inline void RowOnePass(int64_t nIdx, int64_t cIdx)
    {
        const int64_t gmRow = (nIdx * cDim_ + cIdx) * dDim_;
        const int64_t len = ClampSeqLen(nIdx);
        LocalTensor<T> buf = dataQue_.AllocTensor<T>();
        CopyInRange(buf, 0, gmRow, static_cast<uint32_t>(dDim_));
        dataQue_.EnQue(buf);
        buf = dataQue_.DeQue<T>(); // MTE2→V
        PipeMte2S();               // MTE2→S：标量读首元素作统计平移量
        const float shift = buf.GetValue(0);
        StatsFromUb((__ubuf__ T*)buf.GetPhyAddr(), static_cast<uint32_t>(len), true, -shift);
        float s1c = 0.0f;
        float s2c = 0.0f;
        ReadStatsSlots(s1c, s2c);
        float neMeanHi = 0.0f;
        float neMeanLo = 0.0f;
        float rstd = 0.0f;
        ComputeMeanRstd(shift, s1c, s2c, len, neMeanHi, neMeanLo, rstd);
        NormalizeInUb((__ubuf__ T*)buf.GetPhyAddr(), static_cast<uint32_t>(dDim_), neMeanHi, neMeanLo, rstd);
        PipeVMte3();
        CopyOutRange(buf, 0, gmRow, static_cast<uint32_t>(dDim_));
        dataQue_.FreeTensor(buf);
        PipeMte3Mte2(); // buffer 复用：MTE3 读完成 → 下一行 MTE2 写
    }

    // BigD：d 分段两遍（统计趟 + 归一化趟，x 读 2 次）
    __aicore__ inline void RowTwoPass(int64_t nIdx, int64_t cIdx)
    {
        const int64_t gmRow = (nIdx * cDim_ + cIdx) * dDim_;
        const int64_t len = ClampSeqLen(nIdx);
        // 统计趟：[0, len) 分段累加（平移域；首元素经 MTE2→S 标量读作平移量）
        float shift = 0.0f;
        for (int64_t off = 0; off < len; off += eachLoopDNum_) {
            const uint32_t cnt = static_cast<uint32_t>((len - off) > eachLoopDNum_ ? eachLoopDNum_ : (len - off));
            LocalTensor<T> buf = dataQue_.AllocTensor<T>();
            CopyInRange(buf, 0, gmRow + off, cnt);
            dataQue_.EnQue(buf);
            buf = dataQue_.DeQue<T>();
            if (off == 0) {
                PipeMte2S(); // MTE2→S：标量读首元素
                shift = buf.GetValue(0);
            }
            StatsFromUb((__ubuf__ T*)buf.GetPhyAddr(), cnt, off == 0, -shift);
            dataQue_.FreeTensor(buf);
        }
        float s1c = 0.0f;
        float s2c = 0.0f;
        ReadStatsSlots(s1c, s2c);
        float neMeanHi = 0.0f;
        float neMeanLo = 0.0f;
        float rstd = 0.0f;
        ComputeMeanRstd(shift, s1c, s2c, len, neMeanHi, neMeanLo, rstd);
        // 归一化趟：[0, d) 分段变换并写回
        for (int64_t off = 0; off < dDim_; off += eachLoopDNum_) {
            const uint32_t cnt = static_cast<uint32_t>((dDim_ - off) > eachLoopDNum_ ? eachLoopDNum_ : (dDim_ - off));
            LocalTensor<T> buf = dataQue_.AllocTensor<T>();
            CopyInRange(buf, 0, gmRow + off, cnt);
            dataQue_.EnQue(buf);
            buf = dataQue_.DeQue<T>();
            NormalizeInUb((__ubuf__ T*)buf.GetPhyAddr(), cnt, neMeanHi, neMeanLo, rstd);
            PipeVMte3();
            CopyOutRange(buf, 0, gmRow + off, cnt);
            dataQue_.FreeTensor(buf);
            PipeMte3Mte2();
        }
    }

    // ══════════════════ all_features：单平面 (n, :, :) ══════════════════

    // SmallD：平面（c 行）驻 UB 单遍（x 读 1 次）；行距 rowStride 保证 LoadAlign 安全
    __aicore__ inline void PlaneOnePass(int64_t nIdx)
    {
        const int64_t planeBase = nIdx * cDim_ * dDim_;
        const int64_t len = ClampSeqLen(nIdx);
        const int64_t nCnt = cDim_ * len;
        LocalTensor<T> buf = dataQue_.AllocTensor<T>();
        for (int64_t r = 0; r < cDim_; ++r) {
            CopyInRange(buf, static_cast<uint32_t>(r * rowStride_), planeBase + r * dDim_,
                        static_cast<uint32_t>(dDim_));
        }
        dataQue_.EnQue(buf);
        buf = dataQue_.DeQue<T>(); // MTE2→V
        PipeMte2S();               // MTE2→S：标量读平面首元素作统计平移量
        const float shift = buf.GetValue(0);
        for (int64_t r = 0; r < cDim_; ++r) {
            StatsFromUb((__ubuf__ T*)buf.GetPhyAddr() + r * rowStride_, static_cast<uint32_t>(len), r == 0, -shift);
        }
        float s1c = 0.0f;
        float s2c = 0.0f;
        ReadStatsSlots(s1c, s2c);
        float neMeanHi = 0.0f;
        float neMeanLo = 0.0f;
        float rstd = 0.0f;
        ComputeMeanRstd(shift, s1c, s2c, nCnt, neMeanHi, neMeanLo, rstd);
        for (int64_t r = 0; r < cDim_; ++r) {
            NormalizeInUb((__ubuf__ T*)buf.GetPhyAddr() + r * rowStride_, static_cast<uint32_t>(dDim_), neMeanHi,
                          neMeanLo, rstd);
        }
        PipeVMte3();
        for (int64_t r = 0; r < cDim_; ++r) {
            CopyOutRange(buf, static_cast<uint32_t>(r * rowStride_), planeBase + r * dDim_,
                         static_cast<uint32_t>(dDim_));
        }
        dataQue_.FreeTensor(buf);
        PipeMte3Mte2();
    }

    // BigD：行 × d 分段两遍（x 读 2 次）
    __aicore__ inline void PlaneTwoPass(int64_t nIdx)
    {
        const int64_t planeBase = nIdx * cDim_ * dDim_;
        const int64_t len = ClampSeqLen(nIdx);
        const int64_t nCnt = cDim_ * len;
        // 统计趟：逐行分段累加（平移域；首段元素经 MTE2→S 标量读作平移量）
        float shift = 0.0f;
        for (int64_t r = 0; r < cDim_; ++r) {
            const int64_t rowBase = planeBase + r * dDim_;
            for (int64_t off = 0; off < len; off += eachLoopDNum_) {
                const uint32_t cnt = static_cast<uint32_t>((len - off) > eachLoopDNum_ ? eachLoopDNum_ : (len - off));
                LocalTensor<T> buf = dataQue_.AllocTensor<T>();
                CopyInRange(buf, 0, rowBase + off, cnt);
                dataQue_.EnQue(buf);
                buf = dataQue_.DeQue<T>();
                if (r == 0 && off == 0) {
                    PipeMte2S(); // MTE2→S：标量读首元素
                    shift = buf.GetValue(0);
                }
                StatsFromUb((__ubuf__ T*)buf.GetPhyAddr(), cnt, r == 0 && off == 0, -shift);
                dataQue_.FreeTensor(buf);
            }
        }
        float s1c = 0.0f;
        float s2c = 0.0f;
        ReadStatsSlots(s1c, s2c);
        float neMeanHi = 0.0f;
        float neMeanLo = 0.0f;
        float rstd = 0.0f;
        ComputeMeanRstd(shift, s1c, s2c, nCnt, neMeanHi, neMeanLo, rstd);
        // 归一化趟：逐行分段变换并写回
        for (int64_t r = 0; r < cDim_; ++r) {
            const int64_t rowBase = planeBase + r * dDim_;
            for (int64_t off = 0; off < dDim_; off += eachLoopDNum_) {
                const uint32_t cnt = static_cast<uint32_t>((dDim_ - off) > eachLoopDNum_ ? eachLoopDNum_ :
                                                                                           (dDim_ - off));
                LocalTensor<T> buf = dataQue_.AllocTensor<T>();
                CopyInRange(buf, 0, rowBase + off, cnt);
                dataQue_.EnQue(buf);
                buf = dataQue_.DeQue<T>();
                NormalizeInUb((__ubuf__ T*)buf.GetPhyAddr(), cnt, neMeanHi, neMeanLo, rstd);
                PipeVMte3();
                CopyOutRange(buf, 0, rowBase + off, cnt);
                dataQue_.FreeTensor(buf);
                PipeMte3Mte2();
            }
        }
    }

    // ─── 成员 ───
    TPipe* pipe_ = nullptr;
    const NormalizeBatchTilingData* tilingData_ = nullptr;
    TQue<QuePosition::VECIN, 2> dataQue_; // DeQue 产生 MTE2→V 序；TQueBind<VECIN,VECOUT> 为 MTE2→MTE3
                                          // 直通设计，VF 消费缺 MTE2→V 同步会读到未落盘数据（统计趟竞态）
    TBuf<QuePosition::VECCALC> seqLenBuf_;
    TBuf<QuePosition::VECCALC> scalarBuf_;
    GlobalTensor<T> xGm_;
    GlobalTensor<int32_t> seqLenGm_;
    GlobalTensor<T> yGm_;
    LocalTensor<int32_t> seqLenUb_;
    LocalTensor<float> scalarUb_;

    int64_t blockIdx_ = 0;
    int64_t nDim_ = 0;
    int64_t cDim_ = 0;
    int64_t dDim_ = 0;
    int64_t rowStride_ = 0;
    int64_t eachLoopDNum_ = 0;
    float epsilon_ = 0.0f;

    int64_t usedCoreNum_ = 0;
    int64_t normalCoreProcessNum_ = 0;
    int64_t batchStart_ = 0;
    int64_t batchCount_ = 0;
    int64_t totalBatch_ = 0;
};

} // namespace NsNormalizeBatch

#endif // OPS_NORM_NORMALIZE_BATCH_KERNEL_H_
