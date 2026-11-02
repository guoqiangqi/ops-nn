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
    __aicore__ inline void PipeVS()
    {
        event_t e = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
        SetFlag<HardEvent::V_S>(e);
        WaitFlag<HardEvent::V_S>(e);
    }

    __aicore__ inline void PipeVMte3()
    {
        event_t e = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(e);
        WaitFlag<HardEvent::V_MTE3>(e);
    }

    __aicore__ inline void PipeMte3Mte2()
    {
        event_t e = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));
        SetFlag<HardEvent::MTE3_MTE2>(e);
        WaitFlag<HardEvent::MTE3_MTE2>(e);
    }

    __aicore__ inline void PipeMte2S()
    {
        event_t e = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
        SetFlag<HardEvent::MTE2_S>(e);
        WaitFlag<HardEvent::MTE2_S>(e);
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

    // ─── 统计：base[0:validCnt) 的 sum / sumsq（掩码累加 + Reduce，pad/L 外垃圾不入和）───
    __aicore__ inline void StatsFromUb(__ubuf__ T* base, uint32_t validCnt, float& sum, float& sumsq)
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
            AscendC::Reg::RegTensor<float> dstReg;
            AscendC::Reg::MaskReg allMask = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
            // VF 约束：UpdateMask 形参为 uint32_t&（非 const 左值）；循环变量必须 uint16_t
            uint32_t oneCnt = 1U;
            AscendC::Reg::MaskReg oneMask = AscendC::Reg::UpdateMask<float>(oneCnt);
            AscendC::Reg::Duplicate(sumAcc, 0.0f);
            AscendC::Reg::Duplicate(sqAcc, 0.0f);
            for (uint16_t i = 0; i < chunkCnt; ++i) {
                uint32_t remain = validCnt - static_cast<uint32_t>(i) * NB_VL_F32;
                uint32_t cnt = (remain > NB_VL_F32) ? NB_VL_F32 : remain;
                AscendC::Reg::MaskReg m = AscendC::Reg::UpdateMask<float>(cnt);
                AscendC::Reg::LoadAlign(xReg, base + static_cast<uint32_t>(i) * NB_VL_F32);
                AscendC::Reg::Add(sumAcc, xReg, sumAcc, m); // 掩码外 lane 保持（累计器仅有效 lane 变化）
                AscendC::Reg::Mul(sqReg, xReg, xReg, m);
                AscendC::Reg::Add(sqAcc, sqReg, sqAcc, m);
            }
            AscendC::Reg::Reduce<AscendC::Reg::ReduceType::SUM>(dstReg, sumAcc, allMask);
            AscendC::Reg::StoreAlign(sumSlot, dstReg, oneMask);
            AscendC::Reg::Reduce<AscendC::Reg::ReduceType::SUM>(dstReg, sqAcc, allMask);
            AscendC::Reg::StoreAlign(sumsqSlot, dstReg, oneMask);
        }
        PipeVS();
        sum = scalarUb_.GetValue(0);
        sumsq = scalarUb_.GetValue(NB_UB_BLOCK_BYTES / sizeof(float));
    }

    // ─── 归一化：base[0:cnt) 原位 (x+neMean)*rstd（整行 d 都处理，含 [L, d) 段）───
    __aicore__ inline void NormalizeInUb(__ubuf__ T* base, uint32_t cnt, float neMean, float rstd)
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
                AscendC::Reg::Adds(xReg, xReg, neMean, m);
                AscendC::Reg::Muls(xReg, xReg, rstd, m);
                AscendC::Reg::StoreAlign(base + static_cast<uint32_t>(i) * NB_VL_F32, xReg, m);
            }
        }
    }

    // ─── 标量统计：mean / var（无偏 + abs 防负 + N<2 保护）/ rstd = 1/(std+eps) ───
    __aicore__ inline void ComputeMeanRstd(float sum, float sumsq, int64_t n, float& neMean, float& rstd)
    {
        if (n < 1) {
            n = 1; // ClampSeqLen 已保证 ≥1，双保险
        }
        const float nF = static_cast<float>(n);
        const float mean = sum / nF;
        float var = 0.0f;
        if (n >= 2) {
            var = sumsq / nF - mean * mean;
            var = (var < 0.0f) ? -var : var;              // abs 防负（对齐 TIK vabs）
            var = var * (nF / static_cast<float>(n - 1)); // 无偏修正 N/(N-1)
        }
        const float stdDev = sqrt(var);
        rstd = 1.0f / (stdDev + epsilon_); // ★ eps 加在 sqrt 之后（对齐 TIK）
        neMean = -mean;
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
        float sum = 0.0f;
        float sumsq = 0.0f;
        StatsFromUb((__ubuf__ T*)buf.GetPhyAddr(), static_cast<uint32_t>(len), sum, sumsq);
        float neMean = 0.0f;
        float rstd = 0.0f;
        ComputeMeanRstd(sum, sumsq, len, neMean, rstd);
        NormalizeInUb((__ubuf__ T*)buf.GetPhyAddr(), static_cast<uint32_t>(dDim_), neMean, rstd);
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
        float sum = 0.0f;
        float sumsq = 0.0f;
        // 统计趟：[0, len) 分段累加
        for (int64_t off = 0; off < len; off += eachLoopDNum_) {
            const uint32_t cnt = static_cast<uint32_t>((len - off) > eachLoopDNum_ ? eachLoopDNum_ : (len - off));
            LocalTensor<T> buf = dataQue_.AllocTensor<T>();
            CopyInRange(buf, 0, gmRow + off, cnt);
            dataQue_.EnQue(buf);
            buf = dataQue_.DeQue<T>();
            float s = 0.0f;
            float s2 = 0.0f;
            StatsFromUb((__ubuf__ T*)buf.GetPhyAddr(), cnt, s, s2);
            sum += s;
            sumsq += s2;
            dataQue_.FreeTensor(buf);
        }
        float neMean = 0.0f;
        float rstd = 0.0f;
        ComputeMeanRstd(sum, sumsq, len, neMean, rstd);
        // 归一化趟：[0, d) 分段变换并写回
        for (int64_t off = 0; off < dDim_; off += eachLoopDNum_) {
            const uint32_t cnt = static_cast<uint32_t>((dDim_ - off) > eachLoopDNum_ ? eachLoopDNum_ : (dDim_ - off));
            LocalTensor<T> buf = dataQue_.AllocTensor<T>();
            CopyInRange(buf, 0, gmRow + off, cnt);
            dataQue_.EnQue(buf);
            buf = dataQue_.DeQue<T>();
            NormalizeInUb((__ubuf__ T*)buf.GetPhyAddr(), cnt, neMean, rstd);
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
        float sum = 0.0f;
        float sumsq = 0.0f;
        for (int64_t r = 0; r < cDim_; ++r) {
            float s = 0.0f;
            float s2 = 0.0f;
            StatsFromUb((__ubuf__ T*)buf.GetPhyAddr() + r * rowStride_, static_cast<uint32_t>(len), s, s2);
            sum += s;
            sumsq += s2;
        }
        float neMean = 0.0f;
        float rstd = 0.0f;
        ComputeMeanRstd(sum, sumsq, nCnt, neMean, rstd);
        for (int64_t r = 0; r < cDim_; ++r) {
            NormalizeInUb((__ubuf__ T*)buf.GetPhyAddr() + r * rowStride_, static_cast<uint32_t>(dDim_), neMean, rstd);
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
        float sum = 0.0f;
        float sumsq = 0.0f;
        // 统计趟：逐行分段累加
        for (int64_t r = 0; r < cDim_; ++r) {
            const int64_t rowBase = planeBase + r * dDim_;
            for (int64_t off = 0; off < len; off += eachLoopDNum_) {
                const uint32_t cnt = static_cast<uint32_t>((len - off) > eachLoopDNum_ ? eachLoopDNum_ : (len - off));
                LocalTensor<T> buf = dataQue_.AllocTensor<T>();
                CopyInRange(buf, 0, rowBase + off, cnt);
                dataQue_.EnQue(buf);
                buf = dataQue_.DeQue<T>();
                float s = 0.0f;
                float s2 = 0.0f;
                StatsFromUb((__ubuf__ T*)buf.GetPhyAddr(), cnt, s, s2);
                sum += s;
                sumsq += s2;
                dataQue_.FreeTensor(buf);
            }
        }
        float neMean = 0.0f;
        float rstd = 0.0f;
        ComputeMeanRstd(sum, sumsq, nCnt, neMean, rstd);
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
                NormalizeInUb((__ubuf__ T*)buf.GetPhyAddr(), cnt, neMean, rstd);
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
    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, 2> dataQue_;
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
