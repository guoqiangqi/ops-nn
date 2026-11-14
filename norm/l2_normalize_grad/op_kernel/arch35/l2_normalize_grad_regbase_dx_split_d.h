/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 *
 * NOTE: Portions of this code were AI-generated and have been technically reviewed for functional accuracy.
 */

/*!
 * \file l2_normalize_grad_regbase_dx_split_d.h
 * \brief L2NormalizeGrad DX split-D kernel (TilingKey 7010).
 *
 * Applies when inner == 1 but D (reduced-axis length) exceeds UB. The row is streamed in chunks
 * of tilingData.ubFactorElems (host 反推). Pass 1 (FormerProcess) reduces each chunk (sum(x*x), sum(y*dy)) into a
 * per-chunk accumulator buffer, then reduces the accumulators to per-row scalars sq/s. Pass 2
 * (LatterProcess) re-streams the row and writes dx = (dy - y*s) / max(sqrt(sq), eps).
 */
#ifndef L2_NORMALIZE_GRAD_REGBASE_DX_SPLIT_D_H
#define L2_NORMALIZE_GRAD_REGBASE_DX_SPLIT_D_H

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "l2_normalize_grad_regbase_base.h"

namespace L2NormalizeGrad {
using namespace AscendC;

constexpr uint32_t SPLIT_D_MAX_CHUNKS = 256; // 累加槽数; chunk 数超过它时按组累加(D 无上限)
// s 的补偿残差在 UB 里的槽位: 取 8(32B)而非 1, 因为 UB 向量读要求 32B 对齐。
constexpr int32_t S_LO_SLOT = 8;

// s = sum(y*dy) 的补偿求和(double-float)见 regbase_common.h 的 TwoSumVec / DfAccumScalar。
// 本模板只对 s 做: sq = sum(x*x) 全为正、条件数为 1, 无对消, 不需要补偿。

template <typename T_X>
class RegbaseDxSplitD : public RegbaseDxBase<T_X> {
    using Base = RegbaseDxBase<T_X>;
    using Base::blockFactor_;
    using Base::CopyIn2D;
    using Base::CopyOut2D;
    using Base::coreIdx_;
    using Base::dxGm_;
    using Base::dyGm_;
    using Base::eps_;
    using Base::InitCommon;
    using Base::InitQueues;
    using Base::Ppipe_;
    using Base::tiling_;
    using Base::usedCoreNum_;
    using Base::xGm_;
    using Base::yGm_;

public:
    __aicore__ inline RegbaseDxSplitD(TPipe* pipe, const L2NormalizeGradTilingData* tilingData) : Base(pipe, tilingData)
    {}

    __aicore__ inline void Init(__gm__ uint8_t* x, __gm__ uint8_t* y, __gm__ uint8_t* dy, __gm__ uint8_t* dx,
                                __gm__ uint8_t* workspace)
    {
        rows_ = tiling_->outer;
        cols_ = tiling_->dimLen; // D
        dSplit_ = tiling_->dSplit;
        dSliceLen_ = tiling_->dSliceLen;
        wsStride_ = tiling_->wsStride;
        if (!InitCommon(x, y, dy, dx, cols_, dSplit_ <= 1)) {
            return; // 本核无任务
        }
        if (dSplit_ > 1) {
            // 跨核归约的每核固定槽位: sq / s_hi / s_lo 三段。
            wsGm_.SetGlobalBuffer((__gm__ float*)AscendC::GetUserWorkspace(workspace));
        }
        ubFactorD_ = tiling_->ubFactorElems; // 2VL 对齐的分块长度,由 host 从 ubSize 反推下发
        numChunks_ = tiling_->numChunks;     // host 下发,内核不再 DivCeil

        // UB 尺寸一律透传 host 下发值,内核不自行推算(见 tiling_data 注释)
        InitQueues(inQueueX_, inQueueY_, inQueueDy_, outQueueDx_);
        Ppipe_->InitBuffer(reduceBufSq_, tiling_->reduceBufBytes);
        Ppipe_->InitBuffer(accumBufSq_, tiling_->accumBufBytes);
        Ppipe_->InitBuffer(accumBufS_, tiling_->accumBufBytes);
        Ppipe_->InitBuffer(tmpSumSqBuf_, tiling_->tmpBufBytes);
        Ppipe_->InitBuffer(tmpSumSBuf_, tiling_->tmpBufBytes);
    }

    __aicore__ inline void Process()
    {
        uint32_t coreIdx = GetBlockIdx();
        if (coreIdx >= usedCoreNum_) {
            return;
        }
        if (dSplit_ > 1) {
            // outer < 核数时每条归约轴再切 dSplit 片, 每核负责 (1 行, 1 片), 片间结果跨核求和(issue #66)。
            int64_t rowIdx = static_cast<int64_t>(coreIdx) / dSplit_;
            int64_t sliceIdx = static_cast<int64_t>(coreIdx) % dSplit_;
            int64_t dStart = sliceIdx * dSliceLen_;
            int64_t dEnd = Min(dStart + dSliceLen_, cols_);
            FormerProcess(rowIdx, dStart, dEnd, true);
            WritePartial(rowIdx * dSplit_ + sliceIdx);
            WsCacheFlush(wsGm_); // 写侧: clean(写回 L2/GM)
            SyncAll();
            WsCacheInvalidate(wsGm_); // 读侧: clean+invalidate, 否则读到本核旧副本
            CombinePartials(rowIdx);
            LatterProcess(rowIdx, dStart, dEnd);
            return;
        }
        int64_t blockTail = rows_ - (usedCoreNum_ - 1) * blockFactor_;
        int64_t calcRowNum = coreIdx == usedCoreNum_ - 1 ? blockTail : blockFactor_;
        for (int64_t rowIdx = 0; rowIdx < calcRowNum; rowIdx++) {
            FormerProcess(rowIdx, 0, cols_, false);
            LatterProcess(rowIdx, 0, cols_);
        }
    }

    // 把本核负责的 [colStart, colEnd) 片段的 (sum x², sum y·dy) 写到 workspace 的固定槽位。
    __aicore__ inline void WritePartial(int64_t slot)
    {
        const int64_t base = slot * wsStride_;
        wsGm_.SetValue(base, resSq_);
        wsGm_.SetValue(base + 1, resHi_);
        wsGm_.SetValue(base + 2, resLo_);
    }

    // 把同一行所有片的 (hi, lo) 按固定顺序(double-float)合并 → 正确舍入的 sq / s。
    __aicore__ inline void CombinePartials(int64_t rowIdx)
    {
        LocalTensor<float> tmpSumSqLocal = tmpSumSqBuf_.Get<float>();
        LocalTensor<float> tmpSumSLocal = tmpSumSBuf_.Get<float>();
        float sqHi = 0.0f;
        float sqLo = 0.0f;
        float sHi = 0.0f;
        float sLo = 0.0f;
        for (int64_t slice = 0; slice < dSplit_; slice++) {
            const int64_t base = (rowIdx * dSplit_ + slice) * wsStride_;
            DfAccumScalar(sqHi, sqLo, wsGm_.GetValue(base), 0.0f);
            DfAccumScalar(sHi, sLo, wsGm_.GetValue(base + 1), wsGm_.GetValue(base + 2));
        }
        tmpSumSqLocal.SetValue(0, sqHi + sqLo);
        // s 保留 (hi, lo) 两段供 LatterProcess 逐元素参与分子, 先合成 fp32 会丢掉补偿残差。
        // lo 落在 slot 8(32B 对齐)而非 slot 1。
        tmpSumSLocal.SetValue(0, sHi);
        tmpSumSLocal.SetValue(S_LO_SLOT, sLo);
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
    }

    // Reduce [colStart, colEnd) of a row into per-row scalars sq (sum x*x) and s (sum y*dy).
    __aicore__ inline void FormerProcess(int64_t rowIdx, int64_t colStart, int64_t colEnd, bool crossCore)
    {
        LocalTensor<float> accumSqLocal = accumBufSq_.Get<float>();
        LocalTensor<float> accumSLocal = accumBufS_.Get<float>();
        LocalTensor<float> tmpSumSqLocal = tmpSumSqBuf_.Get<float>();
        LocalTensor<float> tmpSumSLocal = tmpSumSBuf_.Get<float>();
        // accum 缓冲固定 SPLIT_D_MAX_CHUNKS(=256) 个槽。chunk 数超过它时必须**按组**累加
        // (组内向量规约 + 组间标量累加), 不能按 numChunks_ 直接 Duplicate/写槽:
        // issue #31 的 1 维 D=1.51e8 需要约 3.7 万个槽, 原实现直接 Duplicate(accum, 0, 36928) 就把
        // 256 槽的缓冲写穿 → errcode 341(VEC 访问 UB 越界)。分组后 D 不再有上限。
        const int64_t maxSlots = static_cast<int64_t>(SPLIT_D_MAX_CHUNKS);
        // sq 与 s 都走 (hi, lo) 补偿累加: 组间顺序加法每次舍 0.5 ULP, 十几组可积到 ~1.8 ULP,
        // 使 n 和 dx 整体按相对量偏(issue #56)。组内 ReduceSum 是树形, 误差可忽略。
        float totalSqHi = 0.0f;
        float totalSqLo = 0.0f;
        totalSHi_ = 0.0f;
        totalSLo_ = 0.0f;
        int64_t colIdx = colStart;
        while (colIdx < colEnd) {
            int64_t remainChunks = DivCeil(colEnd - colIdx, ubFactorD_);
            int64_t groupSlots = Min(remainChunks, maxSlots);
            // 不清零、不对齐: 归约范围直接取真实槽数 groupSlots,ReduceSum<AR> 对非 32B 对齐的
            // 末轴走 ReduceARReuseSourceUnAligned 分支,pad 槽根本不进入归约,自然无需 Duplicate。
            for (int64_t slot = 0; slot < groupSlots; slot++, colIdx += ubFactorD_) {
                int64_t cnt = Min(ubFactorD_, colEnd - colIdx);
                ReduceChunk(rowIdx, colIdx, cnt, accumSqLocal, accumSLocal, slot);
                DfAccumScalar(totalSHi_, totalSLo_, chunkHi_, chunkLo_);
            }
            uint32_t accShape[2] = {1U, static_cast<uint32_t>(groupSlots)};
            AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR, true>(tmpSumSqLocal, accumSqLocal, accShape, false);
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            DfAccumScalar(totalSqHi, totalSqLo, tmpSumSqLocal.GetValue(0), 0.0f);
            // s 的跨块合并在 ReduceChunk 里已按 double-float 逐块累进到 (totalSHi_, totalSLo_),
            // 这里不再有 s 的组级 ReduceSum。
        }
        resSq_ = totalSqHi + totalSqLo; // 补偿残差到此并回主值, 全程只在落 fp32 时舍这一次
        resHi_ = totalSHi_;
        resLo_ = totalSLo_;
        if (!crossCore) {
            // 组间总和写回 slot0, 供 LatterProcess 以 DIST_BRC_B32 广播读取。
            // s 到这里才把补偿残差并回主值——全程只此一次舍入。
            tmpSumSqLocal.SetValue(0, resSq_);
            // 同上: s 的 (hi, lo) 两段分别留到 slot 0 / S_LO_SLOT(32B 对齐)
            tmpSumSLocal.SetValue(0, totalSHi_);
            tmpSumSLocal.SetValue(S_LO_SLOT, totalSLo_);
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
        }
    }

    // Load one chunk, compute sum(x*x) and sum(y*dy) over it, store into accum[chunkIdx].
    __aicore__ inline void ReduceChunk(int64_t rowIdx, int64_t colIdx, int64_t cnt, LocalTensor<float>& accumSqLocal,
                                       LocalTensor<float>& accumSLocal, int64_t chunkIdx)
    {
        CopyIn(inQueueX_, xGm_, rowIdx, colIdx, cnt);
        LocalTensor<float> xLocal = inQueueX_.DeQue<float>();
        CopyIn(inQueueY_, yGm_, rowIdx, colIdx, cnt);
        LocalTensor<float> yLocal = inQueueY_.DeQue<float>();
        CopyIn(inQueueDy_, dyGm_, rowIdx, colIdx, cnt);
        LocalTensor<float> dyLocal = inQueueDy_.DeQue<float>();

        LocalTensor<float> reduceSqLocal = reduceBufSq_.Get<float>();
        // 1VL 对齐 => VF 循环恰好铺满 [0, cntAlignVL); Mul 的 ZEROING 已把末轮多余 lane 置 0,
        // 全掩码整 VL 写出即完成尾部清零,无需 Duplicate。
        int64_t cntAlignVL = AlignUp(cnt, static_cast<int64_t>(V_LENGTH));

        constexpr uint32_t oneRepeat = V_LENGTH;
        uint16_t repeatCount = static_cast<uint16_t>(DivCeil(cnt, static_cast<int64_t>(oneRepeat)));
        __local_mem__ T_X* xAddr = (__ubuf__ T_X*)xLocal.GetPhyAddr();
        __local_mem__ T_X* yAddr = (__ubuf__ T_X*)yLocal.GetPhyAddr();
        __local_mem__ T_X* dyAddr = (__ubuf__ T_X*)dyLocal.GetPhyAddr();
        __local_mem__ float* reduceSqAddr = (__ubuf__ float*)reduceSqLocal.GetPhyAddr();
        // accumSLocal 原是 s 的 chunk 槽位数组; 改走 double-float 后不再需要槽位,
        // 它整块转作 (hi,lo) 暂存(host 已按 4 个 VL 保底其尺寸)。
        __local_mem__ float* dfAddr = (__ubuf__ float*)accumSLocal.GetPhyAddr();
        // s 路径不再把逐元素积落 UB 再 ReduceSum: 那条路是"车道内顺序累加 + 车道间合并",
        // 车道和量级远大于 s, 合并时的舍入折算到 s 上有数 ULP。改为车道级 double-float 累加,
        // 残差随 (hi, lo) 一路带到最后, 只在最终落 fp32 时舍一次。
        // dfAddr 复用为 4 个 VL 的暂存槽: [0,VL)=hi, [VL,2VL)=0, [2VL,3VL)=lo, [3VL,4VL)=0。
        // 两块补零槽是给横向树用的: 取 +stride 偏移读时越过 VL 末尾的部分必须读到 0。
        __VEC_SCOPE__
        {
            RegTensor<float> xReg, yReg, dyReg, sqReg, sReg, accHiReg, accLoReg, zeroReg, errReg, absErrReg;
            MaskReg errFiniteMask;
            MaskReg fullMask = CreateMask<float>(); // MaskPattern::ALL, 整 VL 写出
            uint32_t sreg = static_cast<uint32_t>(cnt);
            MaskReg maskReg;
            Duplicate(accHiReg, 0.0f, fullMask);
            Duplicate(accLoReg, 0.0f, fullMask);
            Duplicate(zeroReg, 0.0f, fullMask);
            for (uint16_t i = 0; i < repeatCount; i++) {
                maskReg = UpdateMask<float>(sreg);
                LoadAndCast(xReg, xAddr, maskReg, i * oneRepeat);
                Mul(sqReg, xReg, xReg, maskReg);
                DataCopy(reduceSqAddr + static_cast<uint32_t>(i * oneRepeat), sqReg, fullMask);
                LoadAndCast(yReg, yAddr, maskReg, i * oneRepeat);
                LoadAndCast(dyReg, dyAddr, maskReg, i * oneRepeat);
                // Mul 的 ZEROING 已把末轮越界 lane 置 0, 累加它们是恒等操作, 无需额外掩码。
                Mul(sReg, yReg, dyReg, maskReg);
                // 乘积本身的舍入会累计到 s 上 ~0.3 ULP; 用融合乘加取出残差 e = y*dy - s,
                // 与 s 一起按精确二元表示累进(issue #56)。
                Muls(errReg, sReg, -1.0F, maskReg);
                MulAddDst(errReg, yReg, dyReg, maskReg);
                // 残差非有限时置零: s 为 ±Inf 时 e = (-Inf)+Inf = NaN, 参与 DfAccumPairVec
                // 会把整行污染成 NaN; 置零后 Inf 仅按 IEEE 原样传播。
                Abs(absErrReg, errReg, maskReg);
                Compares<float, CMPMODE::LE>(errFiniteMask, absErrReg, MAX_FINITE_FP32, maskReg);
                Select(errReg, errReg, zeroReg, errFiniteMask);
                DfAccumPairVec(accHiReg, accLoReg, sReg, errReg, fullMask);
            }
            DataCopy(dfAddr, accHiReg, fullMask);
            DataCopy(dfAddr + V_LENGTH, zeroReg, fullMask);
            DataCopy(dfAddr + DF_LO_OFFSET, accLoReg, fullMask);
            DataCopy(dfAddr + DF_LO_OFFSET + V_LENGTH, zeroReg, fullMask);
        }
        // 车道间 double-float 树形合并: stride 逐级折半, 折到 DF_MIN_VEC_STRIDE 为止。
        // 不再往下折是因为 UB 的向量读要求 32B 对齐, stride < 8 时偏移只有 16B/8B/4B。
        // 折完 lane j (j < DF_MIN_VEC_STRIDE) 持有 {j, j+8, j+16, ...} 之和, 余下 8 条车道
        // 由标量 double-float 收尾——只有 8 次, 代价可忽略。
        __VEC_SCOPE__
        {
            RegTensor<float> hiReg, loReg, hi2Reg, lo2Reg;
            MaskReg fullMask = CreateMask<float>();
            for (uint16_t stride = V_LENGTH / HALF_DIV; stride >= DF_MIN_VEC_STRIDE; stride >>= 1U) {
                LocalMemBar<AscendC::Reg::MemType::VEC_STORE, AscendC::Reg::MemType::VEC_LOAD>();
                DataCopy(hiReg, dfAddr);
                DataCopy(hi2Reg, dfAddr + stride);
                DataCopy(loReg, dfAddr + DF_LO_OFFSET);
                DataCopy(lo2Reg, dfAddr + DF_LO_OFFSET + stride);
                DfAccumPairVec(hiReg, loReg, hi2Reg, lo2Reg, fullMask);
                DataCopy(dfAddr, hiReg, fullMask);
                DataCopy(dfAddr + DF_LO_OFFSET, loReg, fullMask);
            }
        }
        inQueueX_.FreeTensor(xLocal);
        inQueueY_.FreeTensor(yLocal);
        inQueueDy_.FreeTensor(dyLocal);

        uint32_t chunkShape[2] = {1U, static_cast<uint32_t>(cntAlignVL)};
        AscendC::ReduceSum<float, AscendC::Pattern::Reduce::AR, true>(accumSqLocal[chunkIdx], reduceSqLocal, chunkShape,
                                                                      false);
        // s 的本块结果已是 (hi, lo) 对, 放在暂存槽 lane 0; 交给调用方按
        // double-float 跨块累加(走槽位数组再 ReduceSum 会把残差丢掉, 前功尽弃)。
        SetFlag<HardEvent::V_S>(EVENT_ID1);
        WaitFlag<HardEvent::V_S>(EVENT_ID1);
        chunkHi_ = 0.0f;
        chunkLo_ = 0.0f;
        for (uint16_t lane = 0; lane < DF_MIN_VEC_STRIDE; lane++) {
            DfAccumScalar(chunkHi_, chunkLo_, accumSLocal.GetValue(lane), accumSLocal.GetValue(DF_LO_OFFSET + lane));
        }
        // 标量读完才允许下一块的向量写覆盖暂存槽(WAR)。
        SetFlag<HardEvent::S_V>(EVENT_ID1);
        WaitFlag<HardEvent::S_V>(EVENT_ID1);
    }

    // Re-stream [colStart, colEnd) of the row and write dx = (dy - y*s) / max(sqrt(sq), eps).
    __aicore__ inline void LatterProcess(int64_t rowIdx, int64_t colStart, int64_t colEnd)
    {
        LocalTensor<float> tmpSumSqLocal = tmpSumSqBuf_.Get<float>();
        LocalTensor<float> tmpSumSLocal = tmpSumSBuf_.Get<float>();
        __local_mem__ float* sqSumAddr = (__ubuf__ float*)tmpSumSqLocal.GetPhyAddr();
        __local_mem__ float* sSumAddr = (__ubuf__ float*)tmpSumSLocal.GetPhyAddr();

        for (int64_t colIdx = colStart; colIdx < colEnd; colIdx += ubFactorD_) {
            int64_t cnt = Min(ubFactorD_, colEnd - colIdx);
            CopyIn(inQueueY_, yGm_, rowIdx, colIdx, cnt);
            LocalTensor<float> yLocal = inQueueY_.DeQue<float>();
            CopyIn(inQueueDy_, dyGm_, rowIdx, colIdx, cnt);
            LocalTensor<float> dyLocal = inQueueDy_.DeQue<float>();
            LocalTensor<float> dxLocal = outQueueDx_.AllocTensor<float>();

            constexpr uint32_t oneRepeat = V_LENGTH;
            uint16_t repeatCount = static_cast<uint16_t>(DivCeil(cnt, static_cast<int64_t>(oneRepeat)));
            __local_mem__ T_X* yAddr = (__ubuf__ T_X*)yLocal.GetPhyAddr();
            __local_mem__ T_X* dyAddr = (__ubuf__ T_X*)dyLocal.GetPhyAddr();
            __local_mem__ T_X* dxAddr = (__ubuf__ T_X*)dxLocal.GetPhyAddr();
            __VEC_SCOPE__
            {
                RegTensor<float> yReg, dyReg, sqReg, sReg, sLoReg, nReg, kReg, dxReg;
                MaskReg maskAll = CreateMask<float, MaskPattern::ALL>();
                DataCopy<float, LoadDist::DIST_BRC_B32>(sqReg, sqSumAddr);
                // s 的 (hi, lo) 两段分别广播, 两段都参与逐元素乘法
                DataCopy<float, LoadDist::DIST_BRC_B32>(sReg, sSumAddr);
                DataCopy<float, LoadDist::DIST_BRC_B32>(sLoReg, sSumAddr + S_LO_SLOT);
                Sqrt<float, &SQRT_PRECISE_MODE>(nReg, sqReg, maskAll);
                // k 补偿 n 的 fp32 舍入残差(每块一次, 不进元素循环)
                ComputeSqrtResidual(kReg, nReg, sqReg, eps_, maskAll);
                Maxs(nReg, nReg, eps_, maskAll);
                uint32_t sreg = static_cast<uint32_t>(cnt);
                MaskReg maskReg;
                for (uint16_t i = 0; i < repeatCount; i++) {
                    maskReg = UpdateMask<float>(sreg);
                    LoadAndCast(yReg, yAddr, maskReg, i * oneRepeat);
                    LoadAndCast(dyReg, dyAddr, maskReg, i * oneRepeat);
                    // dx = (dy - y*s)/n 的补偿算式: 乘积+减法一次舍入、商做残差修正、
                    // n 的舍入用 k 补掉(见 common.h 的 ComputeDxCompensated)
                    ComputeDxCompensated(dxReg, yReg, dyReg, sReg, sLoReg, nReg, kReg, maskReg);
                    StoreDx<T_X>(dxAddr, static_cast<uint32_t>(i * oneRepeat), dxReg, maskReg);
                }
            }
            inQueueY_.FreeTensor(yLocal);
            inQueueDy_.FreeTensor(dyLocal);
            outQueueDx_.EnQue(dxLocal);
            CopyOutDx(rowIdx, colIdx, cnt);
        }
    }

    __aicore__ inline void CopyIn(TQue<QuePosition::VECIN, DEPTH_TWO>& que, GlobalTensor<T_X>& gm, int64_t rowIdx,
                                  int64_t colIdx, int64_t cnt)
    {
        CopyIn2D(que, gm, rowIdx * cols_ + colIdx, 1, cnt, 0); // 单行分块,GM 上连续
    }

    __aicore__ inline void CopyOutDx(int64_t rowIdx, int64_t colIdx, int64_t cnt)
    {
        CopyOut2D(outQueueDx_, rowIdx * cols_ + colIdx, 1, cnt, 0);
    }

private:
    TQue<QuePosition::VECIN, DEPTH_TWO> inQueueX_;
    TQue<QuePosition::VECIN, DEPTH_TWO> inQueueY_;
    TQue<QuePosition::VECIN, DEPTH_TWO> inQueueDy_;
    TQue<QuePosition::VECOUT, DEPTH_TWO> outQueueDx_;

    TBuf<TPosition::VECCALC> reduceBufSq_;
    TBuf<TPosition::VECCALC> accumBufSq_;
    TBuf<TPosition::VECCALC> accumBufS_;
    TBuf<TPosition::VECCALC> tmpSumSqBuf_;
    TBuf<TPosition::VECCALC> tmpSumSBuf_;

    // s 的补偿求和状态: chunkHi_/chunkLo_ 是 ReduceChunk 的本块结果,
    // totalSHi_/totalSLo_ 是跨块累进值(见 DfAccumScalar)。
    float chunkHi_ = 0.0f;
    float chunkLo_ = 0.0f;
    float totalSHi_ = 0.0f;
    float totalSLo_ = 0.0f;
    // 本核片段的归约结果(跨核路径写 workspace)
    float resSq_ = 0.0f;
    float resHi_ = 0.0f;
    float resLo_ = 0.0f;

    int64_t rows_;
    int64_t cols_;
    int64_t ubFactorD_;
    int64_t numChunks_;
    int64_t dSplit_ = 1;
    int64_t dSliceLen_ = 0;
    int64_t wsStride_ = 0;
    AscendC::GlobalTensor<float> wsGm_;
};
} // namespace L2NormalizeGrad
#endif // L2_NORMALIZE_GRAD_REGBASE_DX_SPLIT_D_H
