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
 * \file l2_normalize_grad_regbase_dx_strided_split.h
 * \brief L2NormalizeGrad DX strided-split kernel (TilingKey 7030) - inner > 1 且整段 D 放不下 UB。
 *
 * 与 7020 的差别只在“D 是否整段常驻”：7020 一次把 [D, colTile] 全部载入 UB，两趟都在 UB 内完成；
 * 本模板沿 D 分块（每块 dFactor 行），因此累加器必须**常驻 UB**（寄存器活不过分块间的 DataCopy）：
 *   Pass 1  逐块载入 x/y/dy，逐元素求 x^2 / y*dy 落进 fp32 中间量 tile，用平台
 *           ReduceSum<Pattern::Reduce::RA> 按列规约出本块列和，再累进跨分块常驻的每列和；
 *   Pass 2  逐块重载 y/dy，用 n=max(sqrt(accSq),eps)、s=accS 合成 dx 写回。
 * 代价是 y/dy 各多读一遍 GM（3 读 1 写 -> 5 读 1 写），只发生在这一档；结构与 split_d(7010)
 * 的 FormerProcess/LatterProcess 同构，区别是归约方向按 inner 列而非行内规约。
 *
 * UB 预算与所有对齐值均由 host 算准下发（qBufBytes/accumBufBytes/colFactorAlign/tailColAlign/accElems/accVLs），
 * 且 dFactor <= 65535（DataCopyPad 的 blockCount 为 uint16，不可截断）。内核不自行放大。
 */
#ifndef L2_NORMALIZE_GRAD_REGBASE_DX_STRIDED_SPLIT_H
#define L2_NORMALIZE_GRAD_REGBASE_DX_STRIDED_SPLIT_H

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "l2_normalize_grad_regbase_base.h"

namespace L2NormalizeGrad {
using namespace AscendC;

template <typename T_X>
class RegbaseDxStridedSplit : public RegbaseDxBase<T_X> {
    using Base = RegbaseDxBase<T_X>;
    using Base::blockFactor_;
    using Base::CalcOuterNum;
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
    __aicore__ inline RegbaseDxStridedSplit(TPipe* pipe, const L2NormalizeGradTilingData* tilingData)
        : Base(pipe, tilingData)
    {}

    __aicore__ inline void Init(__gm__ uint8_t* x, __gm__ uint8_t* y, __gm__ uint8_t* dy, __gm__ uint8_t* dx,
                                __gm__ uint8_t* workspace)
    {
        outer_ = tiling_->outer;
        D_ = tiling_->dimLen;
        inner_ = tiling_->inner;
        colFactor_ = tiling_->colFactor;
        dFactor_ = tiling_->dFactor;
        colTileNum_ = tiling_->colTileNum;
        groupPerCore_ = tiling_->groupPerCore;
        dSplit_ = tiling_->dSplit;
        dSliceLen_ = tiling_->dSliceLen;
        wsStride_ = tiling_->wsStride;

        colFactorAlign_ = tiling_->colFactorAlign; // host 下发,内核不再 AlignUp
        tailColAlign_ = tiling_->tailColAlign;
        colFactorAlignF32_ = tiling_->colFactorAlignF32;
        tailColAlignF32_ = tiling_->tailColAlignF32;
        if (!InitCommon(x, y, dy, dx, D_ * inner_, false)) {
            return; // 本核无任务
        }
        if (dSplit_ > 1) {
            // 跨核归约槽位: 每个 (组, 片) 存 sq / s_hi / s_lo 三段, 标量读写。
            wsGm_.SetGlobalBuffer((__gm__ float*)AscendC::GetUserWorkspace(workspace));
        }

        // tile = dFactor_ * AlignUp(colFactor, block) + V_LENGTH slack；
        // 每列和缓冲 = AlignUp(colFactor, block) + V_LENGTH slack。
        // 两者均由 host 一次算准下发（qBufBytes / accumBufBytes），内核不自行推算。
        InitQueues(inQueueX_, inQueueY_, inQueueDy_, outQueueDx_);

        accElems_ = tiling_->accElems;
        accVLs_ = static_cast<uint16_t>(tiling_->accVLs);
        // 归约用平台 ReduceSum<RA>:需两块 fp32 中间量 tile + 每分块规约结果 + 跨分块常驻的每列和。
        // 归约全部走平台接口,内核不再手写累加与补偿。
        Ppipe_->InitBuffer(sqBuf_, tiling_->midBufBytes);
        Ppipe_->InitBuffer(prodBuf_, tiling_->midBufBytes);
        Ppipe_->InitBuffer(chunkSqBuf_, tiling_->sumBufBytes);
        Ppipe_->InitBuffer(chunkSBuf_, tiling_->sumBufBytes);
        Ppipe_->InitBuffer(sumSqBuf_, tiling_->sumBufBytes);
        Ppipe_->InitBuffer(sumSBuf_, tiling_->sumBufBytes);
        // (hi, lo) 双浮点累加槽: 组间累加带补偿, 落 fp32 时只舍一次(见 common.h 的 TwoSumVec)。
        Ppipe_->InitBuffer(sumSqLoBuf_, tiling_->sumBufBytes);
        Ppipe_->InitBuffer(sumSLoBuf_, tiling_->sumBufBytes);
        // 跨分块结果先落槽位数组,满组后由 ReduceSum<RA> 沿槽位轴树形规约再累进每列和。
        // s=Σ(y·dy) 会对消,顺序累加链越长残差越大;槽位数由 host 按剩余 UB 解出,=1 时退化为顺序累加。
        chunkSlots_ = tiling_->chunkSlots;
        slotStride_ = tiling_->slotStride;
        Ppipe_->InitBuffer(slotSqBuf_, tiling_->slotBufBytes);
        Ppipe_->InitBuffer(slotSBuf_, tiling_->slotBufBytes);
    }

    __aicore__ inline void Process()
    {
        uint32_t coreIdx = GetBlockIdx();
        if (coreIdx >= usedCoreNum_) {
            return;
        }
        if (dSplit_ > 1) {
            // 组数不足核数: 每核负责 (1 个组, 1 个 D 片段), 片间经 workspace + SyncAll 合并(issue #66)。
            const int64_t group = static_cast<int64_t>(coreIdx) / dSplit_;
            const int64_t slice = static_cast<int64_t>(coreIdx) % dSplit_;
            const int64_t o = group / colTileNum_;
            const int64_t colStart = (group % colTileNum_) * colFactor_;
            const int64_t colTile = Min(colFactor_, inner_ - colStart);
            const int64_t dStart = slice * dSliceLen_;
            const int64_t dEnd = Min(dStart + dSliceLen_, D_);

            ReduceRange(o, dStart, dEnd, colStart, colTile);
            WritePartial(group * dSplit_ + slice, colTile);
            WsCacheFlush(wsGm_);      // 写侧: clean(写回 L2/GM)
            SyncAll();                // 必须所有核都到达:每核恰好一个 (组,片),无空核
            WsCacheInvalidate(wsGm_); // 读侧: clean+invalidate, 否则读到本核旧副本
            CombinePartials(group, colTile);
            WriteRange(o, dStart, dEnd, colStart, colTile);
            return;
        }
        const int64_t numGroups = outer_ * colTileNum_;
        const int64_t gStart = static_cast<int64_t>(coreIdx) * groupPerCore_;
        const int64_t gEnd = Min(gStart + groupPerCore_, numGroups);
        for (int64_t g = gStart; g < gEnd; g++) {
            const int64_t o = g / colTileNum_;
            const int64_t colStart = (g % colTileNum_) * colFactor_;
            const int64_t colTile = Min(colFactor_, inner_ - colStart);
            ReduceRange(o, 0, D_, colStart, colTile);
            WriteRange(o, 0, D_, colStart, colTile);
        }
    }

    // Pass 1:[dStart, dEnd) 行 x [colStart, colStart+colTile) 列,累出每列 (sum x², sum y·dy)。
    __aicore__ inline void ReduceRange(int64_t o, int64_t dStart, int64_t dEnd, int64_t colStart, int64_t colTile)
    {
        ZeroSums();
        int64_t slotIdx = 0;
        for (int64_t d = dStart; d < dEnd; d += dFactor_) {
            AccumChunk(o, d, Min(dFactor_, dEnd - d), colStart, colTile, slotIdx);
            if (++slotIdx == chunkSlots_) {
                FlushSlots(slotIdx, colTile);
                slotIdx = 0;
            }
        }
        if (slotIdx > 0) {
            FlushSlots(slotIdx, colTile);
        }
    }

    __aicore__ inline void WriteRange(int64_t o, int64_t dStart, int64_t dEnd, int64_t colStart, int64_t colTile)
    {
        for (int64_t d = dStart; d < dEnd; d += dFactor_) {
            WriteChunk(o, d, Min(dFactor_, dEnd - d), colStart, colTile);
        }
    }

    // 把本核片段的每列 (sq, s_hi, s_lo) 写到 workspace 固定槽位(wsStride_ 由 host 下发)。
    __aicore__ inline void WritePartial(int64_t slot, int64_t colTile)
    {
        LocalTensor<float> sumSq = sumSqBuf_.Get<float>();
        LocalTensor<float> sumS = sumSBuf_.Get<float>();
        LocalTensor<float> sumSLo = sumSLoBuf_.Get<float>();
        SetFlag<HardEvent::V_S>(EVENT_ID2);
        WaitFlag<HardEvent::V_S>(EVENT_ID2);
        const int64_t base = slot * wsStride_;
        for (int64_t c = 0; c < colTile; c++) {
            wsGm_.SetValue(base + c, sumSq.GetValue(c));
            wsGm_.SetValue(base + colFactorAlignF32_ + c, sumS.GetValue(c));
            wsGm_.SetValue(base + 2 * colFactorAlignF32_ + c, sumSLo.GetValue(c));
        }
        SetFlag<HardEvent::S_V>(EVENT_ID2);
        WaitFlag<HardEvent::S_V>(EVENT_ID2);
    }

    // 同一组内所有 D 片段按固定顺序 double-float 合并 → 正确舍入的每列 sq / s。
    __aicore__ inline void CombinePartials(int64_t group, int64_t colTile)
    {
        LocalTensor<float> sumSq = sumSqBuf_.Get<float>();
        LocalTensor<float> sumSqLo = sumSqLoBuf_.Get<float>();
        LocalTensor<float> sumS = sumSBuf_.Get<float>();
        LocalTensor<float> sumSLo = sumSLoBuf_.Get<float>();
        for (int64_t c = 0; c < colTile; c++) {
            float sqHi = 0.0f;
            float sqLo = 0.0f;
            float sHi = 0.0f;
            float sLo = 0.0f;
            for (int64_t slice = 0; slice < dSplit_; slice++) {
                const int64_t base = (group * dSplit_ + slice) * wsStride_;
                DfAccumScalar(sqHi, sqLo, wsGm_.GetValue(base + c), 0.0f);
                DfAccumScalar(sHi, sLo, wsGm_.GetValue(base + colFactorAlignF32_ + c),
                              wsGm_.GetValue(base + 2 * colFactorAlignF32_ + c));
            }
            // sq 与 s 一样成对写 (hi, lo): WriteChunk 按 hi+lo 语义读, 只写合并值会让
            // sumSqLo 残留本核切片的旧残差, 抵消"正确舍入的 sq"。
            sumSq.SetValue(c, sqHi);
            sumSqLo.SetValue(c, sqLo);
            sumS.SetValue(c, sHi);
            sumSLo.SetValue(c, sLo);
        }
        SetFlag<HardEvent::S_V>(EVENT_ID2);
        WaitFlag<HardEvent::S_V>(EVENT_ID2);
    }

private:
    TQue<QuePosition::VECIN, DEPTH_TWO> inQueueX_;
    TQue<QuePosition::VECIN, DEPTH_TWO> inQueueY_;
    TQue<QuePosition::VECIN, DEPTH_TWO> inQueueDy_;
    TQue<QuePosition::VECOUT, DEPTH_TWO> outQueueDx_;

    // 跨分块常驻的每列和清零(含 VL slack:整 VL 读会把 slack 读进寄存器)
    __aicore__ inline void ZeroSums()
    {
        LocalTensor<float> sumSq = sumSqBuf_.Get<float>();
        LocalTensor<float> sumS = sumSBuf_.Get<float>();
        LocalTensor<float> sumSqLo = sumSqLoBuf_.Get<float>();
        LocalTensor<float> sumSLo = sumSLoBuf_.Get<float>();
        __local_mem__ float* a0 = (__ubuf__ float*)sumSq.GetPhyAddr();
        __local_mem__ float* a1 = (__ubuf__ float*)sumS.GetPhyAddr();
        __local_mem__ float* a2 = (__ubuf__ float*)sumSqLo.GetPhyAddr();
        __local_mem__ float* a3 = (__ubuf__ float*)sumSLo.GetPhyAddr();
        __VEC_SCOPE__
        {
            RegTensor<float> zeroReg;
            uint32_t sreg = static_cast<uint32_t>(accElems_);
            for (uint16_t i = 0; i < accVLs_; i++) {
                MaskReg maskReg = UpdateMask<float>(sreg);
                Duplicate(zeroReg, 0.0f, maskReg);
                uint32_t off = static_cast<uint32_t>(i * V_LENGTH);
                DataCopy(a0 + off, zeroReg, maskReg);
                DataCopy(a1 + off, zeroReg, maskReg);
                DataCopy(a2 + off, zeroReg, maskReg);
                DataCopy(a3 + off, zeroReg, maskReg);
            }
        }
    }

    // Pass 1:载入 [dTile, colTile] 一块 -> 逐元素 x^2 / y*dy(fp32 中间量) -> 平台 ReduceSum<RA>
    //         按列规约出本块列和 -> 累进跨分块常驻的每列和(double-float 补偿累加)。
    __aicore__ inline void AccumChunk(int64_t o, int64_t dStart, int64_t dTile, int64_t colStart, int64_t colTile,
                                      int64_t slotIdx)
    {
        CopyInTile(inQueueX_, xGm_, o, dStart, dTile, colStart, colTile);
        LocalTensor<float> xLocal = inQueueX_.DeQue<float>();
        CopyInTile(inQueueY_, yGm_, o, dStart, dTile, colStart, colTile);
        LocalTensor<float> yLocal = inQueueY_.DeQue<float>();
        CopyInTile(inQueueDy_, dyGm_, o, dStart, dTile, colStart, colTile);
        LocalTensor<float> dyLocal = inQueueDy_.DeQue<float>();

        constexpr uint32_t oneRepeat = V_LENGTH;
        uint16_t repeatCount = static_cast<uint16_t>(DivCeil(colTile, static_cast<int64_t>(oneRepeat)));
        const bool isTail = (colTile != colFactor_);
        const int64_t rowStride = isTail ? tailColAlign_ : colFactorAlign_;
        const int64_t rowStrideF32 = isTail ? tailColAlignF32_ : colFactorAlignF32_;
        uint16_t dLoop = static_cast<uint16_t>(dTile);

        LocalTensor<float> sqLocal = sqBuf_.Get<float>();
        LocalTensor<float> prodLocal = prodBuf_.Get<float>();
        LocalTensor<float> slotSq = slotSqBuf_.Get<float>()[slotIdx * slotStride_];
        LocalTensor<float> slotS = slotSBuf_.Get<float>()[slotIdx * slotStride_];
        __local_mem__ T_X* xAddr = (__ubuf__ T_X*)xLocal.GetPhyAddr();
        __local_mem__ T_X* yAddr = (__ubuf__ T_X*)yLocal.GetPhyAddr();
        __local_mem__ T_X* dyAddr = (__ubuf__ T_X*)dyLocal.GetPhyAddr();
        __local_mem__ float* sqAddr = (__ubuf__ float*)sqLocal.GetPhyAddr();
        __local_mem__ float* prodAddr = (__ubuf__ float*)prodLocal.GetPhyAddr();

        // 不需要对 pad 车道清零:RA 是**按列独立**规约,pad 列的残值只会污染 pad 列的输出,
        // 而后续计算被 mask 限制在 colTile 个车道内,那些输出不被读取。
        // (full_load/split_d 用的是 AR——pad 落在被规约轴内,那里才必须先清零。)
        __VEC_SCOPE__
        {
            RegTensor<float> xReg, yReg, dyReg, tmpReg;
            uint32_t sregOuter = static_cast<uint32_t>(colTile);
            for (uint16_t i = 0; i < repeatCount; i++) {
                MaskReg maskReg = UpdateMask<float>(sregOuter);
                for (uint16_t d = 0; d < dLoop; d++) {
                    uint32_t srcOff = static_cast<uint32_t>(d * rowStride + i * oneRepeat);
                    uint32_t dstOff = static_cast<uint32_t>(d * rowStrideF32 + i * oneRepeat);
                    LoadAndCast(xReg, xAddr, maskReg, srcOff);
                    Mul(tmpReg, xReg, xReg, maskReg);
                    DataCopy(sqAddr + dstOff, tmpReg, maskReg);
                    LoadAndCast(yReg, yAddr, maskReg, srcOff);
                    LoadAndCast(dyReg, dyAddr, maskReg, srcOff);
                    Mul(tmpReg, yReg, dyReg, maskReg);
                    DataCopy(prodAddr + dstOff, tmpReg, maskReg);
                }
            }
        }

        // A 维传**对齐后的宽度**、srcInnerPad=false —— 与 full_load / confusion_softmax_grad 同款用法:
        // 缓冲已整块清零,pad 车道贡献 0;输出前 colTile 个即所需列和。
        uint32_t srcShape[2] = {static_cast<uint32_t>(dTile), static_cast<uint32_t>(rowStrideF32)};
        AscendC::ReduceSum<float, AscendC::Pattern::Reduce::RA, true>(slotSq, sqLocal, srcShape, false);
        AscendC::ReduceSum<float, AscendC::Pattern::Reduce::RA, true>(slotS, prodLocal, srcShape, false);

        inQueueX_.FreeTensor(xLocal);
        inQueueY_.FreeTensor(yLocal);
        inQueueDy_.FreeTensor(dyLocal);
    }

    // 一组槽位满(或 D 走完)时:沿**槽位轴**再做一次 ReduceSum<RA> 树形规约,组结果累进每列和。
    // 组数 = ceil(numChunks / chunkSlots),顺序链由此缩短 chunkSlots 倍。
    __aicore__ inline void FlushSlots(int64_t nSlots, int64_t colTile)
    {
        LocalTensor<float> chunkSq = chunkSqBuf_.Get<float>();
        LocalTensor<float> chunkS = chunkSBuf_.Get<float>();
        uint32_t slotShape[2] = {static_cast<uint32_t>(nSlots), static_cast<uint32_t>(slotStride_)};
        AscendC::ReduceSum<float, AscendC::Pattern::Reduce::RA, true>(chunkSq, slotSqBuf_.Get<float>(), slotShape,
                                                                      false);
        AscendC::ReduceSum<float, AscendC::Pattern::Reduce::RA, true>(chunkS, slotSBuf_.Get<float>(), slotShape, false);

        constexpr uint32_t oneRepeat = V_LENGTH;
        uint16_t repeatCount = static_cast<uint16_t>(DivCeil(colTile, static_cast<int64_t>(oneRepeat)));

        LocalTensor<float> sumSq = sumSqBuf_.Get<float>();
        LocalTensor<float> sumS = sumSBuf_.Get<float>();
        LocalTensor<float> sumSqLo = sumSqLoBuf_.Get<float>();
        LocalTensor<float> sumSLo = sumSLoBuf_.Get<float>();
        __local_mem__ float* sumSqAddr = (__ubuf__ float*)sumSq.GetPhyAddr();
        __local_mem__ float* sumSAddr = (__ubuf__ float*)sumS.GetPhyAddr();
        __local_mem__ float* sumSqLoAddr = (__ubuf__ float*)sumSqLo.GetPhyAddr();
        __local_mem__ float* sumSLoAddr = (__ubuf__ float*)sumSLo.GetPhyAddr();
        __local_mem__ float* chunkSqAddr = (__ubuf__ float*)chunkSq.GetPhyAddr();
        __local_mem__ float* chunkSAddr = (__ubuf__ float*)chunkS.GetPhyAddr();
        // 组间累加带 double-float 补偿: 无补偿的 9 次顺序加法会累积 ~1 ULP,
        // 在对消点上放大成 1e-9 绝对误差(issue #56)。
        __VEC_SCOPE__
        {
            RegTensor<float> accReg, accLoReg, curReg;
            uint32_t sregOuter = static_cast<uint32_t>(colTile);
            for (uint16_t i = 0; i < repeatCount; i++) {
                MaskReg maskReg = UpdateMask<float>(sregOuter);
                uint32_t off = static_cast<uint32_t>(i * oneRepeat);
                DataCopy(accReg, sumSqAddr + off);
                DataCopy(accLoReg, sumSqLoAddr + off);
                DataCopy(curReg, chunkSqAddr + off);
                DfAccumVec(accReg, accLoReg, curReg, maskReg);
                DataCopy(sumSqAddr + off, accReg, maskReg);
                DataCopy(sumSqLoAddr + off, accLoReg, maskReg);
                DataCopy(accReg, sumSAddr + off);
                DataCopy(accLoReg, sumSLoAddr + off);
                DataCopy(curReg, chunkSAddr + off);
                DfAccumVec(accReg, accLoReg, curReg, maskReg);
                DataCopy(sumSAddr + off, accReg, maskReg);
                DataCopy(sumSLoAddr + off, accLoReg, maskReg);
            }
        }
    }

    // Pass 2:重载 y/dy 一块,用常驻的每列和合成 dx = (dy - y*s) / max(sqrt(sumSq), eps)。
    __aicore__ inline void WriteChunk(int64_t o, int64_t dStart, int64_t dTile, int64_t colStart, int64_t colTile)
    {
        CopyInTile(inQueueY_, yGm_, o, dStart, dTile, colStart, colTile);
        LocalTensor<float> yLocal = inQueueY_.DeQue<float>();
        CopyInTile(inQueueDy_, dyGm_, o, dStart, dTile, colStart, colTile);
        LocalTensor<float> dyLocal = inQueueDy_.DeQue<float>();
        LocalTensor<float> dxLocal = outQueueDx_.AllocTensor<float>();

        constexpr uint32_t oneRepeat = V_LENGTH;
        uint16_t repeatCount = static_cast<uint16_t>(DivCeil(colTile, static_cast<int64_t>(oneRepeat)));
        const bool isTail = (colTile != colFactor_);
        const int64_t rowStride = isTail ? tailColAlign_ : colFactorAlign_;
        uint16_t dLoop = static_cast<uint16_t>(dTile);
        __local_mem__ T_X* yAddr = (__ubuf__ T_X*)yLocal.GetPhyAddr();
        __local_mem__ T_X* dyAddr = (__ubuf__ T_X*)dyLocal.GetPhyAddr();
        __local_mem__ T_X* dxAddr = (__ubuf__ T_X*)dxLocal.GetPhyAddr();
        __local_mem__ float* sumSqAddr = (__ubuf__ float*)sumSqBuf_.Get<float>().GetPhyAddr();
        __local_mem__ float* sumSAddr = (__ubuf__ float*)sumSBuf_.Get<float>().GetPhyAddr();
        __local_mem__ float* sumSqLoAddr = (__ubuf__ float*)sumSqLoBuf_.Get<float>().GetPhyAddr();
        __local_mem__ float* sumSLoAddr = (__ubuf__ float*)sumSLoBuf_.Get<float>().GetPhyAddr();

        __VEC_SCOPE__
        {
            RegTensor<float> yReg, dyReg, sqReg, sqLoReg, sReg, sLoReg, nReg, ysReg, subReg, dxReg;
            uint32_t sregOuter = static_cast<uint32_t>(colTile);
            for (uint16_t i = 0; i < repeatCount; i++) {
                MaskReg maskReg = UpdateMask<float>(sregOuter);
                uint32_t sumOff = static_cast<uint32_t>(i * oneRepeat);
                DataCopy(sqReg, sumSqAddr + sumOff);
                DataCopy(sqLoReg, sumSqLoAddr + sumOff);
                DataCopy(sReg, sumSAddr + sumOff);
                DataCopy(sLoReg, sumSLoAddr + sumOff);
                // n = max(sqrt(sum(x²)), eps): 先把 (hi,lo) 收成正确舍入的 fp32, 再走正确舍入的 sqrt。
                Add(sqReg, sqReg, sqLoReg, maskReg);
                Sqrt<float, &SQRT_PRECISE_MODE>(nReg, sqReg, maskReg);
                Maxs(nReg, nReg, eps_, maskReg);
                for (uint16_t d = 0; d < dLoop; d++) {
                    uint32_t off = static_cast<uint32_t>(d * rowStride + i * oneRepeat);
                    LoadAndCast(yReg, yAddr, maskReg, off);
                    LoadAndCast(dyReg, dyAddr, maskReg, off);
                    // (dy - y*s) 拆成 hi/lo 两段减, 否则先合成 fp32 会丢掉 s 的补偿残差。
                    Mul(ysReg, yReg, sReg, maskReg);
                    Sub(subReg, dyReg, ysReg, maskReg);
                    Mul(ysReg, yReg, sLoReg, maskReg);
                    Sub(subReg, subReg, ysReg, maskReg);
                    Div(dxReg, subReg, nReg, maskReg);
                    StoreDx<T_X>(dxAddr, off, dxReg, maskReg);
                }
            }
        }

        inQueueY_.FreeTensor(yLocal);
        inQueueDy_.FreeTensor(dyLocal);
        outQueueDx_.EnQue(dxLocal);
        CopyOutTile(o, dStart, dTile, colStart, colTile);
    }

    // UB 行距:满块用 colFactorAlign_、尾块用 tailColAlign_,两者均由 host 算好下发(内核只做选择)。
    __aicore__ inline int64_t RowStride(int64_t colTile)
    {
        return (colTile == colFactor_) ? colFactorAlign_ : tailColAlign_;
    }

    // 载入组 o 的 [dStart, dStart+dTile) 行 × [colStart, colStart+colTile) 列子块（行间跨 inner_）。
    __aicore__ inline void CopyInTile(TQue<QuePosition::VECIN, DEPTH_TWO>& que, GlobalTensor<T_X>& gm, int64_t o,
                                      int64_t dStart, int64_t dTile, int64_t colStart, int64_t colTile)
    {
        // 沿 D 分块:本块 dTile 行 x colTile 列,行间在 GM 上隔 (inner - colTile) 个元素
        CopyIn2D(que, gm, o * D_ * inner_ + dStart * inner_ + colStart, dTile, colTile, inner_ - colTile);
    }

    __aicore__ inline void CopyOutTile(int64_t o, int64_t dStart, int64_t dTile, int64_t colStart, int64_t colTile)
    {
        CopyOut2D(outQueueDx_, o * D_ * inner_ + dStart * inner_ + colStart, dTile, colTile, inner_ - colTile);
    }

private:
    TBuf<TPosition::VECCALC> sqBuf_;
    TBuf<TPosition::VECCALC> prodBuf_;
    TBuf<TPosition::VECCALC> chunkSqBuf_;
    TBuf<TPosition::VECCALC> chunkSBuf_;
    TBuf<TPosition::VECCALC> sumSqBuf_;
    TBuf<TPosition::VECCALC> sumSBuf_;
    TBuf<TPosition::VECCALC> sumSqLoBuf_;
    TBuf<TPosition::VECCALC> sumSLoBuf_;
    TBuf<TPosition::VECCALC> slotSqBuf_;
    TBuf<TPosition::VECCALC> slotSBuf_;

    int64_t outer_;
    int64_t D_;
    int64_t inner_;
    int64_t colFactor_;
    int64_t colTileNum_ = 1;
    int64_t groupPerCore_ = 1;
    int64_t dSplit_ = 1;
    int64_t dSliceLen_ = 0;
    int64_t wsStride_ = 0;
    AscendC::GlobalTensor<float> wsGm_;
    int64_t colFactorAlign_;
    int64_t tailColAlign_;
    int64_t colFactorAlignF32_;
    int64_t tailColAlignF32_;
    int64_t dFactor_;
    int64_t accElems_;
    uint16_t accVLs_;
    int64_t chunkSlots_;
    int64_t slotStride_;
};
} // namespace L2NormalizeGrad
#endif // L2_NORMALIZE_GRAD_REGBASE_DX_STRIDED_SPLIT_H
