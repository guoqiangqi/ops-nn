/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file pool_3d_ncdhw_ksize_stride_kernel.h
 * \brief ksize==stride(窗口不重叠切分)NCDHW 平均池化专有 kernel(支持 pad 边缘回退)。
 *
 * 每个输出窗的输入窗口互不重叠(stride==kernel), 内部区窗口恰好落在输入内:
 *   - 内部输出行用"快路径": 整行连续搬运 -> (非float)cast -> 滚动窗和(D[i]=Σ_{k<kW}row[i+k]) ->
 *     寄存器 Gather 取内部 W 带每窗之和 -> 累加进 fp32 acc; 累完 kD*kH 行后归一化写回;
 *   - 窗口被 pad 裁剪的输出(边缘 W/H/D)走"逐点回退": 按裁剪后的实际窗口标量求和,
 *     除数按 countIncludePad / divisorOverride 计算;
 *   - 每输出行: 先填内部带、再填边缘槽, 最终对整行做一次连续 DataCopyPad 写 GM。
 * DMA 为 ≥32B 对齐整行连续块; 快路径全向量, pad 不影响内部区性能。
 */

#ifndef POOL_3D_NCDHW_KSIZE_STRIDE_KERNEL_H_
#define POOL_3D_NCDHW_KSIZE_STRIDE_KERNEL_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"

namespace Pool3D {
using namespace AscendC;
static constexpr int64_t KS_ONE = 1;

template <typename T, int32_t OP_TYPE>
class Pool3DNcdhwKsizeStrideKernel {
public:
    __aicore__ inline Pool3DNcdhwKsizeStrideKernel(TPipe* pipe,
                                                   const Pool3DNcdhwBigKernelTilingData* __restrict tiling)
        : pipe_(pipe), tilingData_(tiling)
    {
    }

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y)
    {
        xGm_.SetGlobalBuffer((__gm__ T*)x);
        maxGm_.SetGlobalBuffer((__gm__ T*)y);

        const int64_t wIn = tilingData_->wInDim;
        const int64_t wOut = tilingData_->wOutDim;
        const int64_t kW = tilingData_->kW;
        const int64_t wInAlign = ((wIn + 31) / 32) * 32;
        const int64_t wOutAlign = ((wOut + 31) / 32) * 32;
        // 边缘回退的段累计最长可达整窗(≈kW), 故 acc/tmp 需按 max(wOut, kW) 对齐分配
        const int64_t segAlign = ((((kW > wOut) ? kW : wOut) + 31) / 32) * 32;
        pipe_->InitBuffer(ubIn_, wInAlign * sizeof(T));
        pipe_->InitBuffer(ubD_, wInAlign * sizeof(float));
        if constexpr (!std::is_same<T, float>::value) {
            pipe_->InitBuffer(ubCast_, wInAlign * sizeof(float));
        }
        pipe_->InitBuffer(ubAcc_, segAlign * sizeof(float));
        pipe_->InitBuffer(ubTmp_, segAlign * sizeof(float));
        pipe_->InitBuffer(ubOut_, wOutAlign * sizeof(T));

        // 内部区(窗口完整落在输入内)的 W/H/D 输出区间
        const int64_t kD = tilingData_->kD;
        const int64_t kH = tilingData_->kH;
        const int64_t dIn = tilingData_->dInDim;
        const int64_t hIn = tilingData_->hInDim;
        const int64_t dOut = tilingData_->dOutDim;
        const int64_t hOut = tilingData_->hOutDim;
        const int64_t fPad = tilingData_->fPad;
        const int64_t tPad = tilingData_->tPad;
        const int64_t lPad = tilingData_->lPad;
        dLo_ = (fPad + kD - KS_ONE) / kD;
        dHi_ = (dIn - kD + fPad) / kD + KS_ONE;
        if (dHi_ > dOut) {
            dHi_ = dOut;
        }
        hLo_ = (tPad + kH - KS_ONE) / kH;
        hHi_ = (hIn - kH + tPad) / kH + KS_ONE;
        if (hHi_ > hOut) {
            hHi_ = hOut;
        }
        wLo_ = (lPad + kW - KS_ONE) / kW;
        wHi_ = (wIn - kW + lPad) / kW + KS_ONE;
        if (wHi_ > wOut) {
            wHi_ = wOut;
        }

        const int64_t blockFactor = tilingData_->blockFactor;
        const int64_t blockTail = tilingData_->blockTail;
        if (GetBlockIdx() < blockTail) {
            beginIdx_ = GetBlockIdx() * (blockFactor + 1);
            endIdx_ = beginIdx_ + blockFactor + 1;
        } else {
            beginIdx_ = GetBlockIdx() * blockFactor + blockTail;
            endIdx_ = beginIdx_ + blockFactor;
        }
        if (endIdx_ > tilingData_->totalIdx) {
            endIdx_ = tilingData_->totalIdx;
        }
    }

    __aicore__ inline void Process()
    {
        CoreLoop();
    }

private:
    /*
     * 功能：从 src 的 baseElem 起按 stride 步长 Gather count 个窗和到 dst[0..count)。
     * 与既有 BatchWriteResults 的 Gather 段一致(uint32 索引 + 寄存器容量分块)。
     */
    __aicore__ inline void GatherWindowSums(LocalTensor<float>& src, int64_t baseElem, int64_t stride, int64_t count,
                                            LocalTensor<float>& dst)
    {
        __ubuf__ float* srcAddr = (__ubuf__ float*)src.GetPhyAddr() + baseElem;
        __ubuf__ float* dstAddr = (__ubuf__ float*)dst.GetPhyAddr();
        constexpr uint32_t cap = platform::GetVRegSize() / sizeof(float);
        uint16_t repeatTimes = (uint16_t)(count / cap);
        uint32_t tailCount = (uint32_t)(count - repeatTimes * cap);
        uint32_t strideU32 = (uint32_t)stride;
        uint32_t capL = cap;
        uint32_t tailL = tailCount;
        __VEC_SCOPE__
        {
            MicroAPI::RegTensor<float> vd;
            MicroAPI::RegTensor<uint32_t> v0;
            MicroAPI::Arange((MicroAPI::RegTensor<int32_t>&)v0, 0);
            MicroAPI::MaskReg pMain = MicroAPI::UpdateMask<float>(capL);
            MicroAPI::Muls(v0, v0, strideU32, pMain);
            for (uint16_t c = 0; c < repeatTimes; c++) {
                MicroAPI::Gather(vd, srcAddr + c * cap * stride, v0, pMain);
                __ubuf__ float* dst = dstAddr + c * cap;
                MicroAPI::UnalignRegForStore u1;
                MicroAPI::StoreUnAlign(dst, vd, u1, cap);
                MicroAPI::StoreUnAlignPost(dst, u1, 0);
            }
            if (tailCount > 0) {
                MicroAPI::RegTensor<float> vdTail;
                MicroAPI::MaskReg pTail = MicroAPI::UpdateMask<float>(tailL);
                MicroAPI::Arange((MicroAPI::RegTensor<int32_t>&)v0, 0);
                MicroAPI::Muls(v0, v0, strideU32, pTail);
                MicroAPI::Gather(vdTail, srcAddr + repeatTimes * cap * stride, v0, pTail);
                __ubuf__ float* dst = dstAddr + repeatTimes * cap;
                MicroAPI::UnalignRegForStore u1;
                MicroAPI::StoreUnAlign(dst, vdTail, u1, tailCount);
                MicroAPI::StoreUnAlignPost(dst, u1, 0);
            }
        }
    }

    __aicore__ inline void SyncMTE2ToV()
    {
        event_t eventIdMTE2toV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
        SetFlag<HardEvent::MTE2_V>(eventIdMTE2toV);
        WaitFlag<HardEvent::MTE2_V>(eventIdMTE2toV);
    }

    // GM->UB 非对齐行搬运: 普通 DataCopy(count) 要求源/目的与长度 32B 对齐,
    // 这里用 DataCopyPad 支持任意长度/地址(尾部自动补零), 避免 AIC 非法地址。
    __aicore__ inline void LoadRow(LocalTensor<T>& dst, int64_t gmElemOffset, int64_t n)
    {
        DataCopyExtParams ep;
        ep.blockCount = 1;
        ep.blockLen = n * sizeof(T);
        ep.srcStride = 0;
        ep.dstStride = 0;
        DataCopyPadExtParams<T> padEp;
        DataCopyPad<T, PaddingMode::Compact>(dst, xGm_[gmElemOffset], ep, padEp);
        SyncMTE2ToV();
    }

    // 等待上一行 DataCopyPad(MTE3) 对 ubOut_ 的读取完成, 避免下轮 V 写覆盖产生竞态
    __aicore__ inline void SyncMTE3ToV()
    {
        event_t eventIdMTE3toV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
        SetFlag<HardEvent::MTE3_V>(eventIdMTE3toV);
        WaitFlag<HardEvent::MTE3_V>(eventIdMTE3toV);
    }

    /*
     * 功能：对单个输出点(窗口可能被 pad 裁剪)计算均值并写入 outSlot(ubOut_ 的一个槽)。
     * 采用向量行搬运 + 向量累加 + float 标量读, 避免 bf16/fp16 标量类型转换。
     */
    __aicore__ inline void ComputeEdgeOutput(int64_t nIdx, int64_t dO, int64_t hO, int64_t wO,
                                             LocalTensor<T> outSlot)
    {
        const int64_t kD = tilingData_->kD;
        const int64_t kH = tilingData_->kH;
        const int64_t kW = tilingData_->kW;
        const int64_t dIn = tilingData_->dInDim;
        const int64_t hIn = tilingData_->hInDim;
        const int64_t wIn = tilingData_->wInDim;
        const int64_t rowLenIn = hIn * wIn;
        const int64_t planeLenIn = tilingData_->dInDim * rowLenIn;
        const int64_t fPad = tilingData_->fPad;
        const int64_t tPad = tilingData_->tPad;
        const int64_t lPad = tilingData_->lPad;

        int64_t d0 = dO * kD - fPad;
        int64_t d1 = dO * kD - fPad + kD;
        if (d0 < 0) {
            d0 = 0;
        }
        if (d1 > dIn) {
            d1 = dIn;
        }
        int64_t h0 = hO * kH - tPad;
        int64_t h1 = hO * kH - tPad + kH;
        if (h0 < 0) {
            h0 = 0;
        }
        if (h1 > hIn) {
            h1 = hIn;
        }
        int64_t w0 = wO * kW - lPad;
        int64_t w1 = wO * kW - lPad + kW;
        if (w0 < 0) {
            w0 = 0;
        }
        if (w1 > wIn) {
            w1 = wIn;
        }
        LocalTensor<float> scratch = ubAcc_.Get<float>();
        LocalTensor<float> rollE = ubD_.Get<float>();
        LocalTensor<T> inLocal = ubIn_.Get<T>();
        int64_t segLen = w1 - w0;
        float avg = 0.0f;
        if (segLen > 0) {
            const int64_t segA = ((segLen + 31) / 32) * 32;
            const int64_t nBase = nIdx * planeLenIn;
            Duplicate(scratch, 0.0f, segA);
            for (int64_t d = d0; d < d1; d++) {
                const int64_t dB = nBase + d * rowLenIn;
                for (int64_t h = h0; h < h1; h++) {
                    LoadRow(inLocal, dB + h * wIn + w0, segLen);
                    if constexpr (std::is_same<T, float>::value) {
                        Add(scratch, scratch, inLocal, segA);
                    } else {
                        Cast(rollE, inLocal, RoundMode::CAST_NONE, segLen);
                        Add(scratch, scratch, rollE, segA);
                    }
                }
            }
            // 列和归约: 滚动得到 D[0] = Σ 段内整窗和
            Adds(rollE, scratch, 0.0f, segA);
            for (int64_t k = KS_ONE; k < segLen; k++) {
                Add(rollE, rollE, scratch[k], segA);
            }
            PipeBarrier<PIPE_V>();
            int64_t divisor;
            if (tilingData_->divisorOverride != 0) {
                divisor = tilingData_->divisorOverride;
            } else if (tilingData_->countIncludePad != 0) {
                divisor = kD * kH * kW;
            } else {
                divisor = (d1 - d0) * (h1 - h0) * segLen;
            }
            avg = rollE.GetValue(0) / static_cast<float>(divisor);
        }
        Duplicate(scratch, avg, KS_ONE);
        if constexpr (std::is_same<T, float>::value) {
            Adds(outSlot, scratch, 0.0f, KS_ONE);
        } else {
            Cast(outSlot, scratch, RoundMode::CAST_ROUND, KS_ONE);
        }
    }

    __aicore__ inline void CoreLoop()
    {
        const int64_t wIn = tilingData_->wInDim;
        const int64_t wOut = tilingData_->wOutDim;
        const int64_t kD = tilingData_->kD;
        const int64_t kH = tilingData_->kH;
        const int64_t kW = tilingData_->kW;
        const int64_t dOut = tilingData_->dOutDim;
        const int64_t hOut = tilingData_->hOutDim;
        const int64_t rowLenIn = tilingData_->hInDim * wIn;
        const int64_t planeLenIn = tilingData_->dInDim * rowLenIn;
        const int64_t wInA = ((wIn + 31) / 32) * 32;
        const int64_t wOutA = ((wOut + 31) / 32) * 32;
        const int64_t interiorDiv = (tilingData_->divisorOverride != 0) ? tilingData_->divisorOverride : (kD * kH * kW);
        const float factor = 1.0f / static_cast<float>(interiorDiv);

        LocalTensor<T> inLocal = ubIn_.Get<T>();
        LocalTensor<float> dLocal = ubD_.Get<float>();
        LocalTensor<float> accLocal = ubAcc_.Get<float>();
        LocalTensor<float> tmpLocal = ubTmp_.Get<float>();
        LocalTensor<T> outFull = ubOut_.Get<T>();

        for (int64_t rowIdx = beginIdx_; rowIdx < endIdx_; rowIdx++) {
            // 上一行 MTE3 写回(ubOut_)完成后, 本轮才能安全改写共享缓冲
            SyncMTE3ToV();
            const int64_t nIdx = rowIdx / (dOut * hOut);
            const int64_t dO = (rowIdx % (dOut * hOut)) / hOut;
            const int64_t hO = rowIdx % hOut;
            const bool interiorRow = (dO >= dLo_ && dO < dHi_ && hO >= hLo_ && hO < hHi_);

            if (interiorRow) {
                // 内部行: 快路径处理内部 W 带, 边缘 W 槽逐点回退
                const int64_t band = wHi_ - wLo_;
                const int64_t bandA = ((band + 31) / 32) * 32;
                const int64_t oRowBase = nIdx * planeLenIn + (dO * kD - tilingData_->fPad) * rowLenIn +
                                         (hO * kH - tilingData_->tPad) * wIn;
                if (band > 0) {
                    Duplicate(accLocal, 0.0f, bandA);
                    for (int64_t dd = 0; dd < kD; dd++) {
                        for (int64_t hh = 0; hh < kH; hh++) {
                            const int64_t inOff = oRowBase + dd * rowLenIn + hh * wIn;
                            LoadRow(inLocal, inOff, wIn);
                            if constexpr (std::is_same<T, float>::value) {
                                Adds(dLocal, inLocal, 0.0f, wInA);
                                for (int64_t k = KS_ONE; k < kW; k++) {
                                    Add(dLocal, dLocal, inLocal[k], wInA);
                                }
                            } else {
                                LocalTensor<float> castLocal = ubCast_.Get<float>();
                                Cast(castLocal, inLocal, RoundMode::CAST_NONE, wIn);
                                Adds(dLocal, castLocal, 0.0f, wInA);
                                for (int64_t k = KS_ONE; k < kW; k++) {
                                    Add(dLocal, dLocal, castLocal[k], wInA);
                                }
                            }
                            GatherWindowSums(dLocal, wLo_ * kW - tilingData_->lPad, kW, band, tmpLocal);
                            Add(accLocal, accLocal, tmpLocal, bandA);
                        }
                    }
                    Muls(accLocal, accLocal, factor, bandA);
                    if constexpr (std::is_same<T, float>::value) {
                        Adds(outFull[wLo_], accLocal, 0.0f, band);
                    } else {
                        Cast(outFull[wLo_], accLocal, RoundMode::CAST_ROUND, band);
                    }
                }
                for (int64_t wO = 0; wO < wLo_; wO++) {
                    ComputeEdgeOutput(nIdx, dO, hO, wO, outFull[wO]);
                }
                for (int64_t wO = wHi_; wO < wOut; wO++) {
                    ComputeEdgeOutput(nIdx, dO, hO, wO, outFull[wO]);
                }
            } else {
                // 边缘行(H/D 裁剪): 整行逐点回退
                for (int64_t wO = 0; wO < wOut; wO++) {
                    ComputeEdgeOutput(nIdx, dO, hO, wO, outFull[wO]);
                }
            }
            // V -> MTE3 同步后整行一次写回
            event_t eventIdVtoMTE3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
            SetFlag<HardEvent::V_MTE3>(eventIdVtoMTE3);
            WaitFlag<HardEvent::V_MTE3>(eventIdVtoMTE3);
            DataCopyExtParams extParams;
            extParams.blockCount = 1;
            extParams.blockLen = wOut * sizeof(T);
            extParams.srcStride = 0;
            extParams.dstStride = 0;
            DataCopyPad(maxGm_[rowIdx * wOut], outFull, extParams);
        }
    }

    TPipe* pipe_;
    const Pool3DNcdhwBigKernelTilingData* tilingData_;
    GlobalTensor<T> xGm_;
    GlobalTensor<T> maxGm_;
    TBuf<> ubIn_;
    TBuf<> ubCast_;
    TBuf<> ubD_;
    TBuf<> ubAcc_;
    TBuf<> ubTmp_;
    TBuf<> ubOut_;
    int64_t beginIdx_ = 0;
    int64_t endIdx_ = 0;
    int64_t dLo_ = 0;
    int64_t dHi_ = 0;
    int64_t hLo_ = 0;
    int64_t hHi_ = 0;
    int64_t wLo_ = 0;
    int64_t wHi_ = 0;
};
} // namespace Pool3D

#endif // POOL_3D_NCDHW_KSIZE_STRIDE_KERNEL_H_