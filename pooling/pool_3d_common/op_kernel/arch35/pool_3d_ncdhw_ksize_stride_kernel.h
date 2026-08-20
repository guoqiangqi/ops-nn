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
 * \brief ksize==stride(无重叠精确切块)NCDHW 平均池化专有 kernel。
 *
 * 每个输出窗的输入窗口互不重叠(stride==kernel 且无 pad):
 *   - 按输出行 (n,dO,hO) 为单位: 每行 wOut 个输出, 对应输入为 kD*kH 行(每行 wIn=wOut*kW 连续);
 *   - 对每个输入行: 连续整行搬运 → (非float)cast → 滚动窗和(D[i]=Σ_{k<kW}row[i+k]) →
 *     寄存器 Gather 取每窗之和大 D[p*kW] 累加进 fp32 acc;
 *   - 累完 kD*kH 行后归一化(1/(kD*kH*kW) 或 divisorOverride), cast 一次连续写回该输出行。
 * DMA 全为 ≥32B 对齐整行连续块, 无逐列微搬; V 全向量。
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

        const int64_t wInAlign = ((tilingData_->wInDim + 31) / 32) * 32;
        const int64_t wOutAlign = ((tilingData_->wOutDim + 31) / 32) * 32;
        pipe_->InitBuffer(ubIn_, wInAlign * sizeof(T));
        pipe_->InitBuffer(ubD_, wInAlign * sizeof(float));
        if constexpr (!std::is_same<T, float>::value) {
            pipe_->InitBuffer(ubCast_, wInAlign * sizeof(float));
        }
        pipe_->InitBuffer(ubAcc_, wOutAlign * sizeof(float));
        pipe_->InitBuffer(ubTmp_, wOutAlign * sizeof(float));
        pipe_->InitBuffer(ubOut_, wOutAlign * sizeof(T));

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
     * 功能：从 src(整行滚动窗和) 按 stride 步长 Gather count 个窗和到 dst[0..count)。
     * 与既有 BatchWriteResults 的 Gather 段一致(uint32 索引 + 寄存器容量分块)。
     */
    __aicore__ inline void GatherWindowSums(LocalTensor<float>& src, int64_t stride, int64_t count,
                                            LocalTensor<float>& dst)
    {
        __ubuf__ float* srcAddr = (__ubuf__ float*)src.GetPhyAddr();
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

    __aicore__ inline void CoreLoop()
    {
        const int64_t wIn = tilingData_->wInDim;
        const int64_t wOut = tilingData_->wOutDim;
        const int64_t kD = tilingData_->kD;
        const int64_t kH = tilingData_->kH;
        const int64_t kW = tilingData_->kW;
        const int64_t dOut = tilingData_->dOutDim;
        const int64_t hOut = tilingData_->hOutDim;
        const int64_t rowLenIn = tilingData_->hInDim * wIn;        // 输入一行(整个h平面的步长=wIn)
        const int64_t planeLenIn = tilingData_->dInDim * rowLenIn; // 输入一batch的步长
        const int64_t wInA = ((wIn + 31) / 32) * 32;
        const int64_t wOutA = ((wOut + 31) / 32) * 32;
        const int64_t divisor = (tilingData_->divisorOverride != 0) ? tilingData_->divisorOverride : (kD * kH * kW);
        const float factor = 1.0f / static_cast<float>(divisor);

        LocalTensor<T> inLocal = ubIn_.Get<T>();
        LocalTensor<float> dLocal = ubD_.Get<float>();
        LocalTensor<float> accLocal = ubAcc_.Get<float>();
        LocalTensor<float> tmpLocal = ubTmp_.Get<float>();
        LocalTensor<T> outLocal = ubOut_.Get<T>();

        for (int64_t rowIdx = beginIdx_; rowIdx < endIdx_; rowIdx++) {
            const int64_t nIdx = rowIdx / (dOut * hOut);
            const int64_t dO = (rowIdx % (dOut * hOut)) / hOut;
            const int64_t hO = rowIdx % hOut;
            const int64_t rowBase = nIdx * planeLenIn + dO * kD * rowLenIn + hO * kH * wIn;
            Duplicate(accLocal, 0.0f, wOutA);
            for (int64_t dd = 0; dd < kD; dd++) {
                for (int64_t hh = 0; hh < kH; hh++) {
                    const int64_t inOff = rowBase + dd * rowLenIn + hh * wIn;
                    DataCopy<T>(inLocal, xGm_[inOff], wIn);
                    SyncMTE2ToV();
                    if constexpr (std::is_same<T, float>::value) {
                        Adds(dLocal, inLocal, 0.0f, wInA);
                        for (int64_t k = KS_ONE; k < kW; k++) {
                            Add(dLocal, dLocal, inLocal[k], wInA - k);
                        }
                    } else {
                        LocalTensor<float> castLocal = ubCast_.Get<float>();
                        Cast(castLocal, inLocal, RoundMode::CAST_NONE, wIn);
                        Adds(dLocal, castLocal, 0.0f, wInA);
                        for (int64_t k = KS_ONE; k < kW; k++) {
                            Add(dLocal, dLocal, castLocal[k], wInA - k);
                        }
                    }
                    GatherWindowSums(dLocal, kW, wOut, tmpLocal);
                    Add(accLocal, accLocal, tmpLocal, wOutA);
                }
            }
            Muls(accLocal, accLocal, factor, wOutA);
            if constexpr (std::is_same<T, float>::value) {
                Adds(outLocal, accLocal, 0.0f, wOutA);
            } else {
                Cast(outLocal, accLocal, RoundMode::CAST_ROUND, wOutA);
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
            DataCopyPad(maxGm_[rowIdx * wOut], outLocal, extParams);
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
};
} // namespace Pool3D

#endif // POOL_3D_NCDHW_KSIZE_STRIDE_KERNEL_H_