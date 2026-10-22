/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once
#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#endif

namespace BatchMatMulV3Advanced {
using namespace AscendC;

__aicore__ inline bool CanRunIterBatchCaseA(const BatchMatMulV3IterBatchBasicTilingData& t)
{
    if (t.b == 0 || t.b > GetBlockNum() || t.iterBatchL1 != 1 || t.iterBatchL0 != 1 || t.innerBatch != 0 || t.m == 0 ||
        t.n == 0 || t.k == 0 || t.m > 65520 || t.n > 65520 || t.k > 65520 || t.baseM == 0 || t.baseN == 0 ||
        t.baseK == 0 || t.baseM > 4080 || t.baseN > 4080 || t.baseK > 4080 || t.baseM % 16 || t.baseN % 16 ||
        t.baseK % 16) {
        return false;
    }
    const uint64_t alignedM = (t.m + 15) / 16 * 16;
    const uint64_t alignedN = (t.n + 15) / 16 * 16;
    const uint64_t alignedK = (t.k + 15) / 16 * 16;
    return t.baseM <= alignedM && t.baseN <= alignedN && t.baseK <= alignedK && alignedM % t.baseM == 0 &&
           alignedN % t.baseN == 0 && alignedK % t.baseK == 0 &&
           2ULL * (alignedM * alignedK + alignedK * alignedN) <= TOTAL_L1_SIZE &&
           4ULL * t.baseM * t.baseK <= TOTAL_L0A_SIZE && 4ULL * t.baseN * t.baseK <= TOTAL_L0B_SIZE &&
           4ULL * t.baseM * t.baseN <= TOTAL_L0C_SIZE;
}

// Port of IterBatchAEvents3510 from iterbatch_unified_3510_fp16.asc.
// Events and full-retention NZ strides are preserved; T adds homogeneous BF16.
// Uses the unchanged 56-byte basic prefix; key 258 now carries an IterBatch extension.
template <class T, bool TAIL = false>
class IterBatchCaseAEvents {
public:
    __aicore__ inline void Init(GM_ADDR a, GM_ADDR b, GM_ADDR c, const BatchMatMulV3IterBatchBasicTilingData& t)
    {
        t_ = t;
        aGM_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(a));
        bGM_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(b));
        cGM_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(c));
        const uint32_t l2Disable = static_cast<uint32_t>(t_.l2CacheDisable);
        if (a != b && (l2Disable & 1U)) {
            aGM_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        }
        if (a != b && (l2Disable & 2U)) {
            bGM_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        }
        alignedM_ = (t_.m + 15) / 16 * 16;
        alignedK_ = (t_.k + 15) / 16 * 16;
        SetMMRowMajor();
    }
    __aicore__ inline void Process()
    {
        uint32_t batch = GetBlockIdx();
        if (batch >= t_.b)
            return;
        // Each core owns one batch. Fill full L1 incrementally in BaseK slices.
        const uint64_t bStart = uint64_t(alignedM_) * alignedK_;
        CopyK(batch, 0);
        SetFlag<HardEvent::M_MTE1>(0);
        SetFlag<HardEvent::M_MTE1>(1);
        SetFlag<HardEvent::FIX_M>(0);
        uint32_t loadIndex = 0;
        for (uint32_t m0 = 0; m0 < t_.m; m0 += t_.baseM)
            for (uint32_t n0 = 0; n0 < t_.n; n0 += t_.baseN) {
                auto c = l0c_;
                uint32_t cm = Size(t_.baseM, t_.m - m0), cn = Size(t_.baseN, t_.n - n0);
                for (uint32_t k0 = 0; k0 < t_.k; k0 += t_.baseK) {
                    uint32_t ck = Size(t_.baseK, t_.k - k0), slot = loadIndex & 1;
                    // Only the first output tile imports GM inputs; later tiles reuse L1.
                    const bool fillL1 = (m0 == 0 && n0 == 0);
                    if (fillL1)
                        WaitFlag<HardEvent::MTE2_MTE1>(0);
                    WaitFlag<HardEvent::M_MTE1>(slot);
                    auto a = l0a_[uint64_t(slot) * t_.baseM * t_.baseK];
                    auto b = l0b_[uint64_t(slot) * t_.baseN * t_.baseK];
                    LoadData2DParamsV2 la{};
                    la.mStep = Al(cm) / 16;
                    la.kStep = Al(ck) / 16;
                    la.srcStride = alignedM_ / 16;
                    la.dstStride = Al(cm) / 16;
                    la.ifTranspose = false;
                    LoadData(a, l1_[uint64_t(k0) * alignedM_ + m0 * 16ULL], la);
                    if (fillL1)
                        WaitFlag<HardEvent::MTE2_MTE1>(1);
                    LoadData2DParamsV2 lb{};
                    lb.mStep = Al(ck) / 16;
                    lb.kStep = Al(cn) / 16;
                    lb.srcStride = alignedK_ / 16;
                    lb.dstStride = Al(cn) / 16;
                    lb.ifTranspose = true;
                    LoadData(b, l1_[bStart + uint64_t(n0) * alignedK_ + k0 * 16ULL], lb);
                    // Both ready events have been consumed. Prefetch into disjoint L1
                    // addresses while the current slice proceeds through MTE1/Cube.
                    if (fillL1 && k0 + t_.baseK < t_.k)
                        CopyK(batch, k0 + t_.baseK);
                    SetFlag<HardEvent::MTE1_M>(slot);
                    WaitFlag<HardEvent::MTE1_M>(slot);
                    if (k0 == 0)
                        WaitFlag<HardEvent::FIX_M>(0);
                    MmadParams mp{};
                    mp.m = cm;
                    mp.n = cn;
                    mp.k = ck;
                    mp.disableGemv = true;
                    mp.cmatrixInitVal = k0 == 0;
                    mp.cmatrixSource = false;
                    mp.unitFlag = 0;
                    Mmad(c, a, b, mp);
                    SetFlag<HardEvent::M_MTE1>(slot);
                    ++loadIndex;
                }
                SetFlag<HardEvent::M_FIX>(0);
                WaitFlag<HardEvent::M_FIX>(0);
                FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> fp{};
                fp.mSize = cm;
                fp.nSize = cn;
                fp.srcStride = Al(cm);
                fp.dstStride = t_.n;
                fp.quantPre = IsSameType<T, bfloat16_t>::value ? QuantMode_t::F322BF16 : QuantMode_t::F322F16;
                fp.unitFlag = 0;
                Fixpipe<T, float, CFG_ROW_MAJOR>(cGM_[(uint64_t(batch) * t_.m + m0) * t_.n + n0], c, fp);
                SetFlag<HardEvent::FIX_M>(0);
            }
        WaitFlag<HardEvent::M_MTE1>(0);
        WaitFlag<HardEvent::M_MTE1>(1);
        WaitFlag<HardEvent::FIX_M>(0);
        PipeBarrier<PIPE_ALL>();
    }

private:
    __aicore__ inline void CopyK(uint32_t batch, uint32_t k0)
    {
        const uint32_t ck = Size(t_.baseK, t_.k - k0);
        // Preserve full-matrix NZ strides: A chunk is a column slab, B a row slab.
        Nd2NzParams ap{};
        ap.ndNum = 1;
        ap.nValue = t_.m;
        ap.dValue = ck;
        ap.srcDValue = t_.k;
        ap.dstNzC0Stride = alignedM_;
        ap.dstNzNStride = 1;
        DataCopy(l1_[uint64_t(k0) * alignedM_], aGM_[uint64_t(batch) * t_.m * t_.k + k0], ap);
        SetFlag<HardEvent::MTE2_MTE1>(0);
        Nd2NzParams bp{};
        bp.ndNum = 1;
        bp.nValue = ck;
        bp.dValue = t_.n;
        bp.srcDValue = t_.n;
        bp.dstNzC0Stride = alignedK_;
        bp.dstNzNStride = 1;
        uint64_t bStart = uint64_t(alignedM_) * alignedK_;
        DataCopy(l1_[bStart + uint64_t(k0) * 16], bGM_[(uint64_t(batch) * t_.k + k0) * t_.n], bp);
        SetFlag<HardEvent::MTE2_MTE1>(1);
    }
    __aicore__ static inline uint32_t Size(uint32_t x, uint32_t left)
    {
        if constexpr (TAIL)
            return left < x ? left : x;
        else
            return x;
    }
    __aicore__ static inline uint32_t Al(uint32_t x)
    {
        if constexpr (TAIL)
            return (x + 15) / 16 * 16;
        else
            return x;
    }
    BatchMatMulV3IterBatchBasicTilingData t_;
    uint32_t alignedM_ = 0;
    uint32_t alignedK_ = 0;
    GlobalTensor<T> aGM_, bGM_, cGM_;
    LocalTensor<T> l1_{TPosition::A1, 0, AscendC::TOTAL_L1_SIZE};
    LocalTensor<T> l0a_{TPosition::A2, 0, AscendC::TOTAL_L0A_SIZE};
    LocalTensor<T> l0b_{TPosition::B2, 0, AscendC::TOTAL_L0B_SIZE};
    LocalTensor<float> l0c_{TPosition::CO1, 0, AscendC::TOTAL_L0C_SIZE};
};

template <class T>
__aicore__ inline void RunIterBatchCaseA(GM_ADDR a, GM_ADDR b, GM_ADDR c,
                                         const BatchMatMulV3IterBatchBasicTilingData& t)
{
    const bool tail = t.m % t.baseM || t.n % t.baseN || t.k % t.baseK;
    if (tail) {
        IterBatchCaseAEvents<T, true> op;
        op.Init(a, b, c, t);
        op.Process();
    } else {
        IterBatchCaseAEvents<T, false> op;
        op.Init(a, b, c, t);
        op.Process();
    }
}
} // namespace BatchMatMulV3Advanced
