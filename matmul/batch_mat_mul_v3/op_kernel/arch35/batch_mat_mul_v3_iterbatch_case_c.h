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
#include "batch_mat_mul_v3_iterbatch_case_c_params.h"

namespace BatchMatMulV3Advanced {
using namespace AscendC;

// Port of the strict resident branch in IterBatchStream3510. The original
// queue ordering, two L0C slots and MMAD/Fixpipe unit flags are preserved.
// Tile selection stays on Host; device initialization only derives physical layouts.
__aicore__ inline BatchMatMulV3IterBatchCaseCParams DecodeIterBatchCaseC(const BatchMatMulV3IterBatchTilingData& wire,
                                                                         uint32_t blocks)
{
    const auto& b = wire.basic;
    BatchMatMulV3IterBatchCaseCParams t{};
    t.batch = b.b;
    t.m = b.m;
    t.n = b.n;
    t.k = b.k;
    t.blocks = blocks;
    t.baseM = b.baseM;
    t.baseN = b.baseN;
    t.baseK = b.baseK;
    t.mode = wire.mode;
    t.kL1 = wire.kL1;
    t.residentPrefetch = wire.residentPrefetch;
    const bool ar = t.mode == BatchMatMulV3CaseCMode::A_K || t.mode == BatchMatMulV3CaseCMode::A_PANEL;
    const uint32_t ak = (t.k + 15) / 16 * 16;
    t.panelM = ar ? (t.m + 15) / 16 * 16 : wire.streamPanel;
    t.panelN = ar ? wire.streamPanel : (t.n + 15) / 16 * 16;
    t.aRows = t.panelM;
    t.aCols = ar ? ak : t.kL1;
    t.bRows = ar ? t.kL1 : ak;
    t.bCols = t.panelN;
    t.aSlots = ar ? 1 + t.residentPrefetch : 2;
    t.bSlots = ar ? 2 : 1 + t.residentPrefetch;
    t.hasTail = t.m % t.baseM || t.n % t.baseN || t.k % t.baseK || t.k % t.kL1 || t.panelM % t.baseM ||
                t.panelN % t.baseN || t.kL1 % t.baseK;
    t.l2CacheDisable = static_cast<uint32_t>(b.l2CacheDisable);
    return t;
}

template <class T, uint32_t MODE, bool TAIL = false>
class IterBatchCaseCStream {
public:
    __aicore__ inline void Init(GM_ADDR a, GM_ADDR b, GM_ADDR c, const BatchMatMulV3IterBatchCaseCParams& t)
    {
        t_ = t;
        aGM_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(a));
        bGM_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(b));
        cGM_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(c));
        if (t_.l2CacheDisable) {
            aGM_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
            bGM_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        }
        SetMMRowMajor();
        pipe_.InitBuffer(a1Queue_, t_.aSlots, 2 * t_.aRows * t_.aCols);
        pipe_.InitBuffer(b1Queue_, t_.bSlots, 2 * t_.bRows * t_.bCols);
        pipe_.InitBuffer(a2Queue_, 2U, 2 * t_.baseM * t_.baseK);
        pipe_.InitBuffer(b2Queue_, 2U, 2 * t_.baseK * t_.baseN);
        pipe_.InitBuffer(cBuffer_, 4 * 2U * t_.baseM * t_.baseN);
    }
    __aicore__ inline void Process()
    {
        const uint32_t core = GetBlockIdx();
        if (core >= t_.blocks || core >= t_.batch)
            return;
        // Contiguous balanced intervals also define the next-batch prefetch order.
        const uint32_t first = uint64_t(t_.batch) * core / t_.blocks;
        const uint32_t end = uint64_t(t_.batch) * (uint64_t(core) + 1) / t_.blocks;
        if (first < end) {
            ProcessResident(first, end - first);
        }
        PipeBarrier<PIPE_ALL>();
    }

private:
    __aicore__ static inline uint32_t Size(uint32_t base, uint32_t left)
    {
        if constexpr (TAIL)
            return left < base ? left : base;
        else
            return base;
    }
    __aicore__ static inline uint32_t Al(uint32_t x)
    {
        if constexpr (TAIL)
            return (x + 15) / 16 * 16;
        else
            return x; // Host has proved every tile is aligned and complete.
    }
    static constexpr bool AR = MODE == BatchMatMulV3CaseCMode::A_K || MODE == BatchMatMulV3CaseCMode::A_PANEL;
    static constexpr bool PANEL = MODE == BatchMatMulV3CaseCMode::A_PANEL || MODE == BatchMatMulV3CaseCMode::B_PANEL;

    __aicore__ inline void CopyA(uint32_t batch, uint32_t m0, uint32_t k0)
    {
        LocalTensor<T> a1 = a1Queue_.AllocTensor<T>();
        Nd2NzParams p{};
        p.ndNum = 1;
        p.nValue = Size(t_.aRows, t_.m - m0);
        p.dValue = Size(t_.aCols, t_.k - k0);
        p.srcDValue = t_.k;
        p.dstNzC0Stride = t_.aRows;
        p.dstNzNStride = 1;
        DataCopy(a1, aGM_[(static_cast<uint64_t>(batch) * t_.m + m0) * t_.k + k0], p);
        a1Queue_.EnQue(a1);
    }
    __aicore__ inline void CopyB(uint32_t batch, uint32_t k0, uint32_t n0)
    {
        LocalTensor<T> b1 = b1Queue_.AllocTensor<T>();
        Nd2NzParams p{};
        p.ndNum = 1;
        p.nValue = Size(t_.bRows, t_.k - k0);
        p.dValue = Size(t_.bCols, t_.n - n0);
        p.srcDValue = t_.n;
        p.dstNzC0Stride = t_.bRows;
        p.dstNzNStride = 1;
        DataCopy(b1, bGM_[(static_cast<uint64_t>(batch) * t_.k + k0) * t_.n + n0], p);
        b1Queue_.EnQue(b1);
    }
    __aicore__ inline void CopyResident(uint32_t batch)
    {
        if constexpr (AR)
            CopyA(batch, 0, 0);
        else
            CopyB(batch, 0, 0);
    }
    __aicore__ inline void CopyStream(uint32_t batch, uint32_t panel0, uint32_t k0)
    {
        if constexpr (AR)
            CopyB(batch, k0, panel0);
        else
            CopyA(batch, panel0, k0);
    }
    __aicore__ inline LocalTensor<T> GetResident()
    {
        if constexpr (AR)
            return a1Queue_.DeQue<T>();
        else
            return b1Queue_.DeQue<T>();
    }
    __aicore__ inline LocalTensor<T> GetStream()
    {
        if constexpr (AR)
            return b1Queue_.DeQue<T>();
        else
            return a1Queue_.DeQue<T>();
    }
    __aicore__ inline void FreeResident(LocalTensor<T>& r)
    {
        if constexpr (AR)
            a1Queue_.FreeTensor(r);
        else
            b1Queue_.FreeTensor(r);
    }
    __aicore__ inline void FreeStream(LocalTensor<T>& s)
    {
        if constexpr (AR)
            b1Queue_.FreeTensor(s);
        else
            a1Queue_.FreeTensor(s);
    }
    __aicore__ inline LocalTensor<float> NextC()
    {
        uint32_t slot = outputIndex_++ % 2U;
        return cBuffer_.Get<float>()[slot * t_.baseM * t_.baseN];
    }
    __aicore__ inline void Multiply(LocalTensor<float>& c, const LocalTensor<T>& a1, const LocalTensor<T>& b1,
                                    uint32_t am, uint32_t ak, uint32_t bn, uint32_t bk, uint32_t cm, uint32_t cn,
                                    uint32_t ck, bool first, bool last)
    {
        // Input NZ offset (elements): col/16 * rows*16 + row*16.
        // The pitches are stored L1 matrix dimensions, not L0 tile dimensions.
        uint64_t aOffset = static_cast<uint64_t>(ak) * t_.aRows + am * 16ULL;
        uint64_t bOffset = static_cast<uint64_t>(bn) * t_.bRows + bk * 16ULL;
        LocalTensor<T> a2 = a2Queue_.AllocTensor<T>();
        LoadData2DParamsV2 ap{};
        ap.mStep = Al(cm) / 16;
        ap.kStep = Al(ck) / 16;
        ap.srcStride = t_.aRows / 16;
        ap.dstStride = Al(cm) / 16;
        ap.ifTranspose = false;
        LoadData(a2, a1[aOffset], ap);
        a2Queue_.EnQue(a2);
        LocalTensor<T> b2 = b2Queue_.AllocTensor<T>();
        LoadData2DParamsV2 bp{};
        bp.mStep = Al(ck) / 16;
        bp.kStep = Al(cn) / 16;
        bp.srcStride = t_.bRows / 16;
        bp.dstStride = Al(cn) / 16;
        bp.ifTranspose = true;
        LoadData(b2, b1[bOffset], bp);
        b2Queue_.EnQue(b2);
        LocalTensor<T> ar = a2Queue_.DeQue<T>();
        LocalTensor<T> br = b2Queue_.DeQue<T>();
        MmadParams mp{};
        mp.m = cm;
        mp.n = cn;
        mp.k = ck;
        mp.disableGemv = true;
        mp.cmatrixInitVal = first;
        mp.cmatrixSource = false;
        mp.unitFlag = last ? 3 : 2;
        Mmad(c, ar, br, mp);
        if (Al(cm) * Al(cn) < 4096)
            PipeBarrier<PIPE_M>();
        a2Queue_.FreeTensor(ar);
        b2Queue_.FreeTensor(br);
    }
    __aicore__ inline void Store(uint32_t batch, uint32_t m0, uint32_t n0, const LocalTensor<float>& c)
    {
        FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> fp{};
        uint32_t cm = Size(t_.baseM, t_.m - m0), cn = Size(t_.baseN, t_.n - n0);
        fp.mSize = cm;
        fp.nSize = cn;
        fp.srcStride = Al(cm);
        fp.dstStride = t_.n;
        fp.quantPre = IsSameType<T, bfloat16_t>::value ? QuantMode_t::F322BF16 : QuantMode_t::F322F16;
        fp.unitFlag = 3;
        Fixpipe<T, float, CFG_ROW_MAJOR>(cGM_[(static_cast<uint64_t>(batch) * t_.m + m0) * t_.n + n0], c, fp);
    }
    __aicore__ inline void ComputeFullK(uint32_t batch, uint32_t m0, uint32_t n0, uint32_t am, uint32_t bn,
                                        const LocalTensor<T>& a1, const LocalTensor<T>& b1)
    {
        LocalTensor<float> c = NextC();
        uint32_t cm = Size(t_.baseM, t_.m - m0), cn = Size(t_.baseN, t_.n - n0);
        for (uint32_t k0 = 0; k0 < t_.k; k0 += t_.baseK)
            Multiply(c, a1, b1, am, k0, bn, k0, cm, cn, Size(t_.baseK, t_.k - k0), k0 == 0, k0 + t_.baseK >= t_.k);
        Store(batch, m0, n0, c);
    }
    __aicore__ inline void ProcessResident(uint32_t firstBatch, uint32_t count)
    {
        if (t_.residentPrefetch)
            CopyResident(firstBatch);
        CopyStream(firstBatch, 0, 0);
        uint32_t panelStep = AR ? t_.panelN : t_.panelM;
        uint32_t panelEnd = AR ? t_.n : t_.m;
        for (uint32_t bi = 0; bi < count; ++bi) {
            uint32_t batch = firstBatch + bi;
            if (!t_.residentPrefetch)
                CopyResident(batch);
            LocalTensor<T> r = GetResident();
            for (uint32_t panel0 = 0; panel0 < panelEnd; panel0 += panelStep) {
                if constexpr (PANEL) {
                    if (panel0 + panelStep < panelEnd)
                        CopyStream(batch, panel0 + panelStep, 0);
                    else if (bi + 1 < count)
                        CopyStream(batch + 1, 0, 0);
                    if (panel0 == 0 && t_.residentPrefetch && bi + 1 < count)
                        CopyResident(batch + 1);
                    LocalTensor<T> s = GetStream();
                    // Full-K streaming panels remain resident across every output
                    // tile belonging to the panel, so neither input is GM-reloaded.
                    for (uint32_t mi = 0; mi < t_.panelM; mi += t_.baseM)
                        for (uint32_t ni = 0; ni < t_.panelN; ni += t_.baseN) {
                            uint32_t m0 = AR ? mi : panel0 + mi;
                            uint32_t n0 = AR ? panel0 + ni : ni;
                            if constexpr (TAIL) {
                                if (m0 >= t_.m || n0 >= t_.n)
                                    continue;
                            }
                            if constexpr (AR)
                                ComputeFullK(batch, m0, n0, mi, ni, r, s);
                            else
                                ComputeFullK(batch, m0, n0, mi, ni, s, r);
                        }
                    FreeStream(s);
                } else {
                    LocalTensor<float> c = NextC();
                    uint32_t cm = Size(t_.baseM, t_.m - (AR ? 0 : panel0));
                    uint32_t cn = Size(t_.baseN, t_.n - (AR ? panel0 : 0));
                    for (uint32_t k0 = 0; k0 < t_.k; k0 += t_.kL1) {
                        if (k0 + t_.kL1 < t_.k)
                            CopyStream(batch, panel0, k0 + t_.kL1);
                        else if (panel0 + panelStep < panelEnd)
                            CopyStream(batch, panel0 + panelStep, 0);
                        else if (bi + 1 < count)
                            CopyStream(batch + 1, 0, 0);
                        if (panel0 == 0 && k0 == 0 && t_.residentPrefetch && bi + 1 < count)
                            CopyResident(batch + 1);
                        LocalTensor<T> s = GetStream();
                        uint32_t sliceK = Size(t_.kL1, t_.k - k0);
                        for (uint32_t ki = 0; ki < sliceK; ki += t_.baseK) {
                            bool first = k0 == 0 && ki == 0;
                            bool last = k0 + ki + t_.baseK >= t_.k;
                            uint32_t ck = Size(t_.baseK, sliceK - ki);
                            if constexpr (AR)
                                Multiply(c, r, s, 0, k0 + ki, 0, ki, cm, cn, ck, first, last);
                            else
                                Multiply(c, s, r, 0, ki, 0, k0 + ki, cm, cn, ck, first, last);
                        }
                        FreeStream(s);
                    }
                    Store(batch, AR ? 0 : panel0, AR ? panel0 : 0, c);
                }
            }
            FreeResident(r);
        }
    }
    BatchMatMulV3IterBatchCaseCParams t_;
    uint32_t outputIndex_ = 0;
    TPipe pipe_;
    TQue<TPosition::A1, 2> a1Queue_;
    TQue<TPosition::B1, 2> b1Queue_;
    TQue<TPosition::A2, 2> a2Queue_;
    TQue<TPosition::B2, 2> b2Queue_;
    TBuf<TPosition::CO1> cBuffer_;
    GlobalTensor<T> aGM_, bGM_, cGM_;
};
template <class T, bool TAIL>
__aicore__ inline void DispatchIterBatchCaseC(GM_ADDR a, GM_ADDR b, GM_ADDR c,
                                              const BatchMatMulV3IterBatchCaseCParams& t)
{
    using namespace BatchMatMulV3CaseCMode;
    switch (t.mode) {
        case A_K: {
            IterBatchCaseCStream<T, A_K, TAIL> op;
            op.Init(a, b, c, t);
            op.Process();
            break;
        }
        case B_K: {
            IterBatchCaseCStream<T, B_K, TAIL> op;
            op.Init(a, b, c, t);
            op.Process();
            break;
        }
        case A_PANEL: {
            IterBatchCaseCStream<T, A_PANEL, TAIL> op;
            op.Init(a, b, c, t);
            op.Process();
            break;
        }
        case B_PANEL: {
            IterBatchCaseCStream<T, B_PANEL, TAIL> op;
            op.Init(a, b, c, t);
            op.Process();
            break;
        }
    }
}

template <class T>
__aicore__ inline void RunIterBatchCaseC(GM_ADDR a, GM_ADDR b, GM_ADDR c, const BatchMatMulV3IterBatchCaseCParams& t)
{
    if (t.hasTail) {
        DispatchIterBatchCaseC<T, true>(a, b, c, t);
    } else {
        DispatchIterBatchCaseC<T, false>(a, b, c, t);
    }
}
} // namespace BatchMatMulV3Advanced
