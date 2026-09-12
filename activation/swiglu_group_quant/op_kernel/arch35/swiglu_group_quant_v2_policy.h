/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OPS_NN_SWIGLU_GROUP_QUANT_V2_POLICY_H
#define OPS_NN_SWIGLU_GROUP_QUANT_V2_POLICY_H

#include "swiglu_group_quant_v2_common.h"

namespace SwigluGroupQuant {
template <typename T0, typename T1, typename T2, bool outputOrigin>
struct V2MxPolicy {
    using TilingData = SwigluGroupQuantV2TilingData;
    static constexpr bool kIsV2 = true;

    __aicore__ static inline int64_t UbSize(const TilingData* t) { return t->ubUserBytes; }
    __aicore__ static inline int64_t InputStride(const TilingData* t) { return 2 * t->h; }
    __aicore__ static inline int64_t OutputStride(const TilingData* t) { return t->h; }
    __aicore__ static inline int64_t ScaleStride(const TilingData* t) { return t->scale1RowBytes; }
    __aicore__ static inline int64_t RowFactor(const TilingData* t) { return t->rowFactor; }
    __aicore__ static inline int64_t DFactor(const TilingData* t) { return t->dFactor; }
    __aicore__ static inline int64_t DLoop(const TilingData* t) { return t->dLoop; }
    __aicore__ static inline int64_t TailDFactor(const TilingData* t) { return t->tailDFactor; }
    __aicore__ static inline int64_t ScaleBufferCols(const TilingData* t)
    {
        return CeilDiv(t->dFactor, PER_MX_FP16) + 1;
    }
    __aicore__ static inline bool HasGroup(const TilingData* t) { return (t->flags & (1U << 1)) != 0; }
    __aicore__ static inline int64_t GroupCount(const TilingData* t) { return t->groupCount; }
    __aicore__ static inline int64_t Keep(const TilingData* t) { return t->keep; }
    __aicore__ static inline int64_t ScaleCopyCols(const TilingData* t, int64_t curCols, bool isLast)
    {
        int64_t blocks = CeilDiv(curCols, PER_MX_FP16);
        if (isLast && (CeilDiv(t->h, PER_MX_FP16) & 1) != 0) {
            ++blocks;
        }
        return blocks;
    }

    __aicore__ static inline void CopyInPaddedRows(const GlobalTensor<T0>& input, const LocalTensor<T0>& local,
                                                   int64_t rowStride, uint16_t rows, uint32_t validCols,
                                                   uint32_t storageCols)
    {
        SwigluGroupQuantV2Kernel::CopyInPaddedRows(input, local, rowStride, rows, validCols, storageCols);
    }

    template <bool hasClampLimit, bool hasWeight, typename TW>
    __aicore__ static inline void Prepare(const LocalTensor<T0>& origin, const LocalTensor<float>& u,
                                          const LocalTensor<uint8_t>& scale, const LocalTensor<float>& invScale,
                                          const LocalTensor<T0>& a, const LocalTensor<T0>& b,
                                          const LocalTensor<TW>& weight, float clampLimit, float alpha, float bias,
                                          uint16_t rows, uint32_t cols, uint32_t storageCols)
    {
        // FP4 derives its own scale from U below; skip the unused FP8 scale work.
        constexpr bool prepareScale1 =
            !(IsSameType<T1, fp4x2_e2m1_t>::value || IsSameType<T1, fp4x2_e1m2_t>::value);
        SwigluGroupQuantV2Kernel::PrepareUAndScale1<T0, T1, TW, hasClampLimit, hasWeight, prepareScale1, outputOrigin>(
            u, scale, invScale, a, b, weight, clampLimit, alpha, bias, rows, storageCols, cols,
            outputOrigin ? (__ubuf__ T0*)origin.GetPhyAddr() : nullptr);
    }

    __aicore__ static inline void Quantize(const LocalTensor<T1>& y, const LocalTensor<float>& u,
                                           const LocalTensor<float>& invScale, uint16_t rows, uint32_t cols,
                                           uint32_t storageCols)
    {
        // Fixed-U byte comparison against the bound scale_alg=1 primitive is a
        // required device test. The layout matches the legacy conversion helper.
        (void)cols;
        VFProcessSwigluMxFp8Quant<T1>(y, u, invScale, rows, storageCols);
    }

    __aicore__ static inline void CopyY(const LocalTensor<T1>& local, const GlobalTensor<T1>& output, uint16_t rows,
                                        uint32_t validCols, uint32_t storageCols, uint32_t outputStride)
    {
        SwigluGroupQuantV2Kernel::CopyOutStridedRows(local, output, rows, validCols, storageCols, outputStride);
    }
};
} // namespace SwigluGroupQuant

#endif
