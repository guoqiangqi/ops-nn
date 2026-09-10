/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OPS_NN_SWIGLU_MX_QUANT_POLICY_H
#define OPS_NN_SWIGLU_MX_QUANT_POLICY_H

namespace SwigluGroupQuant {
// The default policy is deliberately a zero-state adapter. It preserves the V1
// tiling type and calls the original V1 numerical helpers with the original
// template parameters and argument order.
template <typename T0, typename T1, typename T2, bool outputOrigin>
struct LegacyMxPolicy {
    using TilingData = SwigluGroupQuantTilingData;
    static constexpr bool kIsV2 = false;

    __aicore__ static inline int64_t UbSize(const TilingData* t) { return t->ubSize; }
    __aicore__ static inline int64_t InputStride(const TilingData* t) { return t->d; }
    __aicore__ static inline int64_t OutputStride(const TilingData* t) { return t->splitD; }
    __aicore__ static inline int64_t ScaleStride(const TilingData* t) { return t->scaleCol; }
    __aicore__ static inline int64_t RowFactor(const TilingData* t) { return t->rowFactor; }
    __aicore__ static inline int64_t DFactor(const TilingData* t) { return t->dFactor; }
    __aicore__ static inline int64_t DLoop(const TilingData* t) { return t->dLoop; }
    __aicore__ static inline int64_t TailDFactor(const TilingData* t) { return t->tailDFactor; }
    __aicore__ static inline int64_t ScaleBufferCols(const TilingData* t) { return CeilDiv(t->dFactor, PER_MX_FP16); }
    __aicore__ static inline int64_t ScaleCopyCols(const TilingData*, int64_t curCols, bool)
    {
        return CeilDiv(curCols, PER_MX_FP16);
    }

    template <bool hasClampLimit, bool hasWeight>
    __aicore__ static inline void Prepare(const LocalTensor<T0>& yOriginLocal, const LocalTensor<float>& yLocal,
                                          const LocalTensor<uint8_t>& scaleLocal,
                                          const LocalTensor<float>& invScaleLocal, const LocalTensor<T0>& x0Local,
                                          const LocalTensor<T0>& x1Local, const LocalTensor<float>& weightLocal,
                                          float clampLimit, float alpha, float bias, uint16_t rows, uint32_t cols,
                                          uint32_t storageCols, bool interleaved)
    {
        (void)alpha;
        (void)bias;
        (void)interleaved;
        (void)storageCols;
        VFProcessSwigluMxFp8InvScale<T0, T1, hasClampLimit, outputOrigin, hasWeight>(
            yOriginLocal, yLocal, scaleLocal, invScaleLocal, x0Local, x1Local, weightLocal, clampLimit, rows, cols);
    }

    __aicore__ static inline void Quantize(const LocalTensor<T1>& yLocal, const LocalTensor<float>& uLocal,
                                           const LocalTensor<float>& invScaleLocal, uint16_t rows, uint32_t cols,
                                           uint32_t storageCols)
    {
        (void)storageCols;
        VFProcessSwigluMxFp8Quant<T1>(yLocal, uLocal, invScaleLocal, rows, cols);
    }

    __aicore__ static inline void CopyY(const LocalTensor<T1>& local, const GlobalTensor<T1>& output, uint16_t rows,
                                        uint32_t validCols, uint32_t, uint32_t outputStride)
    {
        CopyOut(local, output, rows, validCols, outputStride - validCols);
    }
};
} // namespace SwigluGroupQuant

#endif
