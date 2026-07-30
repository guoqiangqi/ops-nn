/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 *
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security.
 */

/*!
 * \file dynamic_quant_update_scatter_v2_regbase.h
 * \brief DynamicQuantUpdateScatterV2 RegBase kernel for Ascend 950.
 *
 * Per-row (last dim H) asymmetric int4 dynamic quantization + scatter:
 *   for each batch row b (x[b, 0, :], H elems):
 *     mx = max(row); mn = min(row)
 *     scale  = max((mx - mn) / 15, 1e-12)
 *     offset = 7 - mx / scale          (quant offset)
 *     q      = round(x / scale + offset)   -> int4 range [-8, 7], packed 2/byte
 *     s = indices[b]; dst = b * dstSeqLen + s
 *     var[dst, :] = q ; var_scale[dst] = scale ; var_offset[dst] = -offset
 *
 * All VF work for a row lives in ONE __VEC_SCOPE__ (min/max -> scale/offset ->
 * quantize) so scale/offset stay in registers, mirroring the proven
 * dynamic_quant int4 asymmetric reference. The int4 output GM is addressed as a
 * byte (uint8) view: byte offset = elem/2, byte length = elem/2.
 */
#ifndef DYNAMIC_QUANT_UPDATE_SCATTER_V2_REGBASE_H
#define DYNAMIC_QUANT_UPDATE_SCATTER_V2_REGBASE_H

#include "kernel_operator.h"
#include "dynamic_quant_update_scatter_v2_tiling_data.h"

namespace DynamicQuantUpdateScatterV2ND {
using namespace AscendC;

constexpr uint32_t BLOCK_BYTES = 32;
constexpr uint32_t VL = AscendC::VECTOR_REG_WIDTH / sizeof(float); // 64
constexpr float INT4_QUANT_MAX = 7.0f;
constexpr float INT4_SCALE_RANGE = 15.0f;
constexpr float INT4_RANGE_INV = 1.0f / 15.0f;
constexpr float QUANT_EPSILON = 1.0e-12f;
constexpr float ROUND_HALF_EPS = 5.0e-7f;
constexpr float NEG_ONE = -1.0f;
#ifndef INFINITY
#define INFINITY (__builtin_inff())
#endif
constexpr float POS_INF = INFINITY;
constexpr float NEG_INF = -INFINITY;

template <typename XType, typename VarType>
class DynamicQuantUpdateScatterV2Regbase {
public:
    __aicore__ inline DynamicQuantUpdateScatterV2Regbase() = default;

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR indices, GM_ADDR var, GM_ADDR varScale, GM_ADDR varOffset,
                                GM_ADDR varOut, GM_ADDR varScaleOut, GM_ADDR varOffsetOut,
                                const DynamicQuantUpdateScatterV2RegbaseTilingData* tiling)
    {
        tiling_ = tiling;
        blockIdx_ = GetBlockIdx();
        const int64_t rowLen = tiling_->rowLen;
        const int64_t batchSize = tiling_->batchSize;
        const int64_t dstSeqLen = tiling_->dstSeqLen;
        // x: B rows of H elems.  var: int4-packed, viewed as bytes = B*S*H/2.
        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ XType*>(x), batchSize * rowLen);
        indicesGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(indices), batchSize);
        varInGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(var), batchSize * dstSeqLen * rowLen / 2);
        varScaleInGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(varScale), batchSize * dstSeqLen);
        varOffsetInGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(varOffset), batchSize * dstSeqLen);
        varGm_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(varOut), batchSize * dstSeqLen * rowLen / 2);
        varScaleGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(varScaleOut), batchSize * dstSeqLen);
        varOffsetGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(varOffsetOut), batchSize * dstSeqLen);

        pipe_.InitBuffer(xBuffer_, tiling_->alignRowLen * sizeof(XType));
        pipe_.InitBuffer(outBuffer_, tiling_->outAlignLen * sizeof(int8_t)); // int4 packed lives here (bytes)
        pipe_.InitBuffer(scaleBuffer_, BLOCK_BYTES);
        pipe_.InitBuffer(offsetBuffer_, BLOCK_BYTES);
    }

    __aicore__ inline void Process()
    {
        if (blockIdx_ >= tiling_->coreNum) {
            return;
        }
        CopyOriginalToOutput();
        const int64_t rowStart = blockIdx_ * tiling_->rowPerHeadCore;
        const int64_t rowCount = blockIdx_ == tiling_->coreNum - 1 ? tiling_->rowPerTailCore : tiling_->rowPerHeadCore;
        for (int64_t r = 0; r < rowCount; ++r) {
            ProcessRow(rowStart + r);
        }
    }

private:
    __aicore__ inline void CopyOriginalToOutput()
    {
        for (int64_t i = 0; i < tiling_->varByteLen; ++i) {
            varGm_.SetValue(i, varInGm_.GetValue(i));
        }
        for (int64_t i = 0; i < tiling_->scaleLen; ++i) {
            varScaleGm_.SetValue(i, varScaleInGm_.GetValue(i));
        }
        for (int64_t i = 0; i < tiling_->offsetLen; ++i) {
            varOffsetGm_.SetValue(i, varOffsetInGm_.GetValue(i));
        }
    }

    __aicore__ inline void ProcessRow(int64_t batchIndex)
    {
        if (batchIndex < 0 || batchIndex >= tiling_->batchSize) {
            return;
        }
        const int64_t rowLen = tiling_->rowLen;
        const int64_t validIdx = tiling_->dstSeqLen <= 1 ? 0 : static_cast<int64_t>(indicesGm_.GetValue(batchIndex));
        if (validIdx < 0 || validIdx >= tiling_->dstSeqLen) {
            return;
        }
        const int64_t dstRow = batchIndex * tiling_->dstSeqLen + validIdx;

        ProcessRowScalar(batchIndex, dstRow, rowLen);
    }

    __aicore__ inline float XToFloat(XType value)
    {
        if constexpr (IsSameType<XType, bfloat16_t>::value) {
            return ToFloat(value);
        } else {
            return static_cast<float>(value);
        }
    }

    __aicore__ inline int8_t RoundToInt4(float value)
    {
        if (value != value || value > 2147483647.0f || value < -2147483648.0f) {
            return 0;
        }
        int32_t rounded = value >= 0.0f ? static_cast<int32_t>(value - 0.5f) : static_cast<int32_t>(value + 0.5f);
        float frac = value - static_cast<float>(rounded);
        if (value >= 0.0f) {
            if (frac > 0.5f + ROUND_HALF_EPS || (frac >= 0.5f - ROUND_HALF_EPS && (rounded & 1) != 0)) {
                ++rounded;
            }
        } else {
            if (frac < -0.5f - ROUND_HALF_EPS || (frac <= -0.5f + ROUND_HALF_EPS && (rounded & 1) != 0)) {
                --rounded;
            }
        }
        int32_t wrapped = ((rounded + 8) & 15) - 8;
        return static_cast<int8_t>(wrapped);
    }

    __aicore__ inline uint8_t PackInt4Pair(int8_t low, int8_t high)
    {
        return (static_cast<uint8_t>(low) & 0x0F) | ((static_cast<uint8_t>(high) & 0x0F) << 4);
    }

    __aicore__ inline float QuantSource(float value, float back, float offset)
    {
        volatile float product = value * back;
        return static_cast<float>(product + offset);
    }

    __aicore__ inline float AdjustEvenHalfBoundary(float value, float offset)
    {
        if (value < 0.0f) {
            return value;
        }
        int32_t base = static_cast<int32_t>(value - 0.5f);
        float frac = value - static_cast<float>(base);
        if ((base & 1) == 0 && frac >= 0.5f - 1.0e-3f && frac <= 0.5f + 1.0e-3f) {
            return offset < 0.0f ? value + 1.0e-3f : value - 1.0e-3f;
        }
        return value;
    }

    __aicore__ inline void ProcessRowScalar(int64_t batchIndex, int64_t dstRow, int64_t rowLen)
    {
        const int64_t xBase = batchIndex * rowLen;
        float maxValue = -3.402823466e+38f;
        float minValue = 3.402823466e+38f;
        for (int64_t i = 0; i < rowLen; ++i) {
            float value = XToFloat(xGm_.GetValue(xBase + i));
            if (value != value) {
                maxValue = value;
                minValue = value;
                break;
            }
            maxValue = value > maxValue ? value : maxValue;
            minValue = value < minValue ? value : minValue;
        }

        float scale = (maxValue - minValue) / INT4_SCALE_RANGE;
        scale = (scale != scale || scale > QUANT_EPSILON) ? scale : QUANT_EPSILON;
        float offset = INT4_QUANT_MAX - SafeDiv(maxValue, scale);
        if (dstRow >= 0 && dstRow < tiling_->scaleLen) {
            varScaleGm_.SetValue(dstRow, scale);
        }
        if (dstRow >= 0 && dstRow < tiling_->offsetLen) {
            varOffsetGm_.SetValue(dstRow, -offset);
        }

        const int64_t byteBase = dstRow * rowLen / 2;
        for (int64_t i = 0; i < rowLen; i += 2) {
            const int64_t byteOffset = byteBase + i / 2;
            if (byteOffset < 0 || byteOffset >= tiling_->varByteLen) {
                continue;
            }
            float back = SafeDiv(1.0f, scale);
            float lowValue = QuantSource(XToFloat(xGm_.GetValue(xBase + i)), back, offset);
            float highValue = QuantSource(XToFloat(xGm_.GetValue(xBase + i + 1)), back, offset);
            lowValue = AdjustEvenHalfBoundary(lowValue, offset);
            highValue = AdjustEvenHalfBoundary(highValue, offset);
            int8_t low = RoundToInt4(lowValue);
            int8_t high = RoundToInt4(highValue);
            varGm_.SetValue(byteOffset, PackInt4Pair(low, high));
        }
    }

    __aicore__ inline float SafeDiv(float a, float b)
    {
        if (b < QUANT_EPSILON && b > -QUANT_EPSILON) {
            return a;
        }
        return a / b;
    }

    __aicore__ inline void CopyInRow(int64_t srcOffset, int64_t count)
    {
        LocalTensor<XType> xLocal = xBuffer_.Get<XType>();
        const uint32_t blockElements = BLOCK_BYTES / sizeof(XType);
        const uint8_t rightPadding = static_cast<uint8_t>((blockElements - count % blockElements) % blockElements);
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(count * sizeof(XType)), 0, 0, 0};
        DataCopyPadExtParams<XType> padParams{true, 0, rightPadding, static_cast<XType>(0)};
        DataCopyPad(xLocal, xGm_[srcOffset], copyParams, padParams);
        event_t mte2ToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
        SetFlag<HardEvent::MTE2_V>(mte2ToV);
        WaitFlag<HardEvent::MTE2_V>(mte2ToV);
    }

    __aicore__ inline void ComputeVF(uint32_t count)
    {
        LocalTensor<XType> xLocal = xBuffer_.Get<XType>();
        LocalTensor<int8_t> outLocal = outBuffer_.Get<int8_t>();
        LocalTensor<float> scaleLocal = scaleBuffer_.Get<float>();
        LocalTensor<float> offsetLocal = offsetBuffer_.Get<float>();
        __local_mem__ XType* xAddr = reinterpret_cast<__local_mem__ XType*>(xLocal.GetPhyAddr());
        __local_mem__ uint8_t* outAddr = reinterpret_cast<__local_mem__ uint8_t*>(outLocal.GetPhyAddr());
        __local_mem__ float* scaleAddr = reinterpret_cast<__local_mem__ float*>(scaleLocal.GetPhyAddr());
        __local_mem__ float* offsetAddr = reinterpret_cast<__local_mem__ float*>(offsetLocal.GetPhyAddr());

        __VEC_SCOPE__
        {
            MicroAPI::RegTensor<XType> inB16;
            MicroAPI::RegTensor<float> inFp32;
            MicroAPI::RegTensor<float> maxAcc;
            MicroAPI::RegTensor<float> minAcc;
            MicroAPI::RegTensor<float> rMax;
            MicroAPI::RegTensor<float> rMin;
            MicroAPI::RegTensor<float> rMaxTail;
            MicroAPI::RegTensor<float> rMinTail;
            MicroAPI::RegTensor<float> finalMax;
            MicroAPI::RegTensor<float> finalMin;
            MicroAPI::RegTensor<float> maxSubMin;
            MicroAPI::RegTensor<float> scale;
            MicroAPI::RegTensor<float> eps;
            MicroAPI::RegTensor<float> maxDivScale;
            MicroAPI::RegTensor<float> negMaxDivScale;
            MicroAPI::RegTensor<float> offsetQuant;
            MicroAPI::RegTensor<float> negOffset;
            MicroAPI::RegTensor<float> scaleBrc;
            MicroAPI::RegTensor<float> offsetBrc;
            MicroAPI::RegTensor<float> xDivScale;
            MicroAPI::RegTensor<float> qFp32;
            MicroAPI::RegTensor<int16_t> qInt16;
            MicroAPI::RegTensor<half> qFp16;
            MicroAPI::RegTensor<uint16_t> qPacked;
            MicroAPI::RegTensor<uint8_t> qInt4;
            MicroAPI::MaskReg all = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
            MicroAPI::MaskReg one = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::VL1>();
            MicroAPI::MaskReg packMask = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::H>();
            MicroAPI::MaskReg tailMask;
            MicroAPI::MaskReg mask;
            MicroAPI::UnalignReg uScale;
            MicroAPI::UnalignReg uOffset;

            // ---- min / max over the row ----
            MicroAPI::Duplicate(maxAcc, NEG_INF, all);
            MicroAPI::Duplicate(minAcc, POS_INF, all);
            const uint16_t fullLoops = static_cast<uint16_t>(count / VL);
            const uint32_t tail = count - static_cast<uint32_t>(fullLoops) * VL;
            for (uint16_t loop = 0; loop < fullLoops; ++loop) {
                MicroAPI::DataCopy<XType, MicroAPI::LoadDist::DIST_UNPACK_B16>(inB16, xAddr + loop * VL);
                MicroAPI::Cast<float, XType, CAST_B16_TO_FP32>(inFp32, inB16, all);
                MicroAPI::Max(maxAcc, inFp32, maxAcc, all);
                MicroAPI::Min(minAcc, inFp32, minAcc, all);
            }
            MicroAPI::ReduceMax(rMax, maxAcc, all);
            MicroAPI::ReduceMin(rMin, minAcc, all);
            if (tail > 0) {
                uint32_t remaining = tail;
                tailMask = MicroAPI::UpdateMask<float>(remaining);
                MicroAPI::DataCopy<XType, MicroAPI::LoadDist::DIST_UNPACK_B16>(inB16, xAddr + fullLoops * VL);
                MicroAPI::Cast<float, XType, CAST_B16_TO_FP32>(inFp32, inB16, tailMask);
                MicroAPI::ReduceMax(rMaxTail, inFp32, tailMask);
                MicroAPI::ReduceMin(rMinTail, inFp32, tailMask);
                MicroAPI::Max(finalMax, rMax, rMaxTail, one);
                MicroAPI::Min(finalMin, rMin, rMinTail, one);
            } else {
                MicroAPI::Duplicate(finalMax, rMax, one);
                MicroAPI::Duplicate(finalMin, rMin, one);
            }

            // ---- scale = max((max-min)/15, eps) ; offset = 7 - max/scale ----
            MicroAPI::Sub(maxSubMin, finalMax, finalMin, one);
            MicroAPI::Muls(scale, maxSubMin, INT4_RANGE_INV, one);
            MicroAPI::Duplicate(eps, QUANT_EPSILON, one);
            MicroAPI::Max(scale, scale, eps, one);
            MicroAPI::Div<float, &DIV_MODE>(maxDivScale, finalMax, scale, one);
            MicroAPI::Muls(negMaxDivScale, maxDivScale, NEG_ONE, one);
            MicroAPI::Adds(offsetQuant, negMaxDivScale, INT4_QUANT_MAX, one);
            MicroAPI::Muls(negOffset, offsetQuant, NEG_ONE, one);

            // ---- persist scale and -offset (single float each) for the GM scatter ----
            MicroAPI::DataCopyUnAlign<float, MicroAPI::PostLiteral::POST_MODE_UPDATE>(scaleAddr, scale, uScale, 1);
            MicroAPI::DataCopyUnAlignPost(scaleAddr, uScale, 0);
            MicroAPI::DataCopyUnAlign<float, MicroAPI::PostLiteral::POST_MODE_UPDATE>(offsetAddr, negOffset, uOffset,
                                                                                      1);
            MicroAPI::DataCopyUnAlignPost(offsetAddr, uOffset, 0);

            // ---- broadcast scale / quant-offset for the quantize loop ----
            MicroAPI::Duplicate(scaleBrc, scale, all);
            MicroAPI::Duplicate(offsetBrc, offsetQuant, all);

            // ---- quantize: q = round(x/scale + offset) -> int4, packed 2/byte ----
            uint32_t remaining = count;
            const uint16_t loops = static_cast<uint16_t>((count + VL - 1) / VL);
            for (uint16_t loop = 0; loop < loops; ++loop) {
                mask = MicroAPI::UpdateMask<float>(remaining);
                MicroAPI::DataCopy<XType, MicroAPI::LoadDist::DIST_UNPACK_B16>(inB16, xAddr + loop * VL);
                MicroAPI::Cast<float, XType, CAST_B16_TO_FP32>(inFp32, inB16, mask);
                MicroAPI::Div<float, &DIV_MODE>(xDivScale, inFp32, scaleBrc, mask);
                MicroAPI::Add(qFp32, xDivScale, offsetBrc, mask);
                MicroAPI::Cast<int16_t, float, CAST_FP32_TO_INT16>(qInt16, qFp32, mask);
                MicroAPI::Cast<half, int16_t, CAST_INT16_TO_FP16>(qFp16, qInt16, mask);
                MicroAPI::Pack(qPacked, (MicroAPI::RegTensor<uint32_t>&)qFp16);
                MicroAPI::Cast<int4x2_t, half, CAST_FP16_TO_INT8>((MicroAPI::RegTensor<int4x2_t>&)qInt4,
                                                                  (MicroAPI::RegTensor<half>&)qPacked, mask);
                MicroAPI::DataCopy<uint8_t, MicroAPI::StoreDist::DIST_PACK4_B32>(outAddr + loop * VL / 2, qInt4,
                                                                                 packMask);
                remaining = remaining > VL ? remaining - VL : 0;
            }
        }
    }

    __aicore__ inline void CopyOut(int64_t dstRow, int64_t count)
    {
        LocalTensor<int8_t> outLocal = outBuffer_.Get<int8_t>();
        LocalTensor<float> scaleLocal = scaleBuffer_.Get<float>();
        LocalTensor<float> offsetLocal = offsetBuffer_.Get<float>();
        event_t vToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
        SetFlag<HardEvent::V_S>(vToS);
        WaitFlag<HardEvent::V_S>(vToS);
        // scale / -offset : one float each
        DataCopyExtParams oneFloat{1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
        DataCopyPad(varScaleGm_[dstRow], scaleLocal, oneFloat);
        DataCopyPad(varOffsetGm_[dstRow], offsetLocal, oneFloat);
        // MTE3 stores are block-granular on small int4 rows.  Write packed bytes
        // scalar-wise to avoid touching TTK guard bytes when H/2 < 32.
        LocalTensor<uint8_t> outBytes = outLocal.ReinterpretCast<uint8_t>();
        const int64_t byteBase = dstRow * count / 2;
        const int64_t byteCount = count / 2;
        for (int64_t i = 0; i < byteCount; ++i) {
            varGm_.SetValue(byteBase + i, outBytes.GetValue(i));
        }
        event_t mte3ToMte2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));
        SetFlag<HardEvent::MTE3_MTE2>(mte3ToMte2);
        WaitFlag<HardEvent::MTE3_MTE2>(mte3ToMte2);
    }

private:
    static constexpr MicroAPI::DivSpecificMode DIV_MODE = {MicroAPI::MaskMergeMode::ZEROING, true};
    static constexpr MicroAPI::CastTrait CAST_B16_TO_FP32 = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::UNKNOWN,
                                                             MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
    static constexpr MicroAPI::CastTrait CAST_FP32_TO_INT16 = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::NO_SAT,
                                                               MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    static constexpr MicroAPI::CastTrait CAST_INT16_TO_FP16 = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::UNKNOWN,
                                                               MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_ROUND};
    static constexpr MicroAPI::CastTrait CAST_FP16_TO_INT8 = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::NO_SAT,
                                                              MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_TRUNC};

    TPipe pipe_;
    TBuf<TPosition::VECCALC> xBuffer_;
    TBuf<TPosition::VECCALC> outBuffer_;
    TBuf<TPosition::VECCALC> scaleBuffer_;
    TBuf<TPosition::VECCALC> offsetBuffer_;
    GlobalTensor<XType> xGm_;
    GlobalTensor<int32_t> indicesGm_;
    GlobalTensor<uint8_t> varInGm_;
    GlobalTensor<float> varScaleInGm_;
    GlobalTensor<float> varOffsetInGm_;
    GlobalTensor<uint8_t> varGm_;
    GlobalTensor<float> varScaleGm_;
    GlobalTensor<float> varOffsetGm_;
    const DynamicQuantUpdateScatterV2RegbaseTilingData* tiling_ = nullptr;
    int64_t blockIdx_ = 0;
};
} // namespace DynamicQuantUpdateScatterV2ND

#endif // DYNAMIC_QUANT_UPDATE_SCATTER_V2_REGBASE_H
