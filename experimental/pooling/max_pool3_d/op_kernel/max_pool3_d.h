/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MAX_POOL3_D_H_
#define MAX_POOL3_D_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "max_pool3_d_tiling_data.h"
#include "../inc/platform.h"

namespace MaxPool3DExp {

using namespace AscendC;

constexpr uint32_t FORMAT_NDHWC_VALUE = 0;
constexpr uint32_t FORMAT_NCDHW_VALUE = 1;
constexpr uint32_t OUTPUT_LAYOUT_NDC1HWC0_VALUE = 1;
constexpr uint32_t OUTPUT_TILE_NUM = 256;
constexpr uint32_t BUFFER_NUM = 2;
constexpr uint32_t UB_BLOCK_BYTES = platform::GetUbBlockSize();

template <typename T>
class MaxPool3DKernel {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const MaxPool3DTilingData* tiling)
    {
        tiling_ = tiling;
        xGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ T*>(x), tiling_->n * tiling_->inD * tiling_->inH * tiling_->inW * tiling_->c);
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y), tiling_->totalOut);
        constexpr uint32_t outBytes =
            (OUTPUT_TILE_NUM * sizeof(T) + UB_BLOCK_BYTES - 1U) / UB_BLOCK_BYTES * UB_BLOCK_BYTES;
        pipe_.InitBuffer(xInQue_, BUFFER_NUM, outBytes);
        pipe_.InitBuffer(calcBuf_, outBytes);
        pipe_.InitBuffer(tmpBuf_, outBytes);
        pipe_.InitBuffer(maskBuf_, outBytes);
        pipe_.InitBuffer(yOutQue_, BUFFER_NUM, outBytes);
    }

    __aicore__ inline void Process()
    {
        if (tiling_->outputLayout == OUTPUT_LAYOUT_NDC1HWC0_VALUE) {
            ProcessNdc1hwc0();
            return;
        }
        if constexpr (AscendC::Std::is_same<T, bfloat16_t>::value) {
            if (CanUseNdhwcBf16SmallCVectorPath()) {
                ProcessNdhwcBf16SmallCVector();
                return;
            }
        }
        if constexpr (!AscendC::Std::is_same<T, bfloat16_t>::value) {
            if (CanUseNdhwcFloatC3NoPad2x2x2DirectPath()) {
                ProcessNdhwcFloatC3NoPad2x2x2Direct();
                return;
            }
            if (CanUseNdhwcHalfC8Stride2ScalarRowPath()) {
                ProcessNdhwcHalfC8Stride2ScalarRow();
                return;
            }
            if (CanUseNdhwcVectorPath()) {
                ProcessNdhwcVector();
                return;
            }
        }
        if constexpr (AscendC::Std::is_same<T, float>::value) {
            if (CanUseNcdhwFloatStride1RowReusePath()) {
                ProcessNcdhwFloatStride1RowReuse();
                return;
            }
        }
        if (CanUseNcdhwScalar2x2x2Path()) {
            ProcessNcdhwScalar2x2x2();
            return;
        }
        if (CanUseNdhwcScalar2x2x2Path()) {
            ProcessNdhwcScalar2x2x2();
            return;
        }
        ProcessGeneric();
    }

private:
    __aicore__ inline bool CanUseNdhwcVectorPath() const
    {
        if (tiling_->dataFormat != FORMAT_NDHWC_VALUE) {
            return false;
        }
        if (tiling_->c >= static_cast<int64_t>(VectorAlignNum())) {
            return true;
        }
        return false;
    }

    __aicore__ inline uint32_t VectorAlignNum() const
    {
        return static_cast<uint32_t>(UB_BLOCK_BYTES / sizeof(T));
    }

    __aicore__ inline uint64_t CoreStartOffset() const
    {
        const uint64_t blockIdx = static_cast<uint64_t>(GetBlockIdx());
        return tiling_->normalCoreOut * blockIdx;
    }

    __aicore__ inline uint64_t CoreElementCount(uint64_t outOffset) const
    {
        if (outOffset >= tiling_->totalOut) {
            return 0;
        }

        uint64_t outCount = tiling_->normalCoreOut;
        if (outOffset + outCount > tiling_->totalOut) {
            outCount = tiling_->totalOut - outOffset;
        }
        return outCount;
    }

    __aicore__ inline void ProcessGenericRange(uint64_t outOffset, uint64_t outCount)
    {
        uint64_t processed = 0;
        while (processed < outCount) {
            const uint64_t remain = outCount - processed;
            constexpr uint32_t c3TileCount = OUTPUT_TILE_NUM / 3U * 3U;
            const uint32_t curCount = remain > c3TileCount ? c3TileCount : static_cast<uint32_t>(remain);
            LocalTensor<T> yLocal = yOutQue_.AllocTensor<T>();
            for (uint32_t i = 0; i < curCount; ++i) {
                yLocal.SetValue(i, ComputeValue(outOffset + processed + i));
            }
            yOutQue_.EnQue(yLocal);

            LocalTensor<T> yOut = yOutQue_.DeQue<T>();
            DataCopyExtParams copyParams{1, static_cast<uint32_t>(curCount * sizeof(T)), 0, 0, 0};
            DataCopyPad(yGm_[outOffset + processed], yOut, copyParams);
            yOutQue_.FreeTensor(yOut);
            processed += curCount;
        }
    }

    __aicore__ inline void ProcessGeneric()
    {
        const uint64_t outOffset = CoreStartOffset();
        ProcessGenericRange(outOffset, CoreElementCount(outOffset));
    }

    __aicore__ inline T ZeroValue() const
    {
        if constexpr (AscendC::Std::is_same<T, bfloat16_t>::value) {
            constexpr uint16_t zeroBits = 0U;
            return *reinterpret_cast<const bfloat16_t*>(&zeroBits);
        } else if constexpr (AscendC::Std::is_same<T, half>::value) {
            constexpr uint16_t zeroBits = 0U;
            return *reinterpret_cast<const half*>(&zeroBits);
        } else {
            return 0.0F;
        }
    }

    __aicore__ inline T ComputeNdc1hwc0OutputValue(uint64_t linear)
    {
        const uint64_t compactOut = static_cast<uint64_t>(tiling_->n) * static_cast<uint64_t>(tiling_->outD) *
            static_cast<uint64_t>(tiling_->outH) * static_cast<uint64_t>(tiling_->outW) *
            static_cast<uint64_t>(tiling_->c);
        if (linear >= compactOut) {
            return ZeroValue();
        }
        return ComputeValue(linear);
    }

    __aicore__ inline void ProcessNdc1hwc0()
    {
        const uint64_t outOffset = CoreStartOffset();
        const uint64_t outCount = CoreElementCount(outOffset);
        uint64_t processed = 0;
        while (processed < outCount) {
            const uint64_t remain = outCount - processed;
            const uint32_t curCount = remain > OUTPUT_TILE_NUM ? OUTPUT_TILE_NUM : static_cast<uint32_t>(remain);
            LocalTensor<T> yLocal = yOutQue_.AllocTensor<T>();
            for (uint32_t i = 0; i < curCount; ++i) {
                yLocal.SetValue(i, ComputeNdc1hwc0OutputValue(outOffset + processed + i));
            }
            yOutQue_.EnQue(yLocal);

            LocalTensor<T> yOut = yOutQue_.DeQue<T>();
            DataCopyExtParams copyParams{1, static_cast<uint32_t>(curCount * sizeof(T)), 0, 0, 0};
            DataCopyPad(yGm_[outOffset + processed], yOut, copyParams);
            yOutQue_.FreeTensor(yOut);
            processed += curCount;
        }
    }

    __aicore__ inline void DecodeNdhwcRow(
        uint64_t row, int64_t& nIdx, int64_t& od, int64_t& oh, int64_t& ow) const
    {
        ow = static_cast<int64_t>(row % tiling_->outW);
        row /= tiling_->outW;
        oh = static_cast<int64_t>(row % tiling_->outH);
        row /= tiling_->outH;
        od = static_cast<int64_t>(row % tiling_->outD);
        nIdx = static_cast<int64_t>(row / tiling_->outD);
    }

    __aicore__ inline void CopyInVector(uint64_t inputOffset, uint32_t count)
    {
        LocalTensor<T> xLocal = xInQue_.AllocTensor<T>();
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        DataCopyPad(xLocal, xGm_[inputOffset], copyParams, padParams);
        xInQue_.EnQue(xLocal);
    }

    __aicore__ inline void CopyInVectorPad(uint64_t inputOffset, uint32_t validCount, uint32_t alignedCount)
    {
        LocalTensor<T> xLocal = xInQue_.AllocTensor<T>();
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(validCount * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padParams{
            true, 0, static_cast<uint8_t>(alignedCount - validCount), NegInfValue()};
        DataCopyPad(xLocal, xGm_[inputOffset], copyParams, padParams);
        xInQue_.EnQue(xLocal);
    }

    __aicore__ inline void CopyInVectorWBlocksPad(
        uint64_t inputOffset, uint32_t blockCount, uint32_t validCount, uint32_t alignedCount)
    {
        LocalTensor<T> xLocal = xInQue_.AllocTensor<T>();
        DataCopyExtParams copyParams{
            static_cast<uint16_t>(blockCount), static_cast<uint32_t>(validCount * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padParams{
            true, 0, static_cast<uint8_t>(alignedCount - validCount), NegInfValue()};
        DataCopyPad(xLocal, xGm_[inputOffset], copyParams, padParams);
        xInQue_.EnQue(xLocal);
    }

    __aicore__ inline void CopyOutVector(uint64_t outputOffset, LocalTensor<T> yLocal, uint32_t count)
    {
        event_t eventIdVtoMTE3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(eventIdVtoMTE3);
        WaitFlag<HardEvent::V_MTE3>(eventIdVtoMTE3);
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
        DataCopyPad(yGm_[outputOffset], yLocal, copyParams);
        event_t eventIdMTE3toV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
        SetFlag<HardEvent::MTE3_V>(eventIdMTE3toV);
        WaitFlag<HardEvent::MTE3_V>(eventIdMTE3toV);
    }

    __aicore__ inline void CopyOutVectorPlain(uint64_t outputOffset, LocalTensor<T> yLocal, uint32_t count)
    {
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
        DataCopyPad(yGm_[outputOffset], yLocal, copyParams);
    }

    __aicore__ inline void CopyOutSmallCWPair(
        uint64_t outputOffset, LocalTensor<T> yLocal, uint32_t validCount, uint32_t alignedCount)
    {
        event_t eventIdVtoMTE3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(eventIdVtoMTE3);
        WaitFlag<HardEvent::V_MTE3>(eventIdVtoMTE3);
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(validCount * sizeof(T)), 0, 0, 0};
        DataCopyPad(yGm_[outputOffset], yLocal, copyParams);
        DataCopyPad(yGm_[outputOffset + validCount], yLocal[alignedCount], copyParams);
        event_t eventIdMTE3toV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
        SetFlag<HardEvent::MTE3_V>(eventIdMTE3toV);
        WaitFlag<HardEvent::MTE3_V>(eventIdMTE3toV);
    }

    __aicore__ inline void CopyOutSmallCWRow(
        uint64_t outputOffset, LocalTensor<T> yLocal, uint32_t validCount, uint32_t alignedCount, uint32_t countW)
    {
        event_t eventIdVtoMTE3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(eventIdVtoMTE3);
        WaitFlag<HardEvent::V_MTE3>(eventIdVtoMTE3);
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(validCount * sizeof(T)), 0, 0, 0};
        for (uint32_t i = 0; i < countW; ++i) {
            DataCopyPad(
                yGm_[outputOffset + static_cast<uint64_t>(i) * validCount],
                yLocal[static_cast<uint64_t>(i) * alignedCount],
                copyParams);
        }
        event_t eventIdMTE3toV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
        SetFlag<HardEvent::MTE3_V>(eventIdMTE3toV);
        WaitFlag<HardEvent::MTE3_V>(eventIdMTE3toV);
    }

    template <typename U>
    __aicore__ inline void CopyLocalTensor(LocalTensor<U> dstLocal, LocalTensor<U> srcLocal, uint32_t count)
    {
        Max(dstLocal, srcLocal, srcLocal, count);
    }

    __aicore__ inline bool IsOutOfRange(int64_t index, int64_t limit) const
    {
        if (index < 0) {
            return true;
        }
        return index >= limit;
    }

    __aicore__ inline bool CanUseNdhwcNoPad2x2x2Path() const
    {
        return tiling_->kD == 2 && tiling_->kH == 2 && tiling_->kW == 2 &&
            tiling_->padFront == 0 && tiling_->padTop == 0 && tiling_->padLeft == 0 &&
            tiling_->dilationD == 1 && tiling_->dilationH == 1 && tiling_->dilationW == 1;
    }

    __aicore__ inline bool CanUseNdhwcScalar2x2x2Path() const
    {
        if (tiling_->dataFormat != FORMAT_NDHWC_VALUE) {
            return false;
        }
        if (tiling_->kD != 2 || tiling_->kH != 2 || tiling_->kW != 2) {
            return false;
        }
        if (tiling_->c >= static_cast<int64_t>(VectorAlignNum())) {
            return false;
        }
        return true;
    }

    __aicore__ inline bool HasComplete2x2x2Windows() const
    {
        return (tiling_->outD - 1) * tiling_->sD + 1 < tiling_->inD &&
            (tiling_->outH - 1) * tiling_->sH + 1 < tiling_->inH &&
            (tiling_->outW - 1) * tiling_->sW + 1 < tiling_->inW;
    }

    __aicore__ inline bool CanUseNcdhwScalar2x2x2Path() const
    {
        return tiling_->dataFormat == FORMAT_NCDHW_VALUE &&
            tiling_->kD == 2 && tiling_->kH == 2 && tiling_->kW == 2 &&
            tiling_->padFront == 0 && tiling_->padTop == 0 && tiling_->padLeft == 0 &&
            tiling_->dilationD == 1 && tiling_->dilationH == 1 && tiling_->dilationW == 1 &&
            HasComplete2x2x2Windows();
    }

    __aicore__ inline bool CanUseNcdhwFloatStride1RowReusePath() const
    {
        if constexpr (!AscendC::Std::is_same<T, float>::value) {
            return false;
        } else {
            if (!CanUseNcdhwScalar2x2x2Path() || tiling_->sW != 1 || tiling_->outW <= 0 ||
                tiling_->outW > static_cast<int64_t>(OUTPUT_TILE_NUM)) {
                return false;
            }
            const uint64_t outW = static_cast<uint64_t>(tiling_->outW);
            return outW != 0 && tiling_->normalCoreOut >= outW && tiling_->normalCoreOut % outW == 0;
        }
    }

    __aicore__ inline bool CanUseNdhwcSmallCWStride1PairPath() const
    {
        return CanUseNdhwcNoPad2x2x2Path() && tiling_->sW == 1 &&
            tiling_->c > 1 && tiling_->c < static_cast<int64_t>(VectorAlignNum());
    }

    __aicore__ inline bool CanUseNdhwcBf16SmallCVectorPath() const
    {
        if constexpr (!AscendC::Std::is_same<T, bfloat16_t>::value) {
            return false;
        }
        return tiling_->dataFormat == FORMAT_NDHWC_VALUE &&
            tiling_->c > 1 && tiling_->c < static_cast<int64_t>(VectorAlignNum()) &&
            tiling_->sW == 1 && CanUseNdhwcNoPad2x2x2Path() && HasComplete2x2x2Windows();
    }

    __aicore__ inline bool CanUseNdhwcHalfC8Stride2ScalarRowPath() const
    {
        if constexpr (!AscendC::Std::is_same<T, half>::value) {
            return false;
        }
        return tiling_->dataFormat == FORMAT_NDHWC_VALUE && tiling_->c == 8 &&
            tiling_->sD == 2 && tiling_->sH == 2 && tiling_->sW == 2 &&
            CanUseNdhwcNoPad2x2x2Path() && HasComplete2x2x2Windows();
    }

    __aicore__ inline bool CanUseNdhwcFloatC3NoPad2x2x2DirectPath() const
    {
        if constexpr (!AscendC::Std::is_same<T, float>::value) {
            return false;
        }
        return tiling_->dataFormat == FORMAT_NDHWC_VALUE && tiling_->c == 3 &&
            tiling_->sW == 1 && CanUseNdhwcNoPad2x2x2Path() && HasComplete2x2x2Windows();
    }

    __aicore__ inline void UpdateMaxValueLoaded(T curValue, T& maxValue, float& maxValueFp32)
    {
        const float cur = ValueToFloat(curValue);
        if (cur > maxValueFp32 || IsNan(cur)) {
            maxValue = curValue;
            maxValueFp32 = cur;
        }
    }

    __aicore__ inline void UpdateMaxValueByOffset(uint64_t inputOffset, T& maxValue, float& maxValueFp32)
    {
        UpdateMaxValueLoaded(xGm_.GetValue(inputOffset), maxValue, maxValueFp32);
    }

    __aicore__ inline void UpdateFloatMaxFast(float value, float& maxValue)
    {
        if (value > maxValue) {
            maxValue = value;
        }
    }

    __aicore__ inline float LoadNcdhwFloat2x2Column(uint64_t base, uint64_t hStride, uint64_t dStride,
        uint32_t wOffset)
    {
        const uint64_t offset = base + static_cast<uint64_t>(wOffset);
        float value = xGm_.GetValue(offset);
        UpdateFloatMaxFast(xGm_.GetValue(offset + hStride), value);
        UpdateFloatMaxFast(xGm_.GetValue(offset + dStride), value);
        UpdateFloatMaxFast(xGm_.GetValue(offset + dStride + hStride), value);
        return value;
    }

    __aicore__ inline void LoadNdhwcFloatC3Column(
        uint64_t base, uint64_t hStride, uint64_t dStride, float& out0, float& out1, float& out2)
    {
        out0 = xGm_.GetValue(base);
        out1 = xGm_.GetValue(base + 1U);
        out2 = xGm_.GetValue(base + 2U);
        UpdateFloatMaxFast(xGm_.GetValue(base + hStride), out0);
        UpdateFloatMaxFast(xGm_.GetValue(base + hStride + 1U), out1);
        UpdateFloatMaxFast(xGm_.GetValue(base + hStride + 2U), out2);
        UpdateFloatMaxFast(xGm_.GetValue(base + dStride), out0);
        UpdateFloatMaxFast(xGm_.GetValue(base + dStride + 1U), out1);
        UpdateFloatMaxFast(xGm_.GetValue(base + dStride + 2U), out2);
        UpdateFloatMaxFast(xGm_.GetValue(base + dStride + hStride), out0);
        UpdateFloatMaxFast(xGm_.GetValue(base + dStride + hStride + 1U), out1);
        UpdateFloatMaxFast(xGm_.GetValue(base + dStride + hStride + 2U), out2);
    }

    __aicore__ inline void ComputeNdhwcFloatC3NoPad2x2x2Row(
        uint64_t base, uint32_t countW, LocalTensor<T> yLocal, uint32_t offset)
    {
        const uint64_t hStride = static_cast<uint64_t>(tiling_->inW) * 3U;
        const uint64_t dStride = static_cast<uint64_t>(tiling_->inH) * hStride;
        float left0 = 0.0F;
        float left1 = 0.0F;
        float left2 = 0.0F;
        LoadNdhwcFloatC3Column(base, hStride, dStride, left0, left1, left2);
        for (uint32_t ow = 0; ow < countW; ++ow) {
            float right0 = 0.0F;
            float right1 = 0.0F;
            float right2 = 0.0F;
            LoadNdhwcFloatC3Column(base + static_cast<uint64_t>(ow + 1U) * 3U, hStride, dStride,
                right0, right1, right2);
            float out0 = left0;
            float out1 = left1;
            float out2 = left2;
            UpdateFloatMaxFast(right0, out0);
            UpdateFloatMaxFast(right1, out1);
            UpdateFloatMaxFast(right2, out2);
            const uint32_t outOffset = offset + ow * 3U;
            yLocal.SetValue(outOffset, out0);
            yLocal.SetValue(outOffset + 1U, out1);
            yLocal.SetValue(outOffset + 2U, out2);
            left0 = right0;
            left1 = right1;
            left2 = right2;
        }
    }

    __aicore__ inline void ProcessNdhwcFloatC3NoPad2x2x2Direct()
    {
        const uint64_t outOffset = CoreStartOffset();
        const uint64_t outCount = CoreElementCount(outOffset);
        uint64_t processed = 0;
        while (processed < outCount) {
            const uint64_t remain = outCount - processed;
            constexpr uint32_t c3TileCount = OUTPUT_TILE_NUM / 3U * 3U;
            uint32_t curCount = remain > c3TileCount ? c3TileCount : static_cast<uint32_t>(remain);
            const uint32_t rowElements = static_cast<uint32_t>(tiling_->outW) * 3U;
            if (rowElements != 0U && rowElements <= c3TileCount && curCount > rowElements) {
                curCount = curCount / rowElements * rowElements;
            }
            LocalTensor<T> yLocal = calcBuf_.Get<T>();
            uint32_t offset = 0;
            while (offset < curCount) {
                const uint64_t row = (outOffset + processed + offset) / 3U;
                int64_t nIdx = 0;
                int64_t od = 0;
                int64_t oh = 0;
                int64_t ow = 0;
                DecodeNdhwcRow(row, nIdx, od, oh, ow);
                const uint64_t base = InputOffset(nIdx, od * tiling_->sD, oh * tiling_->sH, ow, 0);
                uint32_t countW = static_cast<uint32_t>(tiling_->outW - ow);
                const uint32_t remainW = (curCount - offset) / 3U;
                if (countW > remainW) {
                    countW = remainW;
                }
                ComputeNdhwcFloatC3NoPad2x2x2Row(base, countW, yLocal, offset);
                offset += countW * 3U;
            }
            CopyOutVectorPlain(outOffset + processed, yLocal, curCount);
            processed += curCount;
        }
    }

    __aicore__ inline T ComputeNdhwcNoPad2x2x2ScalarValue(
        int64_t nIdx, int64_t id, int64_t ih, int64_t iw, int64_t cIdx)
    {
        const uint64_t base = InputOffset(nIdx, id, ih, iw, cIdx);
        const uint64_t wStride = static_cast<uint64_t>(tiling_->c);
        const uint64_t hStride = static_cast<uint64_t>(tiling_->inW) * wStride;
        const uint64_t dStride = static_cast<uint64_t>(tiling_->inH) * hStride;

        T maxValue = xGm_.GetValue(base);
        float maxValueFp32 = ValueToFloat(maxValue);
        UpdateMaxValueByOffset(base + wStride, maxValue, maxValueFp32);
        UpdateMaxValueByOffset(base + hStride, maxValue, maxValueFp32);
        UpdateMaxValueByOffset(base + hStride + wStride, maxValue, maxValueFp32);
        UpdateMaxValueByOffset(base + dStride, maxValue, maxValueFp32);
        UpdateMaxValueByOffset(base + dStride + wStride, maxValue, maxValueFp32);
        UpdateMaxValueByOffset(base + dStride + hStride, maxValue, maxValueFp32);
        UpdateMaxValueByOffset(base + dStride + hStride + wStride, maxValue, maxValueFp32);
        return maxValue;
    }

    __aicore__ inline T ComputeNdhwcNoPad2x2x2ScalarValueByBase(
        uint64_t base, uint64_t wStride, uint64_t hStride, uint64_t dStride)
    {
        T maxValue = xGm_.GetValue(base);
        float maxValueFp32 = ValueToFloat(maxValue);
        UpdateMaxValueByOffset(base + wStride, maxValue, maxValueFp32);
        UpdateMaxValueByOffset(base + hStride, maxValue, maxValueFp32);
        UpdateMaxValueByOffset(base + hStride + wStride, maxValue, maxValueFp32);
        UpdateMaxValueByOffset(base + dStride, maxValue, maxValueFp32);
        UpdateMaxValueByOffset(base + dStride + wStride, maxValue, maxValueFp32);
        UpdateMaxValueByOffset(base + dStride + hStride, maxValue, maxValueFp32);
        UpdateMaxValueByOffset(base + dStride + hStride + wStride, maxValue, maxValueFp32);
        return maxValue;
    }

    __aicore__ inline void ProcessNdhwcHalfC8Stride2ScalarRow()
    {
        constexpr uint32_t c8 = 8U;
        const uint64_t outOffset = CoreStartOffset();
        const uint64_t outCount = CoreElementCount(outOffset);
        const uint64_t wStride = c8;
        const uint64_t hStride = static_cast<uint64_t>(tiling_->inW) * wStride;
        const uint64_t dStride = static_cast<uint64_t>(tiling_->inH) * hStride;
        uint64_t processed = 0;
        while (processed < outCount) {
            const uint64_t remain = outCount - processed;
            uint32_t curCount = remain > OUTPUT_TILE_NUM ? OUTPUT_TILE_NUM : static_cast<uint32_t>(remain);
            curCount = curCount / c8 * c8;
            if (curCount == 0U) {
                ProcessGenericRange(outOffset + processed, remain);
                return;
            }

            LocalTensor<T> yLocal = yOutQue_.AllocTensor<T>();
            uint32_t offset = 0;
            while (offset < curCount) {
                const uint64_t outLinear = outOffset + processed + offset;
                const uint64_t row = outLinear / c8;
                int64_t nIdx = 0;
                int64_t od = 0;
                int64_t oh = 0;
                int64_t ow = 0;
                DecodeNdhwcRow(row, nIdx, od, oh, ow);
                const uint64_t base = InputOffset(nIdx, od * tiling_->sD, oh * tiling_->sH, ow * tiling_->sW, 0);
                if (ow + 1 < tiling_->outW && offset + 2U * c8 <= curCount &&
                    (ow * tiling_->sW + tiling_->sW + 1) < tiling_->inW) {
                    for (uint32_t i = 0; i < c8; ++i) {
                        yLocal.SetValue(offset + i,
                            ComputeNdhwcNoPad2x2x2ScalarValueByBase(base + i, wStride, hStride, dStride));
                        yLocal.SetValue(offset + c8 + i,
                            ComputeNdhwcNoPad2x2x2ScalarValueByBase(
                                base + static_cast<uint64_t>(tiling_->sW) * wStride + i,
                                wStride, hStride, dStride));
                    }
                    offset += 2U * c8;
                    continue;
                }
                for (uint32_t i = 0; i < c8; ++i) {
                    yLocal.SetValue(offset + i,
                        ComputeNdhwcNoPad2x2x2ScalarValueByBase(base + i, wStride, hStride, dStride));
                }
                offset += c8;
            }
            yOutQue_.EnQue(yLocal);

            LocalTensor<T> yOut = yOutQue_.DeQue<T>();
            DataCopyExtParams copyParams{1, static_cast<uint32_t>(curCount * sizeof(T)), 0, 0, 0};
            DataCopyPad(yGm_[outOffset + processed], yOut, copyParams);
            yOutQue_.FreeTensor(yOut);
            processed += curCount;
        }
    }

    __aicore__ inline void ComputeNdhwcNoPad2x2x2ScalarPairByBase(uint64_t base, T& out0, T& out1)
    {
        const uint64_t wStride = static_cast<uint64_t>(tiling_->c);
        const uint64_t hStride = static_cast<uint64_t>(tiling_->inW) * wStride;
        const uint64_t dStride = static_cast<uint64_t>(tiling_->inH) * hStride;

        const T leftValue = xGm_.GetValue(base);
        const T midValue = xGm_.GetValue(base + wStride);
        const T rightValue = xGm_.GetValue(base + 2U * wStride);
        out0 = leftValue;
        float out0Fp32 = ValueToFloat(out0);
        UpdateMaxValueLoaded(midValue, out0, out0Fp32);
        out1 = midValue;
        float out1Fp32 = ValueToFloat(out1);
        UpdateMaxValueLoaded(rightValue, out1, out1Fp32);

        UpdateNdhwcPairPlane(base + hStride, wStride, out0, out0Fp32, out1, out1Fp32);
        UpdateNdhwcPairPlane(base + dStride, wStride, out0, out0Fp32, out1, out1Fp32);
        UpdateNdhwcPairPlane(base + dStride + hStride, wStride, out0, out0Fp32, out1, out1Fp32);
    }

    __aicore__ inline void UpdateNdhwcPairPlane(
        uint64_t base, uint64_t wStride, T& out0, float& out0Fp32, T& out1, float& out1Fp32)
    {
        const T leftValue = xGm_.GetValue(base);
        const T midValue = xGm_.GetValue(base + wStride);
        const T rightValue = xGm_.GetValue(base + 2U * wStride);
        UpdateMaxValueLoaded(leftValue, out0, out0Fp32);
        UpdateMaxValueLoaded(midValue, out0, out0Fp32);
        UpdateMaxValueLoaded(midValue, out1, out1Fp32);
        UpdateMaxValueLoaded(rightValue, out1, out1Fp32);
    }

    __aicore__ inline T ComputeNcdhwNoPad2x2x2ScalarValue(
        int64_t nIdx, int64_t od, int64_t oh, int64_t ow, int64_t cIdx)
    {
        const int64_t id = od * tiling_->sD;
        const int64_t ih = oh * tiling_->sH;
        const int64_t iw = ow * tiling_->sW;
        const uint64_t base = InputOffset(nIdx, id, ih, iw, cIdx);
        const uint64_t wStride = 1U;
        const uint64_t hStride = static_cast<uint64_t>(tiling_->inW);
        const uint64_t dStride = static_cast<uint64_t>(tiling_->inH) * hStride;

        T maxValue = xGm_.GetValue(base);
        float maxValueFp32 = ValueToFloat(maxValue);
        UpdateMaxValueByOffset(base + wStride, maxValue, maxValueFp32);
        UpdateMaxValueByOffset(base + hStride, maxValue, maxValueFp32);
        UpdateMaxValueByOffset(base + hStride + wStride, maxValue, maxValueFp32);
        UpdateMaxValueByOffset(base + dStride, maxValue, maxValueFp32);
        UpdateMaxValueByOffset(base + dStride + wStride, maxValue, maxValueFp32);
        UpdateMaxValueByOffset(base + dStride + hStride, maxValue, maxValueFp32);
        UpdateMaxValueByOffset(base + dStride + hStride + wStride, maxValue, maxValueFp32);
        return maxValue;
    }

    __aicore__ inline T ComputeNdhwcScalar2x2x2Value(
        int64_t nIdx, int64_t od, int64_t oh, int64_t ow, int64_t cIdx)
    {
        const int64_t d0 = od * tiling_->sD - tiling_->padFront;
        const int64_t h0 = oh * tiling_->sH - tiling_->padTop;
        const int64_t w0 = ow * tiling_->sW - tiling_->padLeft;
        const int64_t d1 = d0 + tiling_->dilationD;
        const int64_t h1 = h0 + tiling_->dilationH;
        const int64_t w1 = w0 + tiling_->dilationW;
        T maxValue = NegInfValue();
        float maxValueFp32 = ValueToFloat(maxValue);
        const bool d0Valid = !IsOutOfRange(d0, tiling_->inD);
        const bool d1Valid = !IsOutOfRange(d1, tiling_->inD);
        const bool h0Valid = !IsOutOfRange(h0, tiling_->inH);
        const bool h1Valid = !IsOutOfRange(h1, tiling_->inH);
        const bool w0Valid = !IsOutOfRange(w0, tiling_->inW);
        const bool w1Valid = !IsOutOfRange(w1, tiling_->inW);
        const uint64_t wStride = static_cast<uint64_t>(tiling_->c);
        const uint64_t hStride = static_cast<uint64_t>(tiling_->inW) * wStride;
        const uint64_t dStride = static_cast<uint64_t>(tiling_->inH) * hStride;
        const uint64_t nBase = static_cast<uint64_t>(nIdx) * static_cast<uint64_t>(tiling_->inD) * dStride +
            static_cast<uint64_t>(cIdx);

        if (d0Valid) {
            const uint64_t dBase = nBase + static_cast<uint64_t>(d0) * dStride;
            if (h0Valid) {
                const uint64_t hBase = dBase + static_cast<uint64_t>(h0) * hStride;
                if (w0Valid) {
                    UpdateMaxValueByOffset(hBase + static_cast<uint64_t>(w0) * wStride, maxValue, maxValueFp32);
                }
                if (w1Valid) {
                    UpdateMaxValueByOffset(hBase + static_cast<uint64_t>(w1) * wStride, maxValue, maxValueFp32);
                }
            }
            if (h1Valid) {
                const uint64_t hBase = dBase + static_cast<uint64_t>(h1) * hStride;
                if (w0Valid) {
                    UpdateMaxValueByOffset(hBase + static_cast<uint64_t>(w0) * wStride, maxValue, maxValueFp32);
                }
                if (w1Valid) {
                    UpdateMaxValueByOffset(hBase + static_cast<uint64_t>(w1) * wStride, maxValue, maxValueFp32);
                }
            }
        }
        if (d1Valid) {
            const uint64_t dBase = nBase + static_cast<uint64_t>(d1) * dStride;
            if (h0Valid) {
                const uint64_t hBase = dBase + static_cast<uint64_t>(h0) * hStride;
                if (w0Valid) {
                    UpdateMaxValueByOffset(hBase + static_cast<uint64_t>(w0) * wStride, maxValue, maxValueFp32);
                }
                if (w1Valid) {
                    UpdateMaxValueByOffset(hBase + static_cast<uint64_t>(w1) * wStride, maxValue, maxValueFp32);
                }
            }
            if (h1Valid) {
                const uint64_t hBase = dBase + static_cast<uint64_t>(h1) * hStride;
                if (w0Valid) {
                    UpdateMaxValueByOffset(hBase + static_cast<uint64_t>(w0) * wStride, maxValue, maxValueFp32);
                }
                if (w1Valid) {
                    UpdateMaxValueByOffset(hBase + static_cast<uint64_t>(w1) * wStride, maxValue, maxValueFp32);
                }
            }
        }
        return maxValue;
    }

    __aicore__ inline void ProcessNdhwcScalar2x2x2()
    {
        const uint64_t outOffset = CoreStartOffset();
        const uint64_t outCount = CoreElementCount(outOffset);
        uint64_t processed = 0;
        while (processed < outCount) {
            const uint64_t remain = outCount - processed;
            const uint32_t curCount = remain > OUTPUT_TILE_NUM ? OUTPUT_TILE_NUM : static_cast<uint32_t>(remain);
            LocalTensor<T> yLocal = yOutQue_.AllocTensor<T>();
            uint32_t offset = 0;
            while (offset < curCount) {
                const uint64_t outLinear = outOffset + processed + offset;
                const uint64_t row = outLinear / static_cast<uint64_t>(tiling_->c);
                const uint32_t cBase = static_cast<uint32_t>(outLinear - row * static_cast<uint64_t>(tiling_->c));
                uint32_t rowCount = static_cast<uint32_t>(tiling_->c) - cBase;
                const uint32_t remainInTile = curCount - offset;
                if (rowCount > remainInTile) {
                    rowCount = remainInTile;
                }
                int64_t nIdx = 0;
                int64_t od = 0;
                int64_t oh = 0;
                int64_t ow = 0;
                DecodeNdhwcRow(row, nIdx, od, oh, ow);
                const int64_t id = od * tiling_->sD;
                const int64_t ih = oh * tiling_->sH;
                const int64_t iw = ow * tiling_->sW;
                const bool useNoPadFast = CanUseNdhwcNoPad2x2x2Path() &&
                    id + 1 < tiling_->inD && ih + 1 < tiling_->inH && iw + 1 < tiling_->inW;
                const uint32_t cCount = static_cast<uint32_t>(tiling_->c);
                if (useNoPadFast && tiling_->sW == 1 && cBase == 0U && rowCount == cCount &&
                    offset + 2U * cCount <= curCount && ow + 1 < tiling_->outW && iw + 2 < tiling_->inW) {
                    uint64_t base = InputOffset(nIdx, id, ih, iw, 0);
                    for (uint32_t i = 0; i < cCount; ++i) {
                        T out0;
                        T out1;
                        ComputeNdhwcNoPad2x2x2ScalarPairByBase(base + i, out0, out1);
                        yLocal.SetValue(offset + i, out0);
                        yLocal.SetValue(offset + cCount + i, out1);
                    }
                    offset += 2U * cCount;
                    continue;
                }
                if (useNoPadFast && tiling_->sW == 2 && cBase == 0U && rowCount == cCount &&
                    offset + 2U * cCount <= curCount && ow + 1 < tiling_->outW &&
                    iw + tiling_->sW + 1 < tiling_->inW) {
                    const uint64_t base = InputOffset(nIdx, id, ih, iw, 0);
                    const uint64_t wStride = static_cast<uint64_t>(tiling_->c);
                    const uint64_t hStride = static_cast<uint64_t>(tiling_->inW) * wStride;
                    const uint64_t dStride = static_cast<uint64_t>(tiling_->inH) * hStride;
                    for (uint32_t i = 0; i < cCount; ++i) {
                        yLocal.SetValue(offset + i,
                            ComputeNdhwcNoPad2x2x2ScalarValueByBase(base + i, wStride, hStride, dStride));
                        yLocal.SetValue(offset + cCount + i,
                            ComputeNdhwcNoPad2x2x2ScalarValueByBase(
                                base + static_cast<uint64_t>(tiling_->sW) * wStride + i,
                                wStride, hStride, dStride));
                    }
                    offset += 2U * cCount;
                    continue;
                }
                for (uint32_t i = 0; i < rowCount; ++i) {
                    const int64_t cIdx = static_cast<int64_t>(cBase + i);
                    const T outValue = useNoPadFast ?
                        ComputeNdhwcNoPad2x2x2ScalarValue(nIdx, id, ih, iw, cIdx) :
                        ComputeNdhwcScalar2x2x2Value(nIdx, od, oh, ow, cIdx);
                    yLocal.SetValue(offset + i, outValue);
                }
                offset += rowCount;
            }
            yOutQue_.EnQue(yLocal);

            LocalTensor<T> yOut = yOutQue_.DeQue<T>();
            DataCopyExtParams copyParams{1, static_cast<uint32_t>(curCount * sizeof(T)), 0, 0, 0};
            DataCopyPad(yGm_[outOffset + processed], yOut, copyParams);
            yOutQue_.FreeTensor(yOut);
            processed += curCount;
        }
    }

    __aicore__ inline void ProcessNcdhwScalar2x2x2()
    {
        const uint64_t outOffset = CoreStartOffset();
        const uint64_t outCount = CoreElementCount(outOffset);
        uint64_t processed = 0;
        while (processed < outCount) {
            const uint64_t remain = outCount - processed;
            const uint32_t curCount = remain > OUTPUT_TILE_NUM ? OUTPUT_TILE_NUM : static_cast<uint32_t>(remain);
            LocalTensor<T> yLocal = yOutQue_.AllocTensor<T>();
            uint32_t offset = 0;
            while (offset < curCount) {
                const uint64_t outLinear = outOffset + processed + offset;
                uint64_t row = outLinear / static_cast<uint64_t>(tiling_->outW);
                const uint32_t wBase =
                    static_cast<uint32_t>(outLinear - row * static_cast<uint64_t>(tiling_->outW));
                uint32_t rowCount = static_cast<uint32_t>(tiling_->outW) - wBase;
                const uint32_t remainInTile = curCount - offset;
                if (rowCount > remainInTile) {
                    rowCount = remainInTile;
                }

                const int64_t oh = static_cast<int64_t>(row % static_cast<uint64_t>(tiling_->outH));
                row /= static_cast<uint64_t>(tiling_->outH);
                const int64_t od = static_cast<int64_t>(row % static_cast<uint64_t>(tiling_->outD));
                row /= static_cast<uint64_t>(tiling_->outD);
                const int64_t cIdx = static_cast<int64_t>(row % static_cast<uint64_t>(tiling_->c));
                const int64_t nIdx = static_cast<int64_t>(row / static_cast<uint64_t>(tiling_->c));
                const int64_t id = od * tiling_->sD;
                const int64_t ih = oh * tiling_->sH;
                uint64_t base = InputOffset(nIdx, id, ih, static_cast<int64_t>(wBase) * tiling_->sW, cIdx);
                uint32_t i = 0;
                while (i < rowCount) {
                    if (tiling_->sW == 1 && i + 1U < rowCount) {
                        T out0;
                        T out1;
                        ComputeNcdhwNoPad2x2x2ScalarPairByBase(base, out0, out1);
                        yLocal.SetValue(offset + i, out0);
                        yLocal.SetValue(offset + i + 1U, out1);
                        base += 2U;
                        i += 2U;
                        continue;
                    }
                    yLocal.SetValue(offset + i, ComputeNcdhwNoPad2x2x2ScalarValueByBase(base));
                    base += static_cast<uint64_t>(tiling_->sW);
                    ++i;
                }
                offset += rowCount;
            }
            yOutQue_.EnQue(yLocal);

            LocalTensor<T> yOut = yOutQue_.DeQue<T>();
            DataCopyExtParams copyParams{1, static_cast<uint32_t>(curCount * sizeof(T)), 0, 0, 0};
            DataCopyPad(yGm_[outOffset + processed], yOut, copyParams);
            yOutQue_.FreeTensor(yOut);
            processed += curCount;
        }
    }

    __aicore__ inline void ProcessNcdhwFloatStride1RowReuse()
    {
        const uint64_t outOffset = CoreStartOffset();
        const uint64_t outCount = CoreElementCount(outOffset);
        const uint32_t outW = static_cast<uint32_t>(tiling_->outW);
        uint64_t processed = 0;
        while (processed < outCount) {
            const uint64_t remain = outCount - processed;
            uint32_t curCount = remain > OUTPUT_TILE_NUM ? OUTPUT_TILE_NUM : static_cast<uint32_t>(remain);
            if (curCount > outW) {
                curCount = curCount / outW * outW;
            }
            LocalTensor<T> yLocal = yOutQue_.AllocTensor<T>();
            uint32_t offset = 0;
            while (offset < curCount) {
                const uint64_t outLinear = outOffset + processed + offset;
                uint64_t row = outLinear / static_cast<uint64_t>(outW);
                const uint32_t wBase = static_cast<uint32_t>(outLinear - row * static_cast<uint64_t>(outW));
                uint32_t rowCount = outW - wBase;
                const uint32_t remainInTile = curCount - offset;
                if (rowCount > remainInTile) {
                    rowCount = remainInTile;
                }
                if (wBase == 0 && rowCount == outW) {
                    ComputeNcdhwFloatStride1RowReuseByRow(row, yLocal, offset);
                    offset += outW;
                    continue;
                }
                ComputeNcdhwFloatStride1PartialRow(row, wBase, rowCount, yLocal, offset);
                offset += rowCount;
            }
            yOutQue_.EnQue(yLocal);

            LocalTensor<T> yOut = yOutQue_.DeQue<T>();
            DataCopyExtParams copyParams{1, static_cast<uint32_t>(curCount * sizeof(T)), 0, 0, 0};
            DataCopyPad(yGm_[outOffset + processed], yOut, copyParams);
            yOutQue_.FreeTensor(yOut);
            processed += curCount;
        }
    }

    __aicore__ inline void ComputeNcdhwFloatStride1RowReuseByRow(
        uint64_t row, LocalTensor<T> yLocal, uint32_t offset)
    {
        const int64_t oh = static_cast<int64_t>(row % static_cast<uint64_t>(tiling_->outH));
        row /= static_cast<uint64_t>(tiling_->outH);
        const int64_t od = static_cast<int64_t>(row % static_cast<uint64_t>(tiling_->outD));
        row /= static_cast<uint64_t>(tiling_->outD);
        const int64_t cIdx = static_cast<int64_t>(row % static_cast<uint64_t>(tiling_->c));
        const int64_t nIdx = static_cast<int64_t>(row / static_cast<uint64_t>(tiling_->c));
        const uint64_t hStride = static_cast<uint64_t>(tiling_->inW);
        const uint64_t dStride = static_cast<uint64_t>(tiling_->inH) * hStride;
        const uint64_t base = InputOffset(nIdx, od * tiling_->sD, oh * tiling_->sH, 0, cIdx);

        float left = LoadNcdhwFloat2x2Column(base, hStride, dStride, 0);
        for (uint32_t ow = 0; ow < static_cast<uint32_t>(tiling_->outW); ++ow) {
            const float right = LoadNcdhwFloat2x2Column(base, hStride, dStride, ow + 1U);
            float outValue = left;
            UpdateFloatMaxFast(right, outValue);
            yLocal.SetValue(offset + ow, outValue);
            left = right;
        }
    }

    __aicore__ inline void ComputeNcdhwFloatStride1PartialRow(
        uint64_t row, uint32_t wBase, uint32_t rowCount, LocalTensor<T> yLocal, uint32_t offset)
    {
        const int64_t oh = static_cast<int64_t>(row % static_cast<uint64_t>(tiling_->outH));
        row /= static_cast<uint64_t>(tiling_->outH);
        const int64_t od = static_cast<int64_t>(row % static_cast<uint64_t>(tiling_->outD));
        row /= static_cast<uint64_t>(tiling_->outD);
        const int64_t cIdx = static_cast<int64_t>(row % static_cast<uint64_t>(tiling_->c));
        const int64_t nIdx = static_cast<int64_t>(row / static_cast<uint64_t>(tiling_->c));
        uint64_t base = InputOffset(nIdx, od * tiling_->sD, oh * tiling_->sH, static_cast<int64_t>(wBase), cIdx);
        for (uint32_t i = 0; i < rowCount; ++i) {
            yLocal.SetValue(offset + i, ComputeNcdhwNoPad2x2x2ScalarValueByBase(base + i));
        }
    }

    __aicore__ inline T ComputeNcdhwNoPad2x2x2ScalarValueByBase(uint64_t base)
    {
        const uint64_t wStride = 1U;
        const uint64_t hStride = static_cast<uint64_t>(tiling_->inW);
        const uint64_t dStride = static_cast<uint64_t>(tiling_->inH) * hStride;

        T maxValue = xGm_.GetValue(base);
        float maxValueFp32 = ValueToFloat(maxValue);
        UpdateMaxValueByOffset(base + wStride, maxValue, maxValueFp32);
        UpdateMaxValueByOffset(base + hStride, maxValue, maxValueFp32);
        UpdateMaxValueByOffset(base + hStride + wStride, maxValue, maxValueFp32);
        UpdateMaxValueByOffset(base + dStride, maxValue, maxValueFp32);
        UpdateMaxValueByOffset(base + dStride + wStride, maxValue, maxValueFp32);
        UpdateMaxValueByOffset(base + dStride + hStride, maxValue, maxValueFp32);
        UpdateMaxValueByOffset(base + dStride + hStride + wStride, maxValue, maxValueFp32);
        return maxValue;
    }

    __aicore__ inline void ComputeNcdhwNoPad2x2x2ScalarPairByBase(uint64_t base, T& out0, T& out1)
    {
        const uint64_t hStride = static_cast<uint64_t>(tiling_->inW);
        const uint64_t dStride = static_cast<uint64_t>(tiling_->inH) * hStride;

        T leftValue = xGm_.GetValue(base);
        T midValue = xGm_.GetValue(base + 1U);
        T rightValue = xGm_.GetValue(base + 2U);
        out0 = leftValue;
        float out0Fp32 = ValueToFloat(out0);
        UpdateMaxValueLoaded(midValue, out0, out0Fp32);
        out1 = midValue;
        float out1Fp32 = ValueToFloat(out1);
        UpdateMaxValueLoaded(rightValue, out1, out1Fp32);

        UpdateNcdhwPairPlane(base + hStride, out0, out0Fp32, out1, out1Fp32);
        UpdateNcdhwPairPlane(base + dStride, out0, out0Fp32, out1, out1Fp32);
        UpdateNcdhwPairPlane(base + dStride + hStride, out0, out0Fp32, out1, out1Fp32);
    }

    __aicore__ inline void UpdateNcdhwPairPlane(
        uint64_t base, T& out0, float& out0Fp32, T& out1, float& out1Fp32)
    {
        const T leftValue = xGm_.GetValue(base);
        const T midValue = xGm_.GetValue(base + 1U);
        const T rightValue = xGm_.GetValue(base + 2U);
        UpdateMaxValueLoaded(leftValue, out0, out0Fp32);
        UpdateMaxValueLoaded(midValue, out0, out0Fp32);
        UpdateMaxValueLoaded(midValue, out1, out1Fp32);
        UpdateMaxValueLoaded(rightValue, out1, out1Fp32);
    }

    __aicore__ inline void ReduceVectorInput(
        uint64_t inputOffset, uint32_t count, LocalTensor<T> accLocal, LocalTensor<T> tmpLocal,
        bool& hasValue, bool& accInTmp)
    {
        CopyInVector(inputOffset, count);
        LocalTensor<T> xLocal = xInQue_.DeQue<T>();
        if (!hasValue) {
            CopyLocalTensor(accLocal, xLocal, count);
            hasValue = true;
            accInTmp = false;
        } else {
            if (accInTmp) {
                Max(accLocal, tmpLocal, xLocal, count);
            } else {
                Max(tmpLocal, accLocal, xLocal, count);
            }
            accInTmp = !accInTmp;
        }
        PipeBarrier<PIPE_V>();
        xInQue_.FreeTensor(xLocal);
    }

    __aicore__ inline void ReduceVectorInputWStride1Row(uint64_t inputOffset, uint32_t inputCount,
        uint32_t alignedInputCount, uint32_t outputCount, uint32_t cCount, LocalTensor<T> accLocal,
        LocalTensor<T> tmpLocal, bool& hasValue, bool& accInTmp)
    {
        CopyInVectorPad(inputOffset, inputCount, alignedInputCount);
        LocalTensor<T> xLocal = xInQue_.DeQue<T>();
        if (!hasValue) {
            Max(accLocal, xLocal, xLocal[cCount], outputCount);
            hasValue = true;
            accInTmp = false;
        } else {
            if (accInTmp) {
                Max(accLocal, xLocal, xLocal[cCount], outputCount);
                PipeBarrier<PIPE_V>();
                Max(accLocal, tmpLocal, accLocal, outputCount);
                accInTmp = false;
            } else {
                Max(tmpLocal, xLocal, xLocal[cCount], outputCount);
                PipeBarrier<PIPE_V>();
                Max(tmpLocal, accLocal, tmpLocal, outputCount);
                accInTmp = true;
            }
        }
        PipeBarrier<PIPE_V>();
        xInQue_.FreeTensor(xLocal);
    }

    __aicore__ inline void ReduceVectorInputWStride1RowBlocks(uint64_t inputOffset, uint32_t cCount,
        uint32_t alignedCount, uint32_t countW, LocalTensor<T> rowLocal, LocalTensor<T> accLocal,
        LocalTensor<T> tmpLocal, bool& hasValue, bool& accInTmp)
    {
        CopyInVectorWBlocksPad(inputOffset, countW + 1U, cCount, alignedCount);
        LocalTensor<T> xLocal = xInQue_.DeQue<T>();
        for (uint32_t i = 0; i < countW; ++i) {
            const uint32_t outOffset = i * alignedCount;
            Max(rowLocal[outOffset], xLocal[outOffset], xLocal[outOffset + alignedCount], alignedCount);
        }
        PipeBarrier<PIPE_V>();
        const uint32_t rowCount = countW * alignedCount;
        if (!hasValue) {
            CopyLocalTensor(accLocal, rowLocal, rowCount);
            hasValue = true;
            accInTmp = false;
        } else {
            if (accInTmp) {
                Max(accLocal, tmpLocal, rowLocal, rowCount);
            } else {
                Max(tmpLocal, accLocal, rowLocal, rowCount);
            }
            accInTmp = !accInTmp;
        }
        PipeBarrier<PIPE_V>();
        xInQue_.FreeTensor(xLocal);
    }

    __aicore__ inline void ReduceBf16VectorInputPad(uint64_t inputOffset, uint32_t validCount, uint32_t alignedCount,
        LocalTensor<float> accLocal, LocalTensor<float> tmpLocal, bool& hasValue, bool& accInTmp)
    {
        CopyInVectorPad(inputOffset, validCount, alignedCount);
        LocalTensor<T> xLocal = xInQue_.DeQue<T>();
        LocalTensor<float> xFloatLocal = maskBuf_.Get<float>();
        Cast(xFloatLocal, xLocal, RoundMode::CAST_NONE, alignedCount);
        PipeBarrier<PIPE_V>();
        if (!hasValue) {
            CopyLocalTensor(accLocal, xFloatLocal, alignedCount);
            hasValue = true;
            accInTmp = false;
        } else {
            if (accInTmp) {
                Max(accLocal, tmpLocal, xFloatLocal, alignedCount);
            } else {
                Max(tmpLocal, accLocal, xFloatLocal, alignedCount);
            }
            accInTmp = !accInTmp;
        }
        PipeBarrier<PIPE_V>();
        xInQue_.FreeTensor(xLocal);
    }

    __aicore__ inline void ReduceBf16VectorInputWStride1PairBlocks(uint64_t inputOffset, uint32_t validCount,
        uint32_t alignedCount, LocalTensor<float> accLocal, LocalTensor<float> tmpLocal,
        bool& hasValue, bool& accInTmp)
    {
        constexpr uint32_t wBlockCount = 3;
        CopyInVectorWBlocksPad(inputOffset, wBlockCount, validCount, alignedCount);
        LocalTensor<T> xLocal = xInQue_.DeQue<T>();
        LocalTensor<float> xFloatLocal = maskBuf_.Get<float>();
        Cast(xFloatLocal, xLocal, RoundMode::CAST_NONE, alignedCount * wBlockCount);
        PipeBarrier<PIPE_V>();
        Max(xFloatLocal, xFloatLocal, xFloatLocal[alignedCount], alignedCount);
        Max(xFloatLocal[alignedCount], xFloatLocal[alignedCount], xFloatLocal[alignedCount * 2U], alignedCount);
        PipeBarrier<PIPE_V>();
        const uint32_t pairCount = alignedCount * 2U;
        if (!hasValue) {
            CopyLocalTensor(accLocal, xFloatLocal, pairCount);
            hasValue = true;
            accInTmp = false;
        } else {
            if (accInTmp) {
                Max(accLocal, tmpLocal, xFloatLocal, pairCount);
            } else {
                Max(tmpLocal, accLocal, xFloatLocal, pairCount);
            }
            accInTmp = !accInTmp;
        }
        PipeBarrier<PIPE_V>();
        xInQue_.FreeTensor(xLocal);
    }

    __aicore__ inline uint32_t AlignToVector(uint32_t count) const
    {
        const uint32_t alignNum = VectorAlignNum();
        return (count + alignNum - 1U) / alignNum * alignNum;
    }

    __aicore__ inline void ReduceBf16VectorInputWStride1Row(uint64_t inputOffset, uint32_t inputCount,
        uint32_t alignedInputCount, uint32_t outputCount, uint32_t cCount, LocalTensor<float> accLocal,
        LocalTensor<float> tmpLocal, bool& hasValue, bool& accInTmp)
    {
        CopyInVectorPad(inputOffset, inputCount, alignedInputCount);
        LocalTensor<T> xLocal = xInQue_.DeQue<T>();
        LocalTensor<float> xFloatLocal = maskBuf_.Get<float>();
        Cast(xFloatLocal, xLocal, RoundMode::CAST_NONE, alignedInputCount);
        PipeBarrier<PIPE_V>();
        if (!hasValue) {
            Max(accLocal, xFloatLocal, xFloatLocal[cCount], outputCount);
            PipeBarrier<PIPE_V>();
            hasValue = true;
            accInTmp = false;
        } else {
            if (accInTmp) {
                Max(accLocal, xFloatLocal, xFloatLocal[cCount], outputCount);
                PipeBarrier<PIPE_V>();
                Max(accLocal, tmpLocal, accLocal, outputCount);
                accInTmp = false;
            } else {
                Max(tmpLocal, xFloatLocal, xFloatLocal[cCount], outputCount);
                PipeBarrier<PIPE_V>();
                Max(tmpLocal, accLocal, tmpLocal, outputCount);
                accInTmp = true;
            }
            PipeBarrier<PIPE_V>();
        }
        xInQue_.FreeTensor(xLocal);
    }

    __aicore__ inline void ProcessNdhwcBf16NoPad2x2x2Segment(uint64_t outLinear, uint32_t validCount,
        uint32_t alignedCount)
    {
        const uint64_t row = outLinear / static_cast<uint64_t>(tiling_->c);
        const int64_t cBase = static_cast<int64_t>(outLinear - row * static_cast<uint64_t>(tiling_->c));
        int64_t nIdx = 0;
        int64_t od = 0;
        int64_t oh = 0;
        int64_t ow = 0;
        DecodeNdhwcRow(row, nIdx, od, oh, ow);

        const int64_t id = od * tiling_->sD;
        const int64_t ih = oh * tiling_->sH;
        const int64_t iw = ow * tiling_->sW;
        const uint64_t base = InputOffset(nIdx, id, ih, iw, cBase);
        const uint64_t wStride = static_cast<uint64_t>(tiling_->c);
        const uint64_t hStride = static_cast<uint64_t>(tiling_->inW) * wStride;
        const uint64_t dStride = static_cast<uint64_t>(tiling_->inH) * hStride;

        LocalTensor<float> accLocal = calcBuf_.Get<float>();
        LocalTensor<float> tmpLocal = tmpBuf_.Get<float>();
        bool hasValue = false;
        bool accInTmp = false;
        ReduceBf16VectorInputPad(base, validCount, alignedCount, accLocal, tmpLocal, hasValue, accInTmp);
        ReduceBf16VectorInputPad(base + wStride, validCount, alignedCount, accLocal, tmpLocal, hasValue, accInTmp);
        ReduceBf16VectorInputPad(base + hStride, validCount, alignedCount, accLocal, tmpLocal, hasValue, accInTmp);
        ReduceBf16VectorInputPad(
            base + hStride + wStride, validCount, alignedCount, accLocal, tmpLocal, hasValue, accInTmp);
        ReduceBf16VectorInputPad(base + dStride, validCount, alignedCount, accLocal, tmpLocal, hasValue, accInTmp);
        ReduceBf16VectorInputPad(
            base + dStride + wStride, validCount, alignedCount, accLocal, tmpLocal, hasValue, accInTmp);
        ReduceBf16VectorInputPad(
            base + dStride + hStride, validCount, alignedCount, accLocal, tmpLocal, hasValue, accInTmp);
        ReduceBf16VectorInputPad(
            base + dStride + hStride + wStride, validCount, alignedCount, accLocal, tmpLocal, hasValue, accInTmp);

        LocalTensor<T> yLocal = yOutQue_.AllocTensor<T>();
        Cast(yLocal, accInTmp ? tmpLocal : accLocal, RoundMode::CAST_ROUND, alignedCount);
        PipeBarrier<PIPE_V>();
        yOutQue_.EnQue(yLocal);
        LocalTensor<T> yOut = yOutQue_.DeQue<T>();
        CopyOutVector(outLinear, yOut, validCount);
        yOutQue_.FreeTensor(yOut);
    }

    __aicore__ inline void ProcessNdhwcBf16NoPad2x2x2SmallCWStride1PairSegment(
        uint64_t outLinear, uint32_t validCount, uint32_t alignedCount)
    {
        const uint64_t row = outLinear / static_cast<uint64_t>(tiling_->c);
        const int64_t cBase = static_cast<int64_t>(outLinear - row * static_cast<uint64_t>(tiling_->c));
        int64_t nIdx = 0;
        int64_t od = 0;
        int64_t oh = 0;
        int64_t ow = 0;
        DecodeNdhwcRow(row, nIdx, od, oh, ow);

        const int64_t id = od * tiling_->sD;
        const int64_t ih = oh * tiling_->sH;
        const int64_t iw = ow * tiling_->sW;
        const uint64_t base = InputOffset(nIdx, id, ih, iw, cBase);
        const uint64_t hStride = static_cast<uint64_t>(tiling_->inW) * static_cast<uint64_t>(tiling_->c);
        const uint64_t dStride = static_cast<uint64_t>(tiling_->inH) * hStride;

        LocalTensor<float> accLocal = calcBuf_.Get<float>();
        LocalTensor<float> tmpLocal = tmpBuf_.Get<float>();
        bool hasValue = false;
        bool accInTmp = false;
        ReduceBf16VectorInputWStride1PairBlocks(
            base, validCount, alignedCount, accLocal, tmpLocal, hasValue, accInTmp);
        ReduceBf16VectorInputWStride1PairBlocks(
            base + hStride, validCount, alignedCount, accLocal, tmpLocal, hasValue, accInTmp);
        ReduceBf16VectorInputWStride1PairBlocks(
            base + dStride, validCount, alignedCount, accLocal, tmpLocal, hasValue, accInTmp);
        ReduceBf16VectorInputWStride1PairBlocks(
            base + dStride + hStride, validCount, alignedCount, accLocal, tmpLocal, hasValue, accInTmp);

        const uint32_t pairCount = alignedCount * 2U;
        LocalTensor<T> yLocal = yOutQue_.AllocTensor<T>();
        Cast(yLocal, accInTmp ? tmpLocal : accLocal, RoundMode::CAST_ROUND, pairCount);
        PipeBarrier<PIPE_V>();
        yOutQue_.EnQue(yLocal);
        LocalTensor<T> yOut = yOutQue_.DeQue<T>();
        CopyOutSmallCWPair(outLinear, yOut, validCount, alignedCount);
        yOutQue_.FreeTensor(yOut);
    }

    __aicore__ inline void ProcessNdhwcBf16NoPad2x2x2SmallCWStride1RowSegment(
        uint64_t outLinear, uint32_t cCount, uint32_t countW)
    {
        const uint64_t row = outLinear / static_cast<uint64_t>(tiling_->c);
        const int64_t cBase = static_cast<int64_t>(outLinear - row * static_cast<uint64_t>(tiling_->c));
        int64_t nIdx = 0;
        int64_t od = 0;
        int64_t oh = 0;
        int64_t ow = 0;
        DecodeNdhwcRow(row, nIdx, od, oh, ow);

        const int64_t id = od * tiling_->sD;
        const int64_t ih = oh * tiling_->sH;
        const int64_t iw = ow * tiling_->sW;
        const uint64_t base = InputOffset(nIdx, id, ih, iw, cBase);
        const uint64_t hStride = static_cast<uint64_t>(tiling_->inW) * static_cast<uint64_t>(tiling_->c);
        const uint64_t dStride = static_cast<uint64_t>(tiling_->inH) * hStride;
        const uint32_t outputCount = countW * cCount;
        const uint32_t inputCount = (countW + 1U) * cCount;
        const uint32_t alignedInputCount = AlignToVector(inputCount);

        LocalTensor<float> accLocal = calcBuf_.Get<float>();
        LocalTensor<float> tmpLocal = tmpBuf_.Get<float>();
        bool hasValue = false;
        bool accInTmp = false;
        ReduceBf16VectorInputWStride1Row(
            base, inputCount, alignedInputCount, outputCount, cCount, accLocal, tmpLocal, hasValue, accInTmp);
        ReduceBf16VectorInputWStride1Row(base + hStride, inputCount, alignedInputCount, outputCount, cCount,
            accLocal, tmpLocal, hasValue, accInTmp);
        ReduceBf16VectorInputWStride1Row(base + dStride, inputCount, alignedInputCount, outputCount, cCount,
            accLocal, tmpLocal, hasValue, accInTmp);
        ReduceBf16VectorInputWStride1Row(base + dStride + hStride, inputCount, alignedInputCount, outputCount,
            cCount, accLocal, tmpLocal, hasValue, accInTmp);

        LocalTensor<T> yLocal = yOutQue_.AllocTensor<T>();
        Cast(yLocal, accInTmp ? tmpLocal : accLocal, RoundMode::CAST_ROUND, outputCount);
        PipeBarrier<PIPE_V>();
        yOutQue_.EnQue(yLocal);
        LocalTensor<T> yOut = yOutQue_.DeQue<T>();
        CopyOutVector(outLinear, yOut, outputCount);
        yOutQue_.FreeTensor(yOut);
    }

    __aicore__ inline void ProcessNdhwcBf16SmallCVector()
    {
        const uint64_t outOffset = CoreStartOffset();
        const uint64_t outCount = CoreElementCount(outOffset);
        const uint64_t outEnd = outOffset + outCount;
        const uint32_t alignedCount = VectorAlignNum();
        uint64_t cur = outOffset;
        while (cur < outEnd) {
            const uint64_t row = cur / static_cast<uint64_t>(tiling_->c);
            const uint64_t cBase = cur - row * static_cast<uint64_t>(tiling_->c);
            const uint64_t remainInRow = static_cast<uint64_t>(tiling_->c) - cBase;
            const uint64_t remainInCore = outEnd - cur;
            uint32_t validCount = remainInRow > remainInCore ? static_cast<uint32_t>(remainInCore) :
                static_cast<uint32_t>(remainInRow);
            if (CanUseNdhwcSmallCWStride1PairPath() && cBase == 0U &&
                remainInCore >= static_cast<uint64_t>(tiling_->c) * 2U) {
                const uint64_t ow = row % static_cast<uint64_t>(tiling_->outW);
                const uint64_t maxW = static_cast<uint64_t>(tiling_->outW) - ow;
                const uint64_t coreW = remainInCore / static_cast<uint64_t>(tiling_->c);
                uint32_t countW = static_cast<uint32_t>(maxW < coreW ? maxW : coreW);
                if (countW >= 2U && ow + countW < static_cast<uint64_t>(tiling_->inW)) {
                    ProcessNdhwcBf16NoPad2x2x2SmallCWStride1RowSegment(
                        cur, static_cast<uint32_t>(tiling_->c), countW);
                    cur += static_cast<uint64_t>(countW) * static_cast<uint64_t>(tiling_->c);
                    continue;
                }
            }
            if (CanUseNdhwcSmallCWStride1PairPath() && cBase == 0U &&
                remainInCore >= static_cast<uint64_t>(validCount) * 2U) {
                const uint64_t ow = row % static_cast<uint64_t>(tiling_->outW);
                if (ow + 1U < static_cast<uint64_t>(tiling_->outW) &&
                    ow + 2U < static_cast<uint64_t>(tiling_->inW)) {
                    ProcessNdhwcBf16NoPad2x2x2SmallCWStride1PairSegment(cur, validCount, alignedCount);
                    cur += static_cast<uint64_t>(validCount) * 2U;
                    continue;
                }
            }
            ProcessNdhwcBf16NoPad2x2x2Segment(cur, validCount, alignedCount);
            cur += validCount;
        }
    }

    __aicore__ inline void ProcessNdhwcNoPad2x2x2SmallCWStride1RowSegment(
        uint64_t outLinear, uint32_t cCount, uint32_t countW)
    {
        const uint64_t row = outLinear / static_cast<uint64_t>(tiling_->c);
        const int64_t cBase = static_cast<int64_t>(outLinear - row * static_cast<uint64_t>(tiling_->c));
        int64_t nIdx = 0;
        int64_t od = 0;
        int64_t oh = 0;
        int64_t ow = 0;
        DecodeNdhwcRow(row, nIdx, od, oh, ow);

        const int64_t id = od * tiling_->sD;
        const int64_t ih = oh * tiling_->sH;
        const int64_t iw = ow * tiling_->sW;
        const uint64_t base = InputOffset(nIdx, id, ih, iw, cBase);
        const uint64_t hStride = static_cast<uint64_t>(tiling_->inW) * static_cast<uint64_t>(tiling_->c);
        const uint64_t dStride = static_cast<uint64_t>(tiling_->inH) * hStride;
        uint32_t alignedCount = VectorAlignNum();
        if (alignedCount < cCount) {
            alignedCount = cCount;
        }

        LocalTensor<T> accLocal = calcBuf_.Get<T>();
        LocalTensor<T> tmpLocal = tmpBuf_.Get<T>();
        LocalTensor<T> rowLocal = maskBuf_.Get<T>();
        bool hasValue = false;
        bool accInTmp = false;
        ReduceVectorInputWStride1RowBlocks(
            base, cCount, alignedCount, countW, rowLocal, accLocal, tmpLocal, hasValue, accInTmp);
        ReduceVectorInputWStride1RowBlocks(base + hStride, cCount, alignedCount, countW, rowLocal, accLocal,
            tmpLocal, hasValue, accInTmp);
        ReduceVectorInputWStride1RowBlocks(base + dStride, cCount, alignedCount, countW, rowLocal, accLocal,
            tmpLocal, hasValue, accInTmp);
        ReduceVectorInputWStride1RowBlocks(base + dStride + hStride, cCount, alignedCount, countW, rowLocal,
            accLocal, tmpLocal, hasValue, accInTmp);

        CopyOutSmallCWRow(outLinear, accInTmp ? tmpLocal : accLocal, cCount, alignedCount, countW);
    }

    __aicore__ inline void ProcessNdhwcNoPad2x2x2Segment(uint64_t outLinear, uint32_t count)
    {
        const uint64_t row = outLinear / static_cast<uint64_t>(tiling_->c);
        const int64_t cBase = static_cast<int64_t>(outLinear - row * static_cast<uint64_t>(tiling_->c));
        int64_t nIdx = 0;
        int64_t od = 0;
        int64_t oh = 0;
        int64_t ow = 0;
        DecodeNdhwcRow(row, nIdx, od, oh, ow);

        const int64_t id = od * tiling_->sD;
        const int64_t ih = oh * tiling_->sH;
        const int64_t iw = ow * tiling_->sW;
        const uint64_t base = InputOffset(nIdx, id, ih, iw, cBase);
        const uint64_t wStride = static_cast<uint64_t>(tiling_->c);
        const uint64_t hStride = static_cast<uint64_t>(tiling_->inW) * wStride;
        const uint64_t dStride = static_cast<uint64_t>(tiling_->inH) * hStride;

        LocalTensor<T> accLocal = calcBuf_.Get<T>();
        LocalTensor<T> tmpLocal = tmpBuf_.Get<T>();
        bool hasValue = false;
        bool accInTmp = false;
        ReduceVectorInput(base, count, accLocal, tmpLocal, hasValue, accInTmp);
        ReduceVectorInput(base + wStride, count, accLocal, tmpLocal, hasValue, accInTmp);
        ReduceVectorInput(base + hStride, count, accLocal, tmpLocal, hasValue, accInTmp);
        ReduceVectorInput(base + hStride + wStride, count, accLocal, tmpLocal, hasValue, accInTmp);
        ReduceVectorInput(base + dStride, count, accLocal, tmpLocal, hasValue, accInTmp);
        ReduceVectorInput(base + dStride + wStride, count, accLocal, tmpLocal, hasValue, accInTmp);
        ReduceVectorInput(base + dStride + hStride, count, accLocal, tmpLocal, hasValue, accInTmp);
        ReduceVectorInput(base + dStride + hStride + wStride, count, accLocal, tmpLocal, hasValue, accInTmp);
        CopyOutVector(outLinear, accInTmp ? tmpLocal : accLocal, count);
    }

    __aicore__ inline void ProcessNdhwcVectorSegment(uint64_t outLinear, uint32_t count)
    {
        if (count < VectorAlignNum()) {
            ProcessGenericRange(outLinear, count);
            return;
        }
        if (count % VectorAlignNum() != 0U) {
            ProcessGenericRange(outLinear, count);
            return;
        }
        if (CanUseNdhwcNoPad2x2x2Path()) {
            ProcessNdhwcNoPad2x2x2Segment(outLinear, count);
            return;
        }

        const uint64_t row = outLinear / static_cast<uint64_t>(tiling_->c);
        const int64_t cBase = static_cast<int64_t>(outLinear - row * static_cast<uint64_t>(tiling_->c));
        int64_t nIdx = 0;
        int64_t od = 0;
        int64_t oh = 0;
        int64_t ow = 0;
        DecodeNdhwcRow(row, nIdx, od, oh, ow);

        LocalTensor<T> accLocal = calcBuf_.Get<T>();
        LocalTensor<T> tmpLocal = tmpBuf_.Get<T>();
        bool hasValue = false;
        bool accInTmp = false;
        for (int64_t kd = 0; kd < tiling_->kD; ++kd) {
            const int64_t id = od * tiling_->sD + kd * tiling_->dilationD - tiling_->padFront;
            if (IsOutOfRange(id, tiling_->inD)) {
                continue;
            }
            for (int64_t kh = 0; kh < tiling_->kH; ++kh) {
                const int64_t ih = oh * tiling_->sH + kh * tiling_->dilationH - tiling_->padTop;
                if (IsOutOfRange(ih, tiling_->inH)) {
                    continue;
                }
                for (int64_t kw = 0; kw < tiling_->kW; ++kw) {
                    const int64_t iw = ow * tiling_->sW + kw * tiling_->dilationW - tiling_->padLeft;
                    if (IsOutOfRange(iw, tiling_->inW)) {
                        continue;
                    }
                    const uint64_t inputOffset = InputOffset(nIdx, id, ih, iw, cBase);
                    ReduceVectorInput(inputOffset, count, accLocal, tmpLocal, hasValue, accInTmp);
                }
            }
        }
        if (!hasValue) {
            Duplicate(accLocal, NegInfValue(), count);
            PipeBarrier<PIPE_V>();
        }
        CopyOutVector(outLinear, accInTmp ? tmpLocal : accLocal, count);
    }

    __aicore__ inline void ProcessNdhwcVector()
    {
        const uint64_t outOffset = CoreStartOffset();
        const uint64_t outCount = CoreElementCount(outOffset);
        const uint64_t outEnd = outOffset + outCount;
        uint64_t cur = outOffset;
        while (cur < outEnd) {
            const uint64_t row = cur / static_cast<uint64_t>(tiling_->c);
            const uint64_t cBase = cur - row * static_cast<uint64_t>(tiling_->c);
            const uint64_t remainInRow = static_cast<uint64_t>(tiling_->c) - cBase;
            const uint64_t remainInCore = outEnd - cur;
            uint32_t count = remainInRow > OUTPUT_TILE_NUM ? OUTPUT_TILE_NUM : static_cast<uint32_t>(remainInRow);
            if (static_cast<uint64_t>(count) > remainInCore) {
                count = static_cast<uint32_t>(remainInCore);
            }
            if (CanUseNdhwcNoPad2x2x2Path() && tiling_->sW == 1 && cBase == 0U &&
                tiling_->c > 0 && static_cast<uint64_t>(tiling_->c) * 2U <= remainInCore) {
                const uint64_t ow = row % static_cast<uint64_t>(tiling_->outW);
                const uint64_t maxW = static_cast<uint64_t>(tiling_->outW) - ow;
                const uint64_t coreW = remainInCore / static_cast<uint64_t>(tiling_->c);
                uint32_t countW = static_cast<uint32_t>(maxW < coreW ? maxW : coreW);
                const uint32_t maxCountW = OUTPUT_TILE_NUM / static_cast<uint32_t>(tiling_->c) - 1U;
                if (countW > maxCountW) {
                    countW = maxCountW;
                }
                if (countW >= 2U && ow + countW < static_cast<uint64_t>(tiling_->inW)) {
                    ProcessNdhwcNoPad2x2x2SmallCWStride1RowSegment(
                        cur, static_cast<uint32_t>(tiling_->c), countW);
                    cur += static_cast<uint64_t>(countW) * static_cast<uint64_t>(tiling_->c);
                    continue;
                }
            }
            ProcessNdhwcVectorSegment(cur, count);
            cur += count;
        }
    }

    __aicore__ inline uint64_t InputOffset(int64_t nIdx, int64_t dIdx, int64_t hIdx, int64_t wIdx, int64_t cIdx) const
    {
        if (tiling_->dataFormat == FORMAT_NCDHW_VALUE) {
            return (((static_cast<uint64_t>(nIdx) * tiling_->c + cIdx) * tiling_->inD + dIdx) *
                tiling_->inH + hIdx) * tiling_->inW + wIdx;
        }
        return (((static_cast<uint64_t>(nIdx) * tiling_->inD + dIdx) * tiling_->inH + hIdx) *
            tiling_->inW + wIdx) * tiling_->c + cIdx;
    }

    __aicore__ inline void DecodeOutputIndex(
        uint64_t linear, int64_t& nIdx, int64_t& od, int64_t& oh, int64_t& ow, int64_t& cIdx) const
    {
        if (tiling_->dataFormat == FORMAT_NCDHW_VALUE) {
            ow = static_cast<int64_t>(linear % tiling_->outW);
            linear /= tiling_->outW;
            oh = static_cast<int64_t>(linear % tiling_->outH);
            linear /= tiling_->outH;
            od = static_cast<int64_t>(linear % tiling_->outD);
            linear /= tiling_->outD;
            cIdx = static_cast<int64_t>(linear % tiling_->c);
            nIdx = static_cast<int64_t>(linear / tiling_->c);
        } else {
            cIdx = static_cast<int64_t>(linear % tiling_->c);
            linear /= tiling_->c;
            ow = static_cast<int64_t>(linear % tiling_->outW);
            linear /= tiling_->outW;
            oh = static_cast<int64_t>(linear % tiling_->outH);
            linear /= tiling_->outH;
            od = static_cast<int64_t>(linear % tiling_->outD);
            nIdx = static_cast<int64_t>(linear / tiling_->outD);
        }
    }

    __aicore__ inline float ValueToFloat(T value) const
    {
        if constexpr (AscendC::Std::is_same<T, bfloat16_t>::value) {
            return ToFloat(value);
        } else {
            return static_cast<float>(value);
        }
    }

    __aicore__ inline bool IsNan(float value) const
    {
        return value != value;
    }

    __aicore__ inline T NegInfValue() const
    {
        if constexpr (AscendC::Std::is_same<T, bfloat16_t>::value) {
            constexpr uint16_t negInfBits = 0xFF80U;
            return *reinterpret_cast<const bfloat16_t*>(&negInfBits);
        } else if constexpr (AscendC::Std::is_same<T, half>::value) {
            constexpr uint16_t negInfBits = 0xFC00U;
            return *reinterpret_cast<const half*>(&negInfBits);
        } else {
            constexpr uint32_t negInfBits = 0xFF800000U;
            return *reinterpret_cast<const float*>(&negInfBits);
        }
    }

    __aicore__ inline T ComputeValueAt(int64_t nIdx, int64_t od, int64_t oh, int64_t ow, int64_t cIdx)
    {
        T maxValue = NegInfValue();
        float maxValueFp32 = ValueToFloat(maxValue);
        for (int64_t kd = 0; kd < tiling_->kD; ++kd) {
            const int64_t id = od * tiling_->sD + kd * tiling_->dilationD - tiling_->padFront;
            if (IsOutOfRange(id, tiling_->inD)) {
                continue;
            }
            for (int64_t kh = 0; kh < tiling_->kH; ++kh) {
                const int64_t ih = oh * tiling_->sH + kh * tiling_->dilationH - tiling_->padTop;
                if (IsOutOfRange(ih, tiling_->inH)) {
                    continue;
                }
                for (int64_t kw = 0; kw < tiling_->kW; ++kw) {
                    const int64_t iw = ow * tiling_->sW + kw * tiling_->dilationW - tiling_->padLeft;
                    if (IsOutOfRange(iw, tiling_->inW)) {
                        continue;
                    }
                    const uint64_t inputOffset = InputOffset(nIdx, id, ih, iw, cIdx);
                    const T curValue = xGm_.GetValue(inputOffset);
                    const float cur = ValueToFloat(curValue);
                    if (cur > maxValueFp32 || IsNan(cur)) {
                        maxValue = curValue;
                        maxValueFp32 = cur;
                    }
                }
            }
        }

        return maxValue;
    }

    __aicore__ inline T ComputeValue(uint64_t outLinear)
    {
        int64_t nIdx = 0;
        int64_t od = 0;
        int64_t oh = 0;
        int64_t ow = 0;
        int64_t cIdx = 0;
        DecodeOutputIndex(outLinear, nIdx, od, oh, ow, cIdx);
        return ComputeValueAt(nIdx, od, oh, ow, cIdx);
    }

    TPipe pipe_;
    TQue<TPosition::VECIN, BUFFER_NUM> xInQue_;
    TBuf<TPosition::VECCALC> calcBuf_;
    TBuf<TPosition::VECCALC> tmpBuf_;
    TBuf<TPosition::VECCALC> maskBuf_;
    TQue<TPosition::VECOUT, BUFFER_NUM> yOutQue_;
    GlobalTensor<T> xGm_;
    GlobalTensor<T> yGm_;
    const MaxPool3DTilingData* tiling_ = nullptr;
};

} // namespace MaxPool3DExp

#endif // MAX_POOL3_D_H_
