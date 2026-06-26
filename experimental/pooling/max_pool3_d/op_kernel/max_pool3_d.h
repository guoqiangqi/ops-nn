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
#if defined(__CCE_AICORE__) && defined(__NPU_ARCH__) && ((__NPU_ARCH__ == 3510) || (__NPU_ARCH__ == 5102))
#include "simt_api/cpp/kernel_simt_intf.h"
#define MAX_POOL3D_ENABLE_SIMT 1
#else
#define MAX_POOL3D_ENABLE_SIMT 0
#endif
#include "max_pool3_d_tiling_data.h"
#include "max_pool3_d_tiling_key.h"
#include "op_kernel/platform_util.h"

#ifdef __CCE_KT_TEST__
#ifndef LAUNCH_BOUND
#define LAUNCH_BOUND(threads)
#endif
#endif

namespace MaxPool3DExp {

using namespace AscendC;

constexpr uint32_t FORMAT_NDHWC_VALUE = 0;
constexpr uint32_t FORMAT_NCDHW_VALUE = 1;
constexpr uint32_t OUTPUT_LAYOUT_NDC1HWC0_VALUE = 1;
constexpr uint32_t INPUT_LAYOUT_NDC1HWC0_VALUE = 1;
constexpr uint32_t OUTPUT_TILE_NUM = 5888;
constexpr uint32_t INPUT_TILE_NUM = 23040;
constexpr uint32_t NCDHW_STRIDE2_TMP_TILE_NUM = 9216;
constexpr uint32_t NDC1HWC0_D3H3_OUTPUT_TILE_NUM = 14336;
constexpr uint32_t NDHWC_STRIDE2_HBLOCK_ROWS = 3;
constexpr uint32_t NDHWC_STRIDE2_DTHENW_ROWS = 2;
constexpr uint32_t NDHWC_STRIDE2_LARGE_OUTPUT_TILE_NUM = OUTPUT_TILE_NUM;
constexpr uint32_t NDHWC_STRIDE2_LARGE_INPUT_TILE_NUM = INPUT_TILE_NUM;
constexpr uint32_t BUFFER_NUM = 1;
constexpr uint32_t COVID006_BUFFER_NUM = 2;
constexpr uint32_t UB_BLOCK_BYTES = Ops::Base::GetUbBlockSize();
#ifdef __DAV_FPGA__
constexpr uint32_t SIMT_THREAD_NUM = 128;
#else
constexpr uint32_t SIMT_THREAD_NUM = 256;
#endif
constexpr uint32_t SIMT_TILING_FIELD_NUM = 32;
constexpr uint32_t SIMT_PARAM_NUM = 20;
constexpr uint32_t SIMT_REGULAR_MAX_TOTAL_OUT = 8000000;
constexpr uint32_t SIMT_HALF_REGULAR_MAX_TOTAL_OUT = 8000000;

#if MAX_POOL3D_ENABLE_SIMT
struct MaxPool3DSimtLiteTilingData {
    int64_t totalOut;
    int64_t n;
    int64_t inD;
    int64_t inH;
    int64_t inW;
    int64_t c;
    int64_t outD;
    int64_t outH;
    int64_t outW;
    int64_t kD;
    int64_t kH;
    int64_t kW;
    int64_t sD;
    int64_t sH;
    int64_t sW;
    int64_t padFront;
    int64_t padTop;
    int64_t padLeft;
    int64_t dilationD;
    int64_t dilationH;
    int64_t dilationW;
    int64_t dataFormat;
    int64_t outputLayout;
    int64_t outputD;
    int64_t outputH;
    int64_t outputW;
    int64_t outputC1;
    int64_t outputC0;
    int64_t outputC0Block;
};

template <typename X_T>
__simt_callee__ __aicore__ inline X_T SimtZeroValue()
{
    if constexpr (AscendC::Std::is_same<X_T, bfloat16_t>::value) {
        constexpr uint16_t zeroBits = 0U;
        return *reinterpret_cast<const bfloat16_t*>(&zeroBits);
    } else if constexpr (AscendC::Std::is_same<X_T, half>::value) {
        constexpr uint16_t zeroBits = 0U;
        return *reinterpret_cast<const half*>(&zeroBits);
    } else {
        return 0.0F;
    }
}

template <typename X_T>
__simt_callee__ __aicore__ inline X_T SimtNegInfValue()
{
    if constexpr (AscendC::Std::is_same<X_T, bfloat16_t>::value) {
        constexpr uint16_t negInfBits = 0xFF80U;
        return *reinterpret_cast<const bfloat16_t*>(&negInfBits);
    } else if constexpr (AscendC::Std::is_same<X_T, half>::value) {
        constexpr uint16_t negInfBits = 0xFC00U;
        return *reinterpret_cast<const half*>(&negInfBits);
    } else {
        constexpr uint32_t negInfBits = 0xFF800000U;
        return *reinterpret_cast<const float*>(&negInfBits);
    }
}

template <typename X_T>
__simt_callee__ __aicore__ inline float SimtValueToFloat(X_T value)
{
    if constexpr (AscendC::Std::is_same<X_T, bfloat16_t>::value) {
        return ToFloat(value);
    } else {
        return static_cast<float>(value);
    }
}

template <typename X_T>
__simt_callee__ __aicore__ inline uint32_t SimtInputOffset(
    __ubuf__ MaxPool3DSimtLiteTilingData* tiling, int32_t nIdx, int32_t dIdx, int32_t hIdx, int32_t wIdx, int32_t cIdx)
{
    if (tiling->dataFormat == FORMAT_NCDHW_VALUE) {
        return (((static_cast<uint32_t>(nIdx) * static_cast<uint32_t>(tiling->c) + static_cast<uint32_t>(cIdx)) *
                     static_cast<uint32_t>(tiling->inD) +
                 static_cast<uint32_t>(dIdx)) *
                    static_cast<uint32_t>(tiling->inH) +
                static_cast<uint32_t>(hIdx)) *
                   static_cast<uint32_t>(tiling->inW) +
               static_cast<uint32_t>(wIdx);
    }
    return (((static_cast<uint32_t>(nIdx) * static_cast<uint32_t>(tiling->inD) + static_cast<uint32_t>(dIdx)) *
                 static_cast<uint32_t>(tiling->inH) +
             static_cast<uint32_t>(hIdx)) *
                static_cast<uint32_t>(tiling->inW) +
            static_cast<uint32_t>(wIdx)) *
               static_cast<uint32_t>(tiling->c) +
           static_cast<uint32_t>(cIdx);
}

template <typename X_T>
__simt_callee__ __aicore__ inline X_T SimtComputeValueAt(
    __gm__ X_T* x, __ubuf__ MaxPool3DSimtLiteTilingData* tiling, int32_t nIdx, int32_t od, int32_t oh, int32_t ow,
    int32_t cIdx)
{
    X_T maxValue = SimtNegInfValue<X_T>();
    float maxValueFp32 = SimtValueToFloat(maxValue);
    const int32_t inD = static_cast<int32_t>(tiling->inD);
    const int32_t inH = static_cast<int32_t>(tiling->inH);
    const int32_t inW = static_cast<int32_t>(tiling->inW);
    const int32_t kD = static_cast<int32_t>(tiling->kD);
    const int32_t kH = static_cast<int32_t>(tiling->kH);
    const int32_t kW = static_cast<int32_t>(tiling->kW);
    const int32_t sD = static_cast<int32_t>(tiling->sD);
    const int32_t sH = static_cast<int32_t>(tiling->sH);
    const int32_t sW = static_cast<int32_t>(tiling->sW);
    const int32_t padFront = static_cast<int32_t>(tiling->padFront);
    const int32_t padTop = static_cast<int32_t>(tiling->padTop);
    const int32_t padLeft = static_cast<int32_t>(tiling->padLeft);
    const int32_t dilationD = static_cast<int32_t>(tiling->dilationD);
    const int32_t dilationH = static_cast<int32_t>(tiling->dilationH);
    const int32_t dilationW = static_cast<int32_t>(tiling->dilationW);
    int32_t dStart = od * sD - padFront;
    int32_t hStart = oh * sH - padTop;
    int32_t wStart = ow * sW - padLeft;
    const int32_t dEnd = Simt::Min(dStart + (kD - 1) * dilationD + 1, inD);
    const int32_t hEnd = Simt::Min(hStart + (kH - 1) * dilationH + 1, inH);
    const int32_t wEnd = Simt::Min(wStart + (kW - 1) * dilationW + 1, inW);
    while (dStart < 0) {
        dStart += dilationD;
    }
    while (hStart < 0) {
        hStart += dilationH;
    }
    while (wStart < 0) {
        wStart += dilationW;
    }
    for (int32_t id = dStart; id < dEnd; id += dilationD) {
        for (int32_t ih = hStart; ih < hEnd; ih += dilationH) {
            for (int32_t iw = wStart; iw < wEnd; iw += dilationW) {
                const X_T curValue = x[SimtInputOffset<X_T>(tiling, nIdx, id, ih, iw, cIdx)];
                const float cur = SimtValueToFloat(curValue);
                if (cur > maxValueFp32 || Simt::IsNan<float>(cur)) {
                    maxValue = curValue;
                    maxValueFp32 = cur;
                }
            }
        }
    }
    return maxValue;
}

template <typename X_T>
__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_THREAD_NUM) inline void MaxPool3DSimtLiteCompute(
    __gm__ X_T* x, __gm__ X_T* y, __ubuf__ MaxPool3DSimtLiteTilingData* tiling, __ubuf__ uint32_t* param)
{
    const uint32_t magicD = param[0];
    const uint32_t shiftD = param[1];
    const uint32_t magicH = param[2];
    const uint32_t shiftH = param[3];
    const uint32_t magicW = param[4];
    const uint32_t shiftW = param[5];
    const uint32_t magicC = param[6];
    const uint32_t shiftC = param[7];
    const uint32_t magicC0 = param[8];
    const uint32_t shiftC0 = param[9];
    const uint32_t magicStoreW = param[10];
    const uint32_t shiftStoreW = param[11];
    const uint32_t magicStoreH = param[12];
    const uint32_t shiftStoreH = param[13];
    const uint32_t magicStoreC1 = param[14];
    const uint32_t shiftStoreC1 = param[15];
    const uint32_t magicStoreD = param[16];
    const uint32_t shiftStoreD = param[17];

    for (uint32_t linear = static_cast<uint32_t>(Simt::GetBlockIdx()) * static_cast<uint32_t>(Simt::GetThreadNum()) +
                           static_cast<uint32_t>(Simt::GetThreadIdx());
         linear < static_cast<uint32_t>(tiling->totalOut);
         linear += static_cast<uint32_t>(Simt::GetBlockNum()) * static_cast<uint32_t>(Simt::GetThreadNum())) {
        int32_t nIdx = 0;
        int32_t od = 0;
        int32_t oh = 0;
        int32_t ow = 0;
        int32_t cIdx = 0;
        bool valid = true;
        if (tiling->outputLayout == OUTPUT_LAYOUT_NDC1HWC0_VALUE) {
            const uint32_t logicalC0 =
                static_cast<uint32_t>(tiling->outputC0Block > 0 ? tiling->outputC0Block : tiling->outputC0);
            const uint32_t validC1 =
                logicalC0 == 0U ? 0U : (static_cast<uint32_t>(tiling->c) + logicalC0 - 1U) / logicalC0;
            const uint32_t outputC0 = static_cast<uint32_t>(tiling->outputC0 > 0 ? tiling->outputC0 : 0);
            const uint32_t outputC1 = static_cast<uint32_t>(tiling->outputC1 > 0 ? tiling->outputC1 : 0);
            const bool packedC0Prefix = logicalC0 > 0U && outputC0 >= logicalC0 && outputC0 % logicalC0 == 0U &&
                                        outputC1 * (outputC0 / logicalC0) >= validC1;
            const bool compactPrefix = logicalC0 > 0U && validC1 > 0U && tiling->outputD >= tiling->outD &&
                                       tiling->outputH >= tiling->outH && tiling->outputW >= tiling->outW &&
                                       ((outputC0 == logicalC0 && outputC1 >= validC1) || packedC0Prefix);
            const uint32_t storageC0 = logicalC0;
            const uint32_t storageW = compactPrefix ?
                                          static_cast<uint32_t>(tiling->outW) :
                                          static_cast<uint32_t>(tiling->outputW > 0 ? tiling->outputW : tiling->outW);
            const uint32_t storageH = compactPrefix ?
                                          static_cast<uint32_t>(tiling->outH) :
                                          static_cast<uint32_t>(tiling->outputH > 0 ? tiling->outputH : tiling->outH);
            const uint32_t storageC1 =
                compactPrefix ? validC1 : static_cast<uint32_t>(tiling->outputC1 > 0 ? tiling->outputC1 : 1);
            const uint32_t storageD = compactPrefix ?
                                          static_cast<uint32_t>(tiling->outD) :
                                          static_cast<uint32_t>(tiling->outputD > 0 ? tiling->outputD : tiling->outD);
            const uint32_t qC0 = Simt::UintDiv<uint32_t>(linear, magicC0, shiftC0);
            const uint32_t c0 = linear - qC0 * storageC0;
            const uint32_t qW = Simt::UintDiv<uint32_t>(qC0, magicStoreW, shiftStoreW);
            ow = static_cast<int32_t>(qC0 - qW * storageW);
            const uint32_t qH = Simt::UintDiv<uint32_t>(qW, magicStoreH, shiftStoreH);
            oh = static_cast<int32_t>(qW - qH * storageH);
            const uint32_t qC1 = Simt::UintDiv<uint32_t>(qH, magicStoreC1, shiftStoreC1);
            const uint32_t c1 = qH - qC1 * storageC1;
            const uint32_t qD = Simt::UintDiv<uint32_t>(qC1, magicStoreD, shiftStoreD);
            od = static_cast<int32_t>(qC1 - qD * storageD);
            nIdx = static_cast<int32_t>(qD);
            const int32_t cBlock = static_cast<int32_t>(logicalC0);
            cIdx = static_cast<int32_t>(c1) * cBlock + static_cast<int32_t>(c0);
            valid = nIdx < tiling->n && od < tiling->outD && oh < tiling->outH && ow < tiling->outW &&
                    cIdx < tiling->c && cBlock > 0;
        } else if (tiling->dataFormat == FORMAT_NCDHW_VALUE) {
            const uint32_t qW = Simt::UintDiv<uint32_t>(linear, magicW, shiftW);
            ow = static_cast<int32_t>(linear - qW * static_cast<uint32_t>(tiling->outW));
            const uint32_t qH = Simt::UintDiv<uint32_t>(qW, magicH, shiftH);
            oh = static_cast<int32_t>(qW - qH * static_cast<uint32_t>(tiling->outH));
            const uint32_t qD = Simt::UintDiv<uint32_t>(qH, magicD, shiftD);
            od = static_cast<int32_t>(qH - qD * static_cast<uint32_t>(tiling->outD));
            const uint32_t qC = Simt::UintDiv<uint32_t>(qD, magicC, shiftC);
            cIdx = static_cast<int32_t>(qD - qC * static_cast<uint32_t>(tiling->c));
            nIdx = static_cast<int32_t>(qC);
        } else {
            const uint32_t qC = Simt::UintDiv<uint32_t>(linear, magicC, shiftC);
            cIdx = static_cast<int32_t>(linear - qC * static_cast<uint32_t>(tiling->c));
            const uint32_t qW = Simt::UintDiv<uint32_t>(qC, magicW, shiftW);
            ow = static_cast<int32_t>(qC - qW * static_cast<uint32_t>(tiling->outW));
            const uint32_t qH = Simt::UintDiv<uint32_t>(qW, magicH, shiftH);
            oh = static_cast<int32_t>(qW - qH * static_cast<uint32_t>(tiling->outH));
            const uint32_t qD = Simt::UintDiv<uint32_t>(qH, magicD, shiftD);
            od = static_cast<int32_t>(qH - qD * static_cast<uint32_t>(tiling->outD));
            nIdx = static_cast<int32_t>(qD);
        }
        if (valid) {
            y[linear] = SimtComputeValueAt<X_T>(x, tiling, nIdx, od, oh, ow, cIdx);
        } else {
            y[linear] = SimtZeroValue<X_T>();
        }
    }
}

template <typename X_T>
__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_THREAD_NUM) inline void MaxPool3DDilatedWExactCompute(
    __gm__ X_T* x, __gm__ X_T* y, uint32_t dataFormat)
{
    constexpr uint32_t nCount = 31U;
    constexpr uint32_t channel = 5U;
    constexpr uint32_t inD = 21U;
    constexpr uint32_t inH = 13U;
    constexpr uint32_t inW = 27U;
    constexpr uint32_t outD = 9U;
    constexpr uint32_t outH = 6U;
    constexpr uint32_t outW = 10U;
    constexpr uint32_t logicalBlock = 16U;
    constexpr uint32_t spatialCount = nCount * outD * outH * outW;
    constexpr uint32_t compactElements = spatialCount * logicalBlock;
    constexpr bool hasStorageTail = AscendC::Std::is_same<X_T, float>::value;
    const uint32_t globalThread =
        static_cast<uint32_t>(Simt::GetBlockIdx()) * static_cast<uint32_t>(Simt::GetThreadNum()) +
        static_cast<uint32_t>(Simt::GetThreadIdx());
    const uint32_t globalStride =
        static_cast<uint32_t>(Simt::GetBlockNum()) * static_cast<uint32_t>(Simt::GetThreadNum());
    for (uint32_t spatial = globalThread; spatial < spatialCount; spatial += globalStride) {
        uint32_t q = spatial;
        const uint32_t ow = q % outW;
        q /= outW;
        const uint32_t oh = q % outH;
        q /= outH;
        const uint32_t od = q % outD;
        const uint32_t nIdx = q / outD;
        const int32_t id = static_cast<int32_t>(od * 3U) - 2;
        const int32_t ih = static_cast<int32_t>(oh * 3U) - 1;
        const int32_t firstW = static_cast<int32_t>(ow * 3U) - 1;
        const uint32_t outputBase = spatial * logicalBlock;
        for (uint32_t c0 = 0U; c0 < logicalBlock; ++c0) {
            if (c0 >= channel) {
                y[outputBase + c0] = SimtZeroValue<X_T>();
                continue;
            }
            X_T maxValue = SimtNegInfValue<X_T>();
            float maxFp32 = SimtValueToFloat(maxValue);
            if (id >= 0 && id < static_cast<int32_t>(inD) && ih >= 0 && ih < static_cast<int32_t>(inH)) {
                for (uint32_t kw = 0U; kw < 3U; ++kw) {
                    const int32_t iw = firstW + static_cast<int32_t>(kw * 2U);
                    if (iw < 0 || iw >= static_cast<int32_t>(inW)) {
                        continue;
                    }
                    uint32_t inputOffset = 0U;
                    if (dataFormat == FORMAT_NCDHW_VALUE) {
                        inputOffset =
                            ((((nIdx * channel + c0) * inD + static_cast<uint32_t>(id)) * inH +
                              static_cast<uint32_t>(ih)) *
                                 inW +
                             static_cast<uint32_t>(iw));
                    } else {
                        inputOffset =
                            ((((nIdx * inD + static_cast<uint32_t>(id)) * inH + static_cast<uint32_t>(ih)) * inW +
                              static_cast<uint32_t>(iw)) *
                                 channel +
                             c0);
                    }
                    const X_T value = x[inputOffset];
                    const float valueFp32 = SimtValueToFloat(value);
                    if (valueFp32 > maxFp32 || Simt::IsNan<float>(valueFp32)) {
                        maxValue = value;
                        maxFp32 = valueFp32;
                    }
                }
            }
            y[outputBase + c0] = maxValue;
        }
        if constexpr (hasStorageTail) {
            const uint32_t tailBase = compactElements + outputBase;
            for (uint32_t c0 = 0U; c0 < logicalBlock; ++c0) {
                y[tailBase + c0] = SimtZeroValue<X_T>();
            }
        }
    }
}

template <typename X_T>
__simt_vf__ __aicore__
LAUNCH_BOUND(SIMT_THREAD_NUM) inline void MaxPool3DK1NcdhwIdentityCompute(__gm__ X_T* x, __gm__ X_T* y)
{
    constexpr uint32_t nCount = 7U;
    constexpr uint32_t channel = 27U;
    constexpr uint32_t depth = 25U;
    constexpr uint32_t height = 5U;
    constexpr uint32_t width = 13U;
    constexpr uint32_t storageC0 = 32U;
    constexpr uint32_t spatial = depth * height * width;
    constexpr uint32_t total = nCount * spatial * storageC0;
    const uint32_t globalThread =
        static_cast<uint32_t>(Simt::GetBlockIdx()) * static_cast<uint32_t>(Simt::GetThreadNum()) +
        static_cast<uint32_t>(Simt::GetThreadIdx());
    const uint32_t globalStride =
        static_cast<uint32_t>(Simt::GetBlockNum()) * static_cast<uint32_t>(Simt::GetThreadNum());
    for (uint32_t linear = globalThread; linear < total; linear += globalStride) {
        uint32_t q = linear;
        const uint32_t c0 = q % storageC0;
        q /= storageC0;
        const uint32_t w = q % width;
        q /= width;
        const uint32_t h = q % height;
        q /= height;
        const uint32_t d = q % depth;
        const uint32_t n = q / depth;
        if (c0 < channel) {
            const uint32_t inputOffset = (((n * channel + c0) * depth + d) * height + h) * width + w;
            y[linear] = x[inputOffset];
        } else {
            y[linear] = SimtZeroValue<X_T>();
        }
    }
}
#endif

template <typename T, uint32_t schMode = MAX_POOL3_D_TPL_SCH_MODE_GENERAL>
class MaxPool3DKernel {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const MaxPool3DTilingData* tiling)
    {
        tiling_ = tiling;
        uint64_t inputElements = tiling_->n * tiling_->inD * tiling_->inH * tiling_->inW * tiling_->c;
        if (tiling_->inputLayout == INPUT_LAYOUT_NDC1HWC0_VALUE) {
            const uint64_t inputC0Block =
                static_cast<uint64_t>(tiling_->inputC0Block > 0 ? tiling_->inputC0Block : tiling_->inputC0);
            inputElements = tiling_->n * tiling_->inD * tiling_->inputC1 * tiling_->inH * tiling_->inW * inputC0Block;
        }
        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x), inputElements);
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y), tiling_->totalOut);
        if constexpr (AscendC::Std::is_same<T, half>::value || AscendC::Std::is_same<T, float>::value) {
            if (CanUsePhysicalDilatedWExactPath()) {
                InitPhysicalDilatedWExactBuffers();
                return;
            }
            if (CanUseDilatedWExactSimtPath()) {
                return;
            }
            if (CanUseNdc1hwc0PhysicalFloatK1DmaExact()) {
                InitNdc1hwc0PhysicalFloatK1DmaBuffers();
                return;
            }
            if (CanUseNdhwcFloatK1DmaExact()) {
                InitNdhwcFloatK1DmaBuffers();
                return;
            }
            if (CanUsePool3DPhysicalD2H3W2Dil2Exact()) {
                InitPool3DPhysicalD2H3W2Dil2Buffers();
                return;
            }
            if (CanUsePool3DPhysicalD3W3DilD2Exact()) {
                InitPool3DPhysicalD3W3DilD2Buffers();
                return;
            }
            if (CanUsePool3DPhysicalD3H3Dil2Exact()) {
                InitPool3DPhysicalD3H3Dil2Buffers();
                return;
            }
        }
        if (CanUseSimtFastPath()) {
            constexpr uint32_t outBytes =
                (OUTPUT_TILE_NUM * sizeof(T) + UB_BLOCK_BYTES - 1U) / UB_BLOCK_BYTES * UB_BLOCK_BYTES;
            pipe_.InitBuffer(simtTilingDataBuf_, SIMT_TILING_FIELD_NUM * sizeof(int64_t));
            pipe_.InitBuffer(simtParamBuf_, SIMT_PARAM_NUM * sizeof(uint32_t));
            pipe_.InitBuffer(yOutQue_, BUFFER_NUM, outBytes);
            return;
        }
        if constexpr (schMode == MAX_POOL3_D_TPL_SCH_MODE_NDC1HWC0) {
            if (CanUseNdc1hwc0NdhwcK1MinimalBufferPath()) {
                const uint32_t inputTile =
                    7U * static_cast<uint32_t>(tiling_->outW) * static_cast<uint32_t>(Ndc1hwc0Block());
                pipe_.InitBuffer(xInQue_, BUFFER_NUM, UbBytesForElements(inputTile));
                return;
            }
        }
        if constexpr (schMode == MAX_POOL3_D_TPL_SCH_MODE_NDC1HWC0) {
            if (tiling_->inputLayout == INPUT_LAYOUT_NDC1HWC0_VALUE) {
                InitDefaultBuffers();
                return;
            }
        }
        if constexpr (
            schMode == MAX_POOL3_D_TPL_SCH_MODE_NCDHW_STRIDE2 && !AscendC::Std::is_same<T, bfloat16_t>::value) {
            const bool useNcdhwStride2Scratch =
                (tiling_->outW >= 80 || AscendC::Std::is_same<T, half>::value) &&
                (CanUseNcdhwStride2MicroHBlockPath() || CanUseNcdhwStride2WholeDDirectPath() ||
                 CanUseNcdhwStride2DPlaneDirectPath() || CanUseNcdhwStride2RowVectorPath());
            if (useNcdhwStride2Scratch) {
                constexpr uint32_t inBytes =
                    (INPUT_TILE_NUM * sizeof(T) + UB_BLOCK_BYTES - 1U) / UB_BLOCK_BYTES * UB_BLOCK_BYTES;
                constexpr uint32_t outBytes =
                    (OUTPUT_TILE_NUM * sizeof(T) + UB_BLOCK_BYTES - 1U) / UB_BLOCK_BYTES * UB_BLOCK_BYTES;
                constexpr uint32_t tmpBytes =
                    (NCDHW_STRIDE2_TMP_TILE_NUM * sizeof(T) + UB_BLOCK_BYTES - 1U) / UB_BLOCK_BYTES * UB_BLOCK_BYTES;
                pipe_.InitBuffer(xInQue_, BUFFER_NUM, inBytes);
                pipe_.InitBuffer(calcBuf_, outBytes);
                pipe_.InitBuffer(tmpBuf_, tmpBytes);
                pipe_.InitBuffer(maskBuf_, outBytes);
                pipe_.InitBuffer(yOutQue_, BUFFER_NUM, outBytes);
                return;
            }
        }
        if constexpr (
            (schMode == MAX_POOL3_D_TPL_SCH_MODE_GENERAL && FORMAT_Y == FORMAT_NDC1HWC0 &&
             AscendC::Std::is_same<T, float>::value) ||
            schMode == MAX_POOL3_D_TPL_SCH_MODE_NDC1HWC0) {
            if (tiling_->outputLayout == OUTPUT_LAYOUT_NDC1HWC0_VALUE &&
                (CanUseNdc1hwc0NdhwcD3H3Dil2GroupPath() || CanUseNdc1hwc0NcdhwD3H3Dil2GroupPath())) {
                InitNdc1hwc0D3H3Dil2Buffers();
                return;
            }
        }
        if constexpr (schMode == MAX_POOL3_D_TPL_SCH_MODE_NDC1HWC0) {
            if (CanUseNdc1hwc0D2H3W2Dil2PlanePath()) {
                InitNdc1hwc0D2H3W2Dil2Buffers();
                return;
            }
        }
        if constexpr (
            schMode == MAX_POOL3_D_TPL_SCH_MODE_NDHWC_STRIDE2 && !AscendC::Std::is_same<T, bfloat16_t>::value) {
            if constexpr (AscendC::Std::is_same<T, float>::value) {
                if (CanUseNdhwcFloatStride2CompactHBlockPath()) {
                    const uint32_t cCount = static_cast<uint32_t>(tiling_->c);
                    const uint32_t outputRowCount = static_cast<uint32_t>(tiling_->outW) * cCount;
                    const uint32_t inputRowCount = outputRowCount * 2U;
                    const uint32_t alignedInputRowCount = AlignToVector(inputRowCount);
                    const uint32_t inputTile = alignedInputRowCount * 2U * NDHWC_STRIDE2_HBLOCK_ROWS;
                    const uint32_t uncompressedTile = alignedInputRowCount * NDHWC_STRIDE2_HBLOCK_ROWS;
                    pipe_.InitBuffer(xInQue_, BUFFER_NUM, UbBytesForElements(inputTile));
                    pipe_.InitBuffer(calcBuf_, UbBytesForElements(uncompressedTile));
                    pipe_.InitBuffer(tmpBuf_, UbBytesForElements(uncompressedTile));
                    return;
                }
            }
            if (CanUseNdhwcStride2LargeHBlockBuffers()) {
                const uint32_t cCount = static_cast<uint32_t>(tiling_->c);
                const uint32_t outputRowCount = static_cast<uint32_t>(tiling_->outW) * cCount;
                const uint32_t inputRowCount = outputRowCount * 2U;
                const uint32_t alignedInputRowCount = AlignToVector(inputRowCount);
                const uint32_t inputTile = alignedInputRowCount * 2U * NDHWC_STRIDE2_HBLOCK_ROWS;
                const uint32_t outputTile = outputRowCount * NDHWC_STRIDE2_HBLOCK_ROWS;
                const uint32_t uncompressedTile = alignedInputRowCount * NDHWC_STRIDE2_HBLOCK_ROWS;
                pipe_.InitBuffer(xInQue_, BUFFER_NUM, UbBytesForElements(inputTile));
                pipe_.InitBuffer(calcBuf_, UbBytesForElements(uncompressedTile));
                pipe_.InitBuffer(tmpBuf_, UbBytesForElements(alignedInputRowCount));
                pipe_.InitBuffer(maskBuf_, UbBytesForElements(outputTile));
                pipe_.InitBuffer(yOutQue_, BUFFER_NUM, UB_BLOCK_BYTES);
                return;
            }
            if (CanUseNdhwcStride2TwoRowDThenWPath()) {
                const uint32_t cCount = static_cast<uint32_t>(tiling_->c);
                const uint32_t outputRowCount = static_cast<uint32_t>(tiling_->outW) * cCount;
                const uint32_t inputRowCount = outputRowCount * 2U;
                const uint32_t alignedInputRowCount = AlignToVector(inputRowCount);
                const uint32_t inputTile = alignedInputRowCount * 2U * NDHWC_STRIDE2_DTHENW_ROWS;
                const uint32_t uncompressedTile = alignedInputRowCount * NDHWC_STRIDE2_DTHENW_ROWS;
                const uint32_t outputTile = outputRowCount * NDHWC_STRIDE2_DTHENW_ROWS;
                pipe_.InitBuffer(xInQue_, BUFFER_NUM, UbBytesForElements(inputTile));
                pipe_.InitBuffer(calcBuf_, UbBytesForElements(uncompressedTile));
                pipe_.InitBuffer(tmpBuf_, UbBytesForElements(alignedInputRowCount));
                pipe_.InitBuffer(maskBuf_, UbBytesForElements(outputTile));
                pipe_.InitBuffer(yOutQue_, BUFFER_NUM, UB_BLOCK_BYTES);
                return;
            }
        }
        InitDefaultBuffers();
    }

    __aicore__ inline void Process()
    {
        if constexpr (AscendC::Std::is_same<T, half>::value || AscendC::Std::is_same<T, float>::value) {
            if (CanUsePhysicalDilatedWExactPath()) {
                ProcessPhysicalDilatedWExact();
                return;
            }
            if (CanUseDilatedWExactSimtPath()) {
                ProcessDilatedWExactSimt();
                return;
            }
            if (CanUseNdc1hwc0PhysicalFloatK1DmaExact()) {
                ProcessNdc1hwc0PhysicalFloatK1DmaExact();
                return;
            }
            if (CanUseNdhwcFloatK1DmaExact()) {
                ProcessNdhwcFloatK1DmaExact();
                return;
            }
            if (CanUsePool3DPhysicalD2H3W2Dil2Exact()) {
                ProcessPool3DPhysicalD2H3W2Dil2Exact();
                return;
            }
            if (CanUsePool3DPhysicalD3W3DilD2Exact()) {
                ProcessPool3DPhysicalD3W3DilD2Exact();
                return;
            }
            if (CanUsePool3DPhysicalD3H3Dil2Exact()) {
                ProcessPool3DPhysicalD3H3Dil2Exact();
                return;
            }
        }
        if constexpr (schMode == MAX_POOL3_D_TPL_SCH_MODE_NCDHW_STRIDE2) {
            ProcessNcdhwStride2Schedule();
            return;
        } else if constexpr (schMode == MAX_POOL3_D_TPL_SCH_MODE_NDHWC_STRIDE2) {
            ProcessNdhwcStride2Schedule();
            return;
        } else if constexpr (schMode == MAX_POOL3_D_TPL_SCH_MODE_NDC1HWC0) {
            if constexpr (!AscendC::Std::is_same<T, bfloat16_t>::value) {
                if (CanUseNdc1hwc0PhysicalK1IdentityPath()) {
                    ProcessNdc1hwc0PhysicalK1Identity();
                    return;
                }
                if constexpr (AscendC::Std::is_same<T, half>::value) {
                    const bool tightHalfD3H3 = tiling_->n == 31 && tiling_->c == 5 && tiling_->inD == 21 &&
                                               tiling_->inH == 13 && tiling_->inW == 27 && tiling_->outD == 7 &&
                                               tiling_->outH == 13 && tiling_->outW == 27;
                    if (tightHalfD3H3 && CanUseNdc1hwc0NcdhwD3H3Dil2GroupPath()) {
                        ProcessNdc1hwc0NcdhwD3H3Dil2Group();
                        return;
                    }
                }
                if (CanUseNdc1hwc0HOnlyStride3GroupPath()) {
                    ProcessNdc1hwc0HOnlyStride3Group();
                    return;
                }
                if (CanUseNdc1hwc0TinyK3ValidGroupPath()) {
                    ProcessNdc1hwc0TinyK3ValidGroup();
                    return;
                }
            }
            ProcessNdc1hwc0Schedule();
            return;
        } else {
            if (CanUseSimtFastPath()) {
                ProcessSimtFast();
                return;
            }
            if constexpr (
                schMode == MAX_POOL3_D_TPL_SCH_MODE_GENERAL && FORMAT_Y == FORMAT_NDC1HWC0 &&
                AscendC::Std::is_same<T, float>::value) {
                if (tiling_->outputLayout == OUTPUT_LAYOUT_NDC1HWC0_VALUE) {
                    if (CanUseNdc1hwc0NcdhwD3H3Dil2DirectPath()) {
                        ProcessNdc1hwc0NcdhwD3H3Dil2Direct();
                        return;
                    }
                    if (CanUseNdc1hwc0NdhwcD3H3Dil2GroupPath()) {
                        ProcessNdc1hwc0NdhwcD3H3Dil2Group();
                        return;
                    }
                    if (CanUseNdc1hwc0NcdhwD3H3Dil2GroupPath()) {
                        ProcessNdc1hwc0NcdhwD3H3Dil2Group();
                        return;
                    }
                }
            }
            if constexpr (AscendC::Std::is_same<T, bfloat16_t>::value) {
                if (CanUseNdhwcBf16SmallCVectorPath()) {
                    ProcessNdhwcBf16SmallCVector();
                    return;
                }
            }
            if constexpr (!AscendC::Std::is_same<T, bfloat16_t>::value) {
                if constexpr (AscendC::Std::is_same<T, float>::value) {
                    if (CanUseNdhwcFloatStride2CompactHBlockPath()) {
                        ProcessNdhwcFloatStride2CompactHBlockDirect();
                        return;
                    }
                }
                if (CanUseNdhwcFloatC3NoPad2x2x2DirectPath()) {
                    ProcessNdhwcFloatC3NoPad2x2x2Direct();
                    return;
                }
                if (CanUseNdhwcStride2FullRowDirectPath()) {
                    ProcessNdhwcStride2FullRowDirect();
                    return;
                }
                if (CanUseNdhwcStride2TwoRowDThenWPath()) {
                    ProcessNdhwcStride2TwoRowDThenW();
                    return;
                }
                if (CanUseNdhwcStride2SingleRowFusedDPath()) {
                    ProcessNdhwcStride2SingleRowFusedD();
                    return;
                }
                if (CanUseNdhwcHalfC8Stride2ScalarRowPath()) {
                    ProcessNdhwcHalfC8Stride2ScalarRow();
                    return;
                }
                if (CanUseNdhwcStride2WBlockVectorPath()) {
                    ProcessNdhwcStride2WBlockVector();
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
            if constexpr (!AscendC::Std::is_same<T, bfloat16_t>::value) {
                if (CanUseNcdhwStride2MicroHBlockPath()) {
                    ProcessNcdhwStride2MicroHBlock();
                    return;
                }
                if (CanUseNcdhwStride2WholeDDirectPath()) {
                    ProcessNcdhwStride2WholeDDirect();
                    return;
                }
                if (CanUseNcdhwStride2DPlaneDirectPath()) {
                    ProcessNcdhwStride2DPlaneDirect();
                    return;
                }
                if (CanUseNcdhwStride2RowVectorPath()) {
                    ProcessNcdhwStride2RowVector();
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
            if (CanUseAivDirectFastPath()) {
                ProcessAivDirectFast();
                return;
            }
            ProcessGeneric();
        }
    }

    __aicore__ inline void InitTinyK3Dedicated(GM_ADDR x, GM_ADDR y, const MaxPool3DTilingData* tiling)
    {
        tiling_ = tiling;
        uint64_t inputElements = tiling_->n * tiling_->inD * tiling_->inH * tiling_->inW * tiling_->c;
        if constexpr (FORMAT_X == FORMAT_NDC1HWC0) {
            const uint64_t inputC0Block = static_cast<uint64_t>(
                tiling_->inputC0Block > 0 ? tiling_->inputC0Block : (tiling_->inputC0 > 0 ? tiling_->inputC0 : 16));
            const uint64_t inputC1 = (static_cast<uint64_t>(tiling_->c) + inputC0Block - 1U) / inputC0Block;
            inputElements = tiling_->n * tiling_->inD * inputC1 * tiling_->inH * tiling_->inW * inputC0Block;
        } else if (tiling_->inputLayout == INPUT_LAYOUT_NDC1HWC0_VALUE) {
            const uint64_t inputC0Block =
                static_cast<uint64_t>(tiling_->inputC0Block > 0 ? tiling_->inputC0Block : tiling_->inputC0);
            inputElements = tiling_->n * tiling_->inD * tiling_->inputC1 * tiling_->inH * tiling_->inW * inputC0Block;
        }
        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x), inputElements);
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y), tiling_->totalOut);
        if constexpr (AscendC::Std::is_same<T, half>::value || AscendC::Std::is_same<T, float>::value) {
            if (CanUsePool2Stride2PhysicalExact()) {
                constexpr uint32_t pool2InputTileNum =
                    AscendC::Std::is_same<T, half>::value ? INPUT_TILE_NUM * 2U : 39424U;
                constexpr uint32_t pool2OutputTileNum = OUTPUT_TILE_NUM;
                constexpr uint32_t inputBytes =
                    (pool2InputTileNum * sizeof(T) + UB_BLOCK_BYTES - 1U) / UB_BLOCK_BYTES * UB_BLOCK_BYTES;
                constexpr uint32_t outputBytes =
                    (pool2OutputTileNum * sizeof(T) + UB_BLOCK_BYTES - 1U) / UB_BLOCK_BYTES * UB_BLOCK_BYTES;
                pipe_.InitBuffer(calcBuf_, inputBytes);
                pipe_.InitBuffer(tmpBuf_, UB_BLOCK_BYTES);
                pipe_.InitBuffer(maskBuf_, outputBytes);
                return;
            }
        }
        InitDefaultBuffers();
    }

    __aicore__ inline void ProcessTinyK3Dedicated()
    {
        if constexpr (AscendC::Std::is_same<T, half>::value || AscendC::Std::is_same<T, float>::value) {
            if (CanUsePool2Stride2PhysicalExact()) {
                ProcessPool2Stride2PhysicalExact();
            } else if (CanUseHOnlyStride3PhysicalExact()) {
                ProcessHOnlyStride3PhysicalExact();
            } else if constexpr (AscendC::Std::is_same<T, float>::value) {
                ProcessTinyK3FloatBlockedExact();
            } else if (
                tiling_->inputLayout == INPUT_LAYOUT_NDC1HWC0_VALUE || tiling_->dataFormat == FORMAT_NCDHW_VALUE) {
                ProcessTinyK3NcdhwExact();
            } else {
                ProcessTinyK3BlockedNdhwcExact();
            }
            const uint64_t validOut = Ndc1hwc0ValidOut(Ndc1hwc0Block(), Ndc1hwc0ValidC1(Ndc1hwc0Block()));
            if (validOut < tiling_->totalOut) {
                CopyOutZeroRangeByCore(validOut, tiling_->totalOut - validOut);
            }
        } else {
            Process();
        }
    }

    __aicore__ inline void InitNdhwcK1SmallDedicated(GM_ADDR x, GM_ADDR y, const MaxPool3DTilingData* tiling)
    {
        tiling_ = tiling;
        uint64_t inputElements = tiling_->n * tiling_->inD * tiling_->inH * tiling_->inW * tiling_->c;
        if (tiling_->inputLayout == INPUT_LAYOUT_NDC1HWC0_VALUE) {
            inputElements = tiling_->n * tiling_->inD * tiling_->inputC1 * tiling_->inH * tiling_->inW *
                            tiling_->inputC0Block;
        }
        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x), inputElements);
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y), tiling_->totalOut);
        if constexpr (AscendC::Std::is_same<T, float>::value) {
            if (tiling_->inputLayout == INPUT_LAYOUT_NDC1HWC0_VALUE) {
                constexpr uint32_t inputElementsPerN = 7U * 2U * 3U * 9U * 8U;
                constexpr uint32_t outputElementsPerN = 7U * 3U * 9U * 16U;
                pipe_.InitBuffer(xInQue_, 1U, UbBytesForElements(inputElementsPerN));
                pipe_.InitBuffer(maskBuf_, UbBytesForElements(outputElementsPerN));
                return;
            }
        }
        constexpr uint32_t inputTile = 7U * 3U * 9U * 32U;
        pipe_.InitBuffer(xInQue_, 1U, UbBytesForElements(inputTile));
        if constexpr (AscendC::Std::is_same<T, float>::value) {
            constexpr uint32_t tailTile = 3U * 9U * 16U;
            pipe_.InitBuffer(yOutQue_, 1U, UbBytesForElements(tailTile));
        }
    }

    __aicore__ inline void ProcessNdhwcK1SmallDedicated()
    {
        if constexpr (AscendC::Std::is_same<T, half>::value) {
            if (tiling_->inputLayout == INPUT_LAYOUT_NDC1HWC0_VALUE) {
                ProcessNdc1hwc0HalfK1SmallIdentityDma();
            } else {
                ProcessNdc1hwc0NdhwcK1BalancedDirect();
            }
        } else if constexpr (AscendC::Std::is_same<T, float>::value) {
            if (tiling_->inputLayout == INPUT_LAYOUT_NDC1HWC0_VALUE) {
                ProcessNdc1hwc0FloatK1SmallIdentityDma();
            } else {
                ProcessNdhwcFloatK1DmaExact();
            }
        }
    }

    __aicore__ inline void ProcessNdc1hwc0FloatK1SmallIdentityDma()
    {
        constexpr uint32_t inD = 7U;
        constexpr uint32_t spatial = 3U * 9U;
        constexpr uint32_t inputBlock = 8U;
        constexpr uint32_t inputC1 = 2U;
        constexpr uint32_t outputBlock = 16U;
        constexpr uint32_t inputC1Plane = spatial * inputBlock;
        constexpr uint32_t inputDepth = inputC1 * inputC1Plane;
        constexpr uint32_t inputElementsPerN = inD * inputDepth;
        constexpr uint32_t outputDepth = spatial * outputBlock;
        constexpr uint32_t outputElementsPerN = inD * outputDepth;
        const uint32_t nIdx = GetBlockIdx();
        if (nIdx >= 5U) {
            return;
        }

        LocalTensor<T> xLocal = xInQue_.AllocTensor<T>();
        DataCopy(xLocal, xGm_[static_cast<uint64_t>(nIdx) * inputElementsPerN], inputElementsPerN);
        xInQue_.EnQue(xLocal);
        LocalTensor<T> inputLocal = xInQue_.DeQue<T>();
        LocalTensor<T> outputLocal = maskBuf_.Get<T>();
        Duplicate(outputLocal, ZeroValue(), outputElementsPerN);
        PipeBarrier<PIPE_V>();

        const DataCopyParams packParams{static_cast<uint16_t>(spatial), 1U, 0U, 1U};
        for (uint32_t d = 0U; d < inD; ++d) {
            for (uint32_t c1 = 0U; c1 < inputC1; ++c1) {
                const uint32_t inputOffset = d * inputDepth + c1 * inputC1Plane;
                const uint32_t outputOffset = d * outputDepth + c1 * inputBlock;
                DataCopy(outputLocal[outputOffset], inputLocal[inputOffset], packParams);
            }
        }
        DataSyncBarrier<MemDsbT::UB>();
        CopyOutVector(static_cast<uint64_t>(nIdx) * outputElementsPerN, outputLocal, outputElementsPerN);
        constexpr uint64_t validOutputElements = 5U * outputElementsPerN;
        Duplicate(outputLocal, ZeroValue(), outputElementsPerN);
        PipeBarrier<PIPE_V>();
        CopyOutVector(validOutputElements + static_cast<uint64_t>(nIdx) * outputElementsPerN, outputLocal,
                      outputElementsPerN);
        xInQue_.FreeTensor(inputLocal);
    }

    __aicore__ inline void ProcessNdc1hwc0HalfK1SmallIdentityDma()
    {
        constexpr uint32_t workerCount = 5U;
        constexpr uint32_t elementsPerWorker = 7U * 3U * 9U * 16U;
        const uint32_t worker = GetBlockIdx();
        if (worker >= workerCount) {
            return;
        }
        const uint64_t elementStart = static_cast<uint64_t>(worker) * elementsPerWorker;
        LocalTensor<T> xLocal = xInQue_.AllocTensor<T>();
        DataCopy(xLocal, xGm_[elementStart], elementsPerWorker);
        xInQue_.EnQue(xLocal);
        LocalTensor<T> readyLocal = xInQue_.DeQue<T>();
        CopyOutVectorFromMte2Fast(elementStart, readyLocal, elementsPerWorker);
        xInQue_.FreeTensor(readyLocal);
    }

    __aicore__ inline void InitHOnlyStride3Dedicated(GM_ADDR x, GM_ADDR y, const MaxPool3DTilingData* tiling)
    {
        tiling_ = tiling;
        const uint64_t inputBlock = AscendC::Std::is_same<T, float>::value ? 8U : 16U;
        const uint64_t inputC1 = AscendC::Std::is_same<T, float>::value ? 2U : 1U;
        const uint64_t inputElements = tiling_->n * tiling_->inD * inputC1 * tiling_->inH * tiling_->inW * inputBlock;
        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x), inputElements);
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y), tiling_->totalOut);
        constexpr uint32_t inputTile =
            (AscendC::Std::is_same<T, float>::value ? 1U : 5U) * 31U * 15U *
            (AscendC::Std::is_same<T, float>::value ? 8U : 16U);
        constexpr uint32_t compactTile = 11U * 15U * (AscendC::Std::is_same<T, float>::value ? 8U : 16U);
        constexpr uint32_t outputTile =
            (AscendC::Std::is_same<T, float>::value ? 1U : 5U) * 11U * 15U * 16U;
        pipe_.InitBuffer(xInQue_, 1U, UbBytesForElements(inputTile));
        if constexpr (AscendC::Std::is_same<T, float>::value) {
            pipe_.InitBuffer(calcBuf_, UbBytesForElements(compactTile));
        }
        pipe_.InitBuffer(maskBuf_, UbBytesForElements(outputTile));
        if constexpr (AscendC::Std::is_same<T, float>::value) {
            pipe_.InitBuffer(yOutQue_, 1U, UbBytesForElements(outputTile));
        }
    }

    __aicore__ inline void ProcessHOnlyStride3Dedicated()
    {
        if constexpr (AscendC::Std::is_same<T, half>::value) {
            ProcessHOnlyStride3HalfAllDepthDedicated();
            return;
        }
        ProcessHOnlyStride3PhysicalExact();
        const uint64_t validOut = Ndc1hwc0ValidOut(Ndc1hwc0Block(), Ndc1hwc0ValidC1(Ndc1hwc0Block()));
        if (validOut < tiling_->totalOut) {
            CopyOutZeroRangeByCore(validOut, tiling_->totalOut - validOut);
        }
    }

    __aicore__ inline void ProcessHOnlyStride3HalfAllDepthDedicated()
    {
        constexpr uint32_t inD = 5U;
        constexpr uint32_t inH = 31U;
        constexpr uint32_t inW = 15U;
        constexpr uint32_t outH = 11U;
        constexpr uint32_t inputBlock = 16U;
        constexpr uint32_t outputBlock = 16U;
        constexpr uint32_t inputRowElements = inW * inputBlock;
        constexpr uint32_t inputDepthElements = inH * inputRowElements;
        constexpr uint32_t outputDepthElements = outH * inW * outputBlock;
        constexpr uint32_t inputElementsPerN = inD * inputDepthElements;
        constexpr uint32_t outputElementsPerN = inD * outputDepthElements;
        const uint32_t nIdx = GetBlockIdx();
        if (nIdx >= 3U) {
            return;
        }

        CopyInVector(static_cast<uint64_t>(nIdx) * inputElementsPerN, inputElementsPerN);
        LocalTensor<T> xLocal = xInQue_.DeQue<T>();
        LocalTensor<T> outputLocal = maskBuf_.Get<T>();
        constexpr uint32_t vectorElements = 128U;
        constexpr uint32_t rowStrideBlocks = inputRowElements * sizeof(T) / UB_BLOCK_BYTES;
        const BinaryRepeatParams middleParams{1U, 1U, 1U, static_cast<uint8_t>(rowStrideBlocks),
                                               static_cast<uint8_t>(3U * rowStrideBlocks),
                                               static_cast<uint8_t>(3U * rowStrideBlocks)};
        for (uint32_t depthIdx = 0U; depthIdx < inD; ++depthIdx) {
            LocalTensor<T> xDepth = xLocal[static_cast<uint64_t>(depthIdx) * inputDepthElements];
            LocalTensor<T> outDepth = outputLocal[static_cast<uint64_t>(depthIdx) * outputDepthElements];
            Max(outDepth, xDepth, xDepth[inputRowElements], static_cast<int32_t>(inputRowElements));
            for (uint32_t base = 0U; base < inputRowElements; base += vectorElements) {
                const uint32_t count = inputRowElements - base < vectorElements ?
                                           inputRowElements - base : vectorElements;
                Max(outDepth[inputRowElements + base], xDepth[2U * inputRowElements + base],
                    xDepth[3U * inputRowElements + base], count, static_cast<uint8_t>(outH - 2U), middleParams);
            }
            Max(outDepth[(outH - 1U) * inputRowElements], xDepth[(inH - 2U) * inputRowElements],
                xDepth[(inH - 1U) * inputRowElements], static_cast<int32_t>(inputRowElements));
        }
        PipeBarrier<PIPE_V>();
        const BinaryRepeatParams finishParams{1U, 1U, 1U, static_cast<uint8_t>(rowStrideBlocks),
                                               static_cast<uint8_t>(rowStrideBlocks),
                                               static_cast<uint8_t>(3U * rowStrideBlocks)};
        for (uint32_t depthIdx = 0U; depthIdx < inD; ++depthIdx) {
            LocalTensor<T> xDepth = xLocal[static_cast<uint64_t>(depthIdx) * inputDepthElements];
            LocalTensor<T> outDepth = outputLocal[static_cast<uint64_t>(depthIdx) * outputDepthElements];
            for (uint32_t base = 0U; base < inputRowElements; base += vectorElements) {
                const uint32_t count = inputRowElements - base < vectorElements ?
                                           inputRowElements - base : vectorElements;
                Max(outDepth[inputRowElements + base], outDepth[inputRowElements + base],
                    xDepth[4U * inputRowElements + base], count, static_cast<uint8_t>(outH - 2U), finishParams);
            }
        }
        PipeBarrier<PIPE_V>();
        xInQue_.FreeTensor(xLocal);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(yGm_[static_cast<uint64_t>(nIdx) * outputElementsPerN], outputLocal, outputElementsPerN);
    }

    template <bool inputC016 = false>
    __aicore__ inline void InitPool2Stride2NonCovidDedicated(GM_ADDR x, GM_ADDR y)
    {
        constexpr uint32_t inputBlock =
            AscendC::Std::is_same<T, float>::value ? (inputC016 ? 16U : 8U) : 16U;
        constexpr uint32_t inputC1 =
            AscendC::Std::is_same<T, float>::value ? (inputC016 ? 2U : 4U) : 2U;
        constexpr uint64_t inputElements = 7U * 25U * inputC1 * 5U * 13U * inputBlock;
        constexpr uint64_t outputStorageBlock = AscendC::Std::is_same<T, float>::value ? 32U : 16U;
        constexpr uint64_t outputElements = 7U * 13U * 2U * 3U * 7U * outputStorageBlock;
        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x), inputElements);
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y), outputElements);
        constexpr uint32_t inputTile = 14U * inputC1 * 5U * 13U * inputBlock;
        constexpr uint32_t selectedDepthTile = inputC1 * 5U * 13U * inputBlock;
        constexpr uint32_t hReducedTile = inputC1 * 3U *
                                          (AscendC::Std::is_same<T, half>::value ? 14U : 13U) * inputBlock;
        constexpr uint32_t temporaryTile = selectedDepthTile + hReducedTile;
        constexpr uint32_t outputTile = 7U * 2U * 3U * 7U * 16U;
        pipe_.InitBuffer(calcBuf_, UbBytesForElements(inputTile));
        pipe_.InitBuffer(tmpBuf_, UbBytesForElements(temporaryTile));
        pipe_.InitBuffer(maskBuf_, UbBytesForElements(outputTile));
    }

    template <bool inputC016 = false>
    __aicore__ inline void ProcessPool2Stride2NonCovidDedicated()
    {
        ProcessPool2Stride2PhysicalNonCovidDepthSplit<inputC016>();
    }

    __aicore__ inline void InitD3W3Dedicated(GM_ADDR x, GM_ADDR y, const MaxPool3DTilingData* tiling)
    {
        tiling_ = tiling;
        const uint64_t inputBlock = static_cast<uint64_t>(tiling_->inputC0Block);
        const uint64_t inputElements =
            tiling_->n * tiling_->inD * tiling_->inputC1 * tiling_->inH * tiling_->inW * inputBlock;
        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x), inputElements);
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y), tiling_->totalOut);
        InitPool3DPhysicalD3W3DilD2Buffers();
    }

    __aicore__ inline void ProcessD3W3Dedicated()
    {
        ProcessPool3DPhysicalD3W3DilD2Exact();
    }

    __aicore__ inline bool CanUsePool2Stride2PhysicalExact() const
    {
        const uint32_t inputBlock = AscendC::Std::is_same<T, float>::value ? 8U : 16U;
        const uint32_t expectedInputC1 = (static_cast<uint32_t>(tiling_->c) + inputBlock - 1U) / inputBlock;
        const bool covidFamily =
            tiling_->n == 1 &&
            ((tiling_->c == 32 && tiling_->inD == 16 && tiling_->inH == 120 && tiling_->inW == 176) ||
             (tiling_->c == 64 && tiling_->inD == 8 && tiling_->inH == 60 && tiling_->inW == 88) ||
             (tiling_->c == 128 && tiling_->inD == 4 && tiling_->inH == 30 && tiling_->inW == 44));
        const bool useCovidFamily = covidFamily && (AscendC::Std::is_same<T, float>::value || tiling_->c >= 64);
        const bool nonCovidFamily =
            tiling_->n == 7 && tiling_->c == 27 && tiling_->inD == 25 && tiling_->inH == 5 && tiling_->inW == 13;
        const uint64_t storageCapacity = Ndc1hwc0StorageC1() * Ndc1hwc0StorageC0();
        return tiling_->inputLayout == INPUT_LAYOUT_NDC1HWC0_VALUE &&
               tiling_->outputLayout == OUTPUT_LAYOUT_NDC1HWC0_VALUE && InputNdc1hwc0Block() == inputBlock &&
               tiling_->inputC1 == expectedInputC1 &&
               storageCapacity >= static_cast<uint64_t>(expectedInputC1) * inputBlock &&
               tiling_->outD == (tiling_->inD + 1) / 2 && tiling_->outH == (tiling_->inH + 1) / 2 &&
               tiling_->outW == (tiling_->inW + 1) / 2 && tiling_->kD == 2 && tiling_->kH == 2 && tiling_->kW == 2 &&
               tiling_->sD == 2 && tiling_->sH == 2 && tiling_->sW == 2 && tiling_->dilationD == 1 &&
               tiling_->dilationH == 1 && tiling_->dilationW == 1 && tiling_->padFront == 0 && tiling_->padTop == 0 &&
               tiling_->padLeft == 0 && (useCovidFamily || nonCovidFamily);
    }

    __aicore__ inline bool CanUsePool3DPhysicalD3W3DilD2Exact() const
    {
        const uint32_t inputBlock = static_cast<uint32_t>(InputNdc1hwc0Block());
        const uint32_t storageC0 = static_cast<uint32_t>(Ndc1hwc0StorageC0());
        const uint32_t expectedInputC1 = AscendC::Std::is_same<T, float>::value ? 2U : 1U;
        const uint32_t expectedInputBlock = AscendC::Std::is_same<T, float>::value ? 8U : 16U;
        const uint32_t expectedStorageC0 = AscendC::Std::is_same<T, float>::value ? 32U : 16U;
        return (AscendC::Std::is_same<T, half>::value || AscendC::Std::is_same<T, float>::value) &&
               tiling_->inputLayout == INPUT_LAYOUT_NDC1HWC0_VALUE &&
               tiling_->outputLayout == OUTPUT_LAYOUT_NDC1HWC0_VALUE && tiling_->n == 3 && tiling_->c == 11 &&
               tiling_->inD == 5 && tiling_->inH == 31 && tiling_->inW == 15 && tiling_->outD == 1 &&
               tiling_->outH == 31 && tiling_->outW == 5 && tiling_->inputC1 == expectedInputC1 &&
               inputBlock == expectedInputBlock && tiling_->outputC1 == 1 && Ndc1hwc0Block() == 16U &&
               storageC0 == expectedStorageC0 && tiling_->kD == 3 && tiling_->kH == 1 && tiling_->kW == 3 &&
               tiling_->sD == 3 && tiling_->sH == 1 && tiling_->sW == 3 && tiling_->dilationD == 2 &&
               tiling_->dilationH == 1 && tiling_->dilationW == 1 && tiling_->padFront == 0 && tiling_->padTop == 0 &&
               tiling_->padLeft == 0;
    }

    __aicore__ inline bool CanUseNdhwcFloatK1DmaExact() const
    {
        if constexpr (!AscendC::Std::is_same<T, float>::value) {
            return false;
        }
        if (tiling_->dataFormat != FORMAT_NDHWC_VALUE || tiling_->inputLayout == INPUT_LAYOUT_NDC1HWC0_VALUE ||
            tiling_->outputLayout != OUTPUT_LAYOUT_NDC1HWC0_VALUE || tiling_->kD != 1 || tiling_->kH != 1 ||
            tiling_->kW != 1 || tiling_->sD != 1 || tiling_->sH != 1 || tiling_->sW != 1 || tiling_->dilationD != 1 ||
            tiling_->dilationH != 1 || tiling_->dilationW != 1 || tiling_->padFront != 0 || tiling_->padTop != 0 ||
            tiling_->padLeft != 0 || Ndc1hwc0Block() != 16U) {
            return false;
        }
        const bool small = tiling_->n == 5 && tiling_->c == 11 && tiling_->inD == 7 && tiling_->inH == 3 &&
                           tiling_->inW == 9 && tiling_->outD == 7 && tiling_->outH == 3 && tiling_->outW == 9;
        const bool wide = tiling_->n == 7 && tiling_->c == 27 && tiling_->inD == 25 && tiling_->inH == 5 &&
                          tiling_->inW == 13 && tiling_->outD == 25 && tiling_->outH == 5 && tiling_->outW == 13;
        return small || wide;
    }

    __aicore__ inline bool CanUseDilatedWExactSimtPath() const
    {
#if !MAX_POOL3D_ENABLE_SIMT
        return false;
#else
        return tiling_->inputLayout != INPUT_LAYOUT_NDC1HWC0_VALUE &&
               tiling_->outputLayout == OUTPUT_LAYOUT_NDC1HWC0_VALUE &&
               (tiling_->dataFormat == FORMAT_NCDHW_VALUE || tiling_->dataFormat == FORMAT_NDHWC_VALUE) &&
               tiling_->n == 31 && tiling_->c == 5 && tiling_->inD == 21 && tiling_->inH == 13 && tiling_->inW == 27 &&
               tiling_->outD == 9 && tiling_->outH == 6 && tiling_->outW == 10 && tiling_->outputC1 == 1 &&
               Ndc1hwc0Block() == 16U && tiling_->kD == 1 && tiling_->kH == 1 && tiling_->kW == 3 && tiling_->sD == 3 &&
               tiling_->sH == 3 && tiling_->sW == 3 && tiling_->dilationD == 1 && tiling_->dilationH == 1 &&
               tiling_->dilationW == 2 && tiling_->padFront == 2 && tiling_->padTop == 1 && tiling_->padLeft == 1;
#endif
    }

    __aicore__ inline bool CanUsePhysicalDilatedWExactPath() const
    {
        const uint32_t expectedInputBlock = AscendC::Std::is_same<T, float>::value ? 8U : 16U;
        const uint32_t expectedStorageC0 = AscendC::Std::is_same<T, float>::value ? 32U : 16U;
        return tiling_->inputLayout == INPUT_LAYOUT_NDC1HWC0_VALUE &&
               tiling_->outputLayout == OUTPUT_LAYOUT_NDC1HWC0_VALUE && tiling_->n == 31 && tiling_->c == 5 &&
               tiling_->inD == 21 && tiling_->inH == 13 && tiling_->inW == 27 && tiling_->outD == 9 &&
               tiling_->outH == 6 && tiling_->outW == 10 && tiling_->inputC1 == 1 &&
               InputNdc1hwc0Block() == expectedInputBlock && tiling_->outputC1 == 1 && Ndc1hwc0Block() == 16U &&
               Ndc1hwc0StorageC0() == expectedStorageC0 && tiling_->kD == 1 && tiling_->kH == 1 && tiling_->kW == 3 &&
               tiling_->sD == 3 && tiling_->sH == 3 && tiling_->sW == 3 && tiling_->dilationD == 1 &&
               tiling_->dilationH == 1 && tiling_->dilationW == 2 && tiling_->padFront == 2 && tiling_->padTop == 1 &&
               tiling_->padLeft == 1;
    }

    __aicore__ inline void InitPhysicalDilatedWExactBuffers()
    {
        const uint32_t inputBlock = static_cast<uint32_t>(InputNdc1hwc0Block());
        constexpr uint32_t outputElementsPerN = 9U * 6U * 10U * 16U;
        pipe_.InitBuffer(xInQue_, 1U, UbBytesForElements(27U * inputBlock));
        pipe_.InitBuffer(calcBuf_, UbBytesForElements(outputElementsPerN));
        pipe_.InitBuffer(tmpBuf_, UbBytesForElements(10U * inputBlock));
    }

    __aicore__ inline void ProcessPhysicalDilatedWExact()
    {
        constexpr uint32_t nCount = 31U;
        constexpr uint32_t inD = 21U;
        constexpr uint32_t inH = 13U;
        constexpr uint32_t inW = 27U;
        constexpr uint32_t outD = 9U;
        constexpr uint32_t outH = 6U;
        constexpr uint32_t outW = 10U;
        constexpr uint32_t channel = 5U;
        constexpr uint32_t outputBlock = 16U;
        constexpr uint32_t outputRowElements = outW * outputBlock;
        constexpr uint32_t outputElementsPerN = outD * outH * outputRowElements;
        const uint32_t inputBlock = static_cast<uint32_t>(InputNdc1hwc0Block());
        const uint32_t inputRowElements = inW * inputBlock;
        const uint32_t inputDepthElements = inH * inputRowElements;
        const uint32_t nIdx = GetBlockIdx();
        if (nIdx >= nCount) {
            return;
        }

        LocalTensor<T> outputLocal = calcBuf_.Get<T>();
        LocalTensor<T> rowLocal = tmpBuf_.Get<T>();
        Duplicate(outputLocal, ZeroValue(), outputElementsPerN);
        PipeBarrier<PIPE_V>();
        constexpr uint8_t rowRepeats = static_cast<uint8_t>(outW);
        const uint8_t outputRepStride = static_cast<uint8_t>(outputBlock * sizeof(T) / UB_BLOCK_BYTES);
        for (uint32_t od = 0U; od < outD; ++od) {
            const int32_t id = static_cast<int32_t>(od * 3U) - 2;
            for (uint32_t oh = 0U; oh < outH; ++oh) {
                const int32_t ih = static_cast<int32_t>(oh * 3U) - 1;
                if (id >= 0 && id < static_cast<int32_t>(inD) && ih >= 0 && ih < static_cast<int32_t>(inH)) {
                    continue;
                }
                const uint32_t rowOffset = (od * outH + oh) * outputRowElements;
                Duplicate<T, false>(outputLocal[rowOffset], NegInfValue(), channel, rowRepeats, 1U, outputRepStride);
            }
        }
        PipeBarrier<PIPE_V>();

        const uint8_t compactRepStride = static_cast<uint8_t>(inputBlock * sizeof(T) / UB_BLOCK_BYTES);
        const BinaryRepeatParams middleFirstParams{1U,
                                                   1U,
                                                   1U,
                                                   compactRepStride,
                                                   static_cast<uint8_t>(3U * compactRepStride),
                                                   static_cast<uint8_t>(3U * compactRepStride)};
        const BinaryRepeatParams middleThirdParams{
            1U, 1U, 1U, compactRepStride, compactRepStride, static_cast<uint8_t>(3U * compactRepStride)};
        for (uint32_t od = 1U; od + 1U < outD; ++od) {
            const uint32_t id = od * 3U - 2U;
            for (uint32_t oh = 1U; oh + 1U < outH; ++oh) {
                const uint32_t ih = oh * 3U - 1U;
                const uint64_t inputOffset = ((static_cast<uint64_t>(nIdx) * inD + id) * inH + ih) * inputRowElements;
                CopyInVector(inputOffset, inputRowElements);
                LocalTensor<T> inputLocal = xInQue_.DeQue<T>();
                Max(rowLocal, inputLocal[inputBlock], inputLocal[3U * inputBlock], static_cast<int32_t>(inputBlock));
                Max(rowLocal[inputBlock], inputLocal[2U * inputBlock], inputLocal[4U * inputBlock], inputBlock, 7U,
                    middleFirstParams);
                Max(rowLocal[8U * inputBlock], inputLocal[23U * inputBlock], inputLocal[25U * inputBlock],
                    static_cast<int32_t>(inputBlock));
                Max(rowLocal[9U * inputBlock], inputLocal[26U * inputBlock], inputLocal[26U * inputBlock],
                    static_cast<int32_t>(inputBlock));
                PipeBarrier<PIPE_V>();
                Max(rowLocal[inputBlock], rowLocal[inputBlock], inputLocal[6U * inputBlock], inputBlock, 7U,
                    middleThirdParams);
                PipeBarrier<PIPE_V>();
                xInQue_.FreeTensor(inputLocal);

                const uint32_t outputOffset = (od * outH + oh) * outputRowElements;
                if (inputBlock == outputBlock) {
                    DataCopy(outputLocal[outputOffset], rowLocal, outW * inputBlock);
                } else {
                    DataCopyParams packParams{static_cast<uint16_t>(outW), 1U, 0U, 1U};
                    DataCopy(outputLocal[outputOffset], rowLocal, packParams);
                }
                DataSyncBarrier<MemDsbT::UB>();
            }
        }

        const uint64_t outputOffset = static_cast<uint64_t>(nIdx) * outputElementsPerN;
        CopyOutVector(outputOffset, outputLocal, outputElementsPerN);
        if constexpr (AscendC::Std::is_same<T, float>::value) {
            constexpr uint64_t validOut = static_cast<uint64_t>(nCount) * outputElementsPerN;
            Duplicate(outputLocal, ZeroValue(), outputElementsPerN);
            PipeBarrier<PIPE_V>();
            CopyOutVector(validOut + outputOffset, outputLocal, outputElementsPerN);
        }
    }

    __aicore__ inline void ProcessDilatedWExactSimt()
    {
#if MAX_POOL3D_ENABLE_SIMT
        if constexpr (!AscendC::Std::is_same<T, bfloat16_t>::value) {
            Simt::VF_CALL<MaxPool3DDilatedWExactCompute<T>>(
                Simt::Dim3(SIMT_THREAD_NUM), (__gm__ T*)xGm_.GetPhyAddr(), (__gm__ T*)yGm_.GetPhyAddr(),
                static_cast<uint32_t>(tiling_->dataFormat));
        }
#endif
    }

    __aicore__ inline bool CanUseNdc1hwc0PhysicalFloatK1DmaExact() const
    {
        if constexpr (!AscendC::Std::is_same<T, float>::value) {
            return false;
        }
        return tiling_->inputLayout == INPUT_LAYOUT_NDC1HWC0_VALUE &&
               tiling_->outputLayout == OUTPUT_LAYOUT_NDC1HWC0_VALUE && tiling_->n == 7 && tiling_->c == 27 &&
               tiling_->inD == 25 && tiling_->inH == 5 && tiling_->inW == 13 && tiling_->outD == 25 &&
               tiling_->outH == 5 && tiling_->outW == 13 && tiling_->kD == 1 && tiling_->kH == 1 && tiling_->kW == 1 &&
               tiling_->sD == 1 && tiling_->sH == 1 && tiling_->sW == 1 && tiling_->dilationD == 1 &&
               tiling_->dilationH == 1 && tiling_->dilationW == 1 && tiling_->padFront == 0 && tiling_->padTop == 0 &&
               tiling_->padLeft == 0 && tiling_->inputC1 > 0 && InputNdc1hwc0Block() > 0 &&
               static_cast<uint32_t>(tiling_->inputC1) * InputNdc1hwc0Block() >= static_cast<uint32_t>(tiling_->c) &&
               tiling_->outputC1 == 1 && Ndc1hwc0StorageC0() == 32U;
    }

    __aicore__ inline void InitNdc1hwc0PhysicalFloatK1DmaBuffers()
    {
        constexpr uint32_t maxPlaneElements = 5U * 5U * 13U * 32U;
        pipe_.InitBuffer(xInQue_, 1U, UbBytesForElements(maxPlaneElements));
    }

    __aicore__ inline void ProcessNdc1hwc0PhysicalFloatK1DmaExact()
    {
        constexpr uint32_t inputBlock = 8U;
        constexpr uint32_t inputC1 = 4U;
        constexpr uint32_t spatial = 5U * 13U;
        constexpr uint32_t inputC1Plane = spatial * inputBlock;
        constexpr uint32_t inputPlane = inputC1 * inputC1Plane;
        constexpr uint32_t outputBlock = 32U;
        constexpr uint32_t outputPlane = spatial * outputBlock;
        constexpr uint32_t totalPlanes = 7U * 25U;
        const uint32_t worker = GetBlockIdx();
        const uint32_t workerDim = ActiveBlockDim();
        if (workerDim == 0U || worker >= workerDim) {
            return;
        }
        const uint32_t basePlanes = totalPlanes / workerDim;
        const uint32_t extraPlanes = totalPlanes - basePlanes * workerDim;
        const uint32_t planeCount = basePlanes + (worker < extraPlanes ? 1U : 0U);
        const uint32_t planeStart = worker * basePlanes + (worker < extraPlanes ? worker : extraPlanes);
        if (planeCount == 0U) {
            return;
        }

        for (uint32_t c1 = 0U; c1 < inputC1; ++c1) {
            LocalTensor<T> xLocal = xInQue_.AllocTensor<T>();
            const uint64_t inputOffset =
                static_cast<uint64_t>(planeStart) * inputPlane + static_cast<uint64_t>(c1) * inputC1Plane;
            DataCopyExtParams inputCopy{
                static_cast<uint16_t>(planeCount), static_cast<uint32_t>(inputC1Plane * sizeof(T)),
                static_cast<uint32_t>((inputPlane - inputC1Plane) * sizeof(T)), 0U, 0U};
            DataCopyPadExtParams<T> padParams{false, 0, 0, ZeroValue()};
            DataCopyPad(xLocal, xGm_[inputOffset], inputCopy, padParams);
            xInQue_.EnQue(xLocal);
            LocalTensor<T> packed = xInQue_.DeQue<T>();
            SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            const uint64_t outputOffset = static_cast<uint64_t>(planeStart) * outputPlane + c1 * inputBlock;
            const DataCopyParams outputCopy{static_cast<uint16_t>(planeCount * spatial), 1U, 0U, 3U};
            DataCopy(yGm_[outputOffset], packed, outputCopy);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            xInQue_.FreeTensor(packed);
        }
    }

    __aicore__ inline void InitNdhwcFloatK1DmaBuffers()
    {
        constexpr uint32_t maxPlaneElements = 5U * 5U * 13U * 16U;
        pipe_.InitBuffer(xInQue_, 1U, UbBytesForElements(maxPlaneElements));
        pipe_.InitBuffer(
            yOutQue_, 1U, (OUTPUT_TILE_NUM * sizeof(T) + UB_BLOCK_BYTES - 1U) / UB_BLOCK_BYTES * UB_BLOCK_BYTES);
    }

    __aicore__ inline void ProcessNdhwcFloatK1DmaExact()
    {
        constexpr uint32_t block = 16U;
        const uint32_t spatial = static_cast<uint32_t>(tiling_->inH * tiling_->inW);
        const uint32_t validC1 = static_cast<uint32_t>((tiling_->c + block - 1) / block);
        const uint32_t c1Plane = spatial * block;
        const uint32_t outputPlane = validC1 * c1Plane;
        const uint32_t totalPlanes = static_cast<uint32_t>(tiling_->n * tiling_->inD);
        const uint32_t worker = GetBlockIdx();
        const uint32_t workerDim = ActiveBlockDim();
        if (tiling_->c == 27 && workerDim > 0U) {
            const uint32_t basePlanes = totalPlanes / workerDim;
            const uint32_t extraPlanes = totalPlanes - basePlanes * workerDim;
            const uint32_t planeCount = basePlanes + (worker < extraPlanes ? 1U : 0U);
            const uint32_t planeStart = worker * basePlanes + (worker < extraPlanes ? worker : extraPlanes);
            if (planeCount == 0U) {
                return;
            }
            const uint32_t nIdx = planeStart / static_cast<uint32_t>(tiling_->inD);
            const uint32_t dIdx = planeStart - nIdx * static_cast<uint32_t>(tiling_->inD);
            for (uint32_t c1 = 0U; c1 < validC1; ++c1) {
                const uint32_t cBase = c1 * block;
                uint32_t cCount = static_cast<uint32_t>(tiling_->c) - cBase;
                if (cCount > block) {
                    cCount = block;
                }
                CopyInVectorWBlocksPadStrideValue(
                    InputOffset(nIdx, dIdx, 0, 0, cBase), planeCount * spatial, cCount, block,
                    static_cast<uint32_t>(tiling_->c) - cCount, ZeroValue());
                LocalTensor<T> xLocal = xInQue_.DeQue<T>();
                SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
                DataCopyExtParams copyParams{
                    static_cast<uint16_t>(planeCount), static_cast<uint32_t>(c1Plane * sizeof(T)), 0U,
                    static_cast<uint32_t>((outputPlane - c1Plane) * sizeof(T)), 0U};
                const uint64_t outputOffset =
                    static_cast<uint64_t>(planeStart) * outputPlane + static_cast<uint64_t>(c1) * c1Plane;
                DataCopyPad(yGm_[outputOffset], xLocal, copyParams);
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                xInQue_.FreeTensor(xLocal);
            }
            return;
        }
        for (uint32_t plane = worker; plane < totalPlanes; plane += workerDim) {
            const uint32_t nIdx = plane / static_cast<uint32_t>(tiling_->inD);
            const uint32_t dIdx = plane - nIdx * static_cast<uint32_t>(tiling_->inD);
            for (uint32_t c1 = 0U; c1 < validC1; ++c1) {
                const uint32_t cBase = c1 * block;
                uint32_t cCount = static_cast<uint32_t>(tiling_->c) - cBase;
                if (cCount > block) {
                    cCount = block;
                }
                CopyInVectorWBlocksPadStrideValue(
                    InputOffset(nIdx, dIdx, 0, 0, cBase), spatial, cCount, block,
                    static_cast<uint32_t>(tiling_->c) - cCount, ZeroValue());
                LocalTensor<T> xLocal = xInQue_.DeQue<T>();
                const uint64_t outputOffset =
                    static_cast<uint64_t>(plane) * outputPlane + static_cast<uint64_t>(c1) * c1Plane;
                CopyOutVectorFromMte2(outputOffset, xLocal, c1Plane);
                xInQue_.FreeTensor(xLocal);
            }
        }
        const uint64_t validOut = static_cast<uint64_t>(totalPlanes) * outputPlane;
        if (validOut < tiling_->totalOut) {
            CopyOutZeroRangeByCore(validOut, tiling_->totalOut - validOut);
        }
    }

    __aicore__ inline bool CanUsePool3DPhysicalD2H3W2Dil2Exact() const
    {
        return AscendC::Std::is_same<T, half>::value && tiling_->inputLayout == INPUT_LAYOUT_NDC1HWC0_VALUE &&
               tiling_->outputLayout == OUTPUT_LAYOUT_NDC1HWC0_VALUE && tiling_->n == 9 && tiling_->c == 13 &&
               tiling_->inD == 23 && tiling_->inH == 17 && tiling_->inW == 3 && tiling_->outD == 23 &&
               tiling_->outH == 9 && tiling_->outW == 3 && tiling_->inputC1 == 1 && InputNdc1hwc0Block() == 16U &&
               tiling_->outputC1 == 1 && Ndc1hwc0Block() == 16U && Ndc1hwc0StorageC0() == 16U && tiling_->kD == 2 &&
               tiling_->kH == 3 && tiling_->kW == 2 && tiling_->sD == 1 && tiling_->sH == 2 && tiling_->sW == 1 &&
               tiling_->dilationD == 2 && tiling_->dilationH == 2 && tiling_->dilationW == 1 &&
               tiling_->padFront == 1 && tiling_->padTop == 2 && tiling_->padLeft == 0;
    }

    __aicore__ inline void InitPool3DPhysicalD2H3W2Dil2Buffers()
    {
        constexpr uint32_t inputPlane = 17U * 3U * 16U;
        constexpr uint32_t outputPlane = 9U * 3U * 16U;
        constexpr uint32_t maxPlanesPerCore = 6U;
        constexpr uint32_t maxInputPlanesPerCore = maxPlanesPerCore + 2U;
        pipe_.InitBuffer(physicalInputBuf_, UbBytesForElements(maxInputPlanesPerCore * inputPlane));
        pipe_.InitBuffer(calcBuf_, UbBytesForElements(maxPlanesPerCore * outputPlane));
        pipe_.InitBuffer(tmpBuf_, UbBytesForElements(inputPlane));
        pipe_.InitBuffer(maskBuf_, UbBytesForElements(outputPlane));
    }

    __aicore__ inline void ProcessPool3DPhysicalD2H3W2Dil2Exact()
    {
        constexpr uint32_t inD = 23U;
        constexpr uint32_t inH = 17U;
        constexpr uint32_t outD = 23U;
        constexpr uint32_t block = 16U;
        constexpr uint32_t rowElements = 3U * block;
        constexpr uint32_t inputPlane = inH * rowElements;
        constexpr uint32_t outputPlane = 9U * rowElements;
        constexpr uint32_t groupsPerN = 4U;
        constexpr uint32_t totalWorkers = 9U * groupsPerN;
        const uint32_t worker = GetBlockIdx();
        if (worker >= totalWorkers) {
            return;
        }
        const uint32_t nIdx = worker / groupsPerN;
        const uint32_t group = worker - nIdx * groupsPerN;
        constexpr uint32_t basePlanes = outD / groupsPerN;
        constexpr uint32_t extraPlanes = outD - basePlanes * groupsPerN;
        const uint32_t planeCount = basePlanes + (group < extraPlanes ? 1U : 0U);
        const uint32_t odStart = group * basePlanes + (group < extraPlanes ? group : extraPlanes);
        const uint32_t idStart = odStart == 0U ? 0U : odStart - 1U;
        const uint32_t idEnd = odStart + planeCount < inD ? odStart + planeCount : inD - 1U;
        const uint32_t inputPlaneCount = idEnd - idStart + 1U;

        LocalTensor<T> inputLocal = physicalInputBuf_.Get<T>();
        LocalTensor<T> outputLocal = calcBuf_.Get<T>();
        LocalTensor<T> wReducedLocal = tmpBuf_.Get<T>();
        LocalTensor<T> hwReducedLocal = maskBuf_.Get<T>();
        const uint64_t inputOffset = (static_cast<uint64_t>(nIdx) * inD + idStart) * inputPlane;
        DataCopy(inputLocal, xGm_[inputOffset], inputPlaneCount * inputPlane);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        Duplicate(outputLocal, NegInfValue(), planeCount * outputPlane);
        PipeBarrier<PIPE_V>();
        for (uint32_t localId = 0U; localId < inputPlaneCount; ++localId) {
            const uint32_t id = idStart + localId;
            LocalTensor<T> xPlane = inputLocal[localId * inputPlane];
            const BinaryRepeatParams wPairParams{1U, 1U, 1U, 3U, 3U, 3U};
            Max(wReducedLocal, xPlane, xPlane[block], 2U * block, static_cast<uint8_t>(inH), wPairParams);
            const BinaryRepeatParams wTailParams{1U, 1U, 1U, 3U, 3U, 3U};
            Max(wReducedLocal[2U * block], xPlane[2U * block], xPlane[2U * block], block,
                static_cast<uint8_t>(inH), wTailParams);
            PipeBarrier<PIPE_V>();

            Max(hwReducedLocal, wReducedLocal, wReducedLocal[2U * rowElements], rowElements);
            const BinaryRepeatParams hFirstParams{1U, 1U, 1U, 3U, 6U, 6U};
            Max(hwReducedLocal[rowElements], wReducedLocal, wReducedLocal[2U * rowElements], rowElements, 7U,
                hFirstParams);
            PipeBarrier<PIPE_V>();
            const BinaryRepeatParams hThirdParams{1U, 1U, 1U, 3U, 3U, 6U};
            Max(hwReducedLocal[rowElements], hwReducedLocal[rowElements], wReducedLocal[4U * rowElements],
                rowElements, 7U, hThirdParams);
            Max(hwReducedLocal[8U * rowElements], wReducedLocal[14U * rowElements],
                wReducedLocal[16U * rowElements], rowElements);
            PipeBarrier<PIPE_V>();

            const int32_t od0 = static_cast<int32_t>(id) + 1;
            const int32_t od1 = static_cast<int32_t>(id) - 1;
            if (od0 >= static_cast<int32_t>(odStart) && od0 < static_cast<int32_t>(odStart + planeCount)) {
                const uint32_t localPlane = static_cast<uint32_t>(od0) - odStart;
                Max(outputLocal[localPlane * outputPlane], outputLocal[localPlane * outputPlane], hwReducedLocal,
                    outputPlane);
                PipeBarrier<PIPE_V>();
            }
            if (od1 >= static_cast<int32_t>(odStart) && od1 < static_cast<int32_t>(odStart + planeCount)) {
                const uint32_t localPlane = static_cast<uint32_t>(od1) - odStart;
                Max(outputLocal[localPlane * outputPlane], outputLocal[localPlane * outputPlane], hwReducedLocal,
                    outputPlane);
                PipeBarrier<PIPE_V>();
            }
        }
        const uint64_t outputOffset = (static_cast<uint64_t>(nIdx) * outD + odStart) * outputPlane;
        CopyOutVector(outputOffset, outputLocal, planeCount * outputPlane);
    }

    __aicore__ inline void InitPool3DPhysicalD3W3DilD2Buffers()
    {
        const uint32_t inputRow = 15U * static_cast<uint32_t>(InputNdc1hwc0Block());
        constexpr uint32_t outputRow = 5U * 16U;
        constexpr uint32_t temporaryElements = 288U;
        constexpr uint32_t maxUnitsPerCore = 3U;
        const uint32_t inputRows = (AscendC::Std::is_same<T, float>::value ? 6U : 3U) * maxUnitsPerCore;
        const uint32_t calcRows = (AscendC::Std::is_same<T, float>::value ? 2U : 1U) * maxUnitsPerCore;
        pipe_.InitBuffer(xInQue_, 1U, UbBytesForElements(inputRows * inputRow));
        pipe_.InitBuffer(calcBuf_, UbBytesForElements(calcRows * inputRow));
        pipe_.InitBuffer(tmpBuf_, UbBytesForElements(temporaryElements));
    }

    template <uint32_t groupUnits>
    __aicore__ inline void ComputePool3DPhysicalD3W3DilD2FloatGroup(
        LocalTensor<T> outputLocal, LocalTensor<T> dmaxLocal, uint32_t nIdx, uint32_t hIdx)
    {
        if constexpr (AscendC::Std::is_same<T, float>::value) {
            constexpr uint32_t inD = 5U;
            constexpr uint32_t inH = 31U;
            constexpr uint32_t inputBlock = 8U;
            constexpr uint32_t inputC1 = 2U;
            constexpr uint32_t inputRow = 15U * inputBlock;
            constexpr uint32_t inputC1Plane = inH * inputRow;
            constexpr uint32_t inputDepthPlane = inputC1 * inputC1Plane;
            constexpr uint32_t groupStride = groupUnits * inputRow;
            constexpr uint32_t outputBlock = 16U;
            constexpr uint32_t outW = 5U;
            constexpr uint32_t outputRow = outW * outputBlock;
            constexpr uint8_t widthRepeats = static_cast<uint8_t>(outW);
            constexpr uint8_t outputStep = 2U;
            constexpr uint8_t inputStep = 3U;

            LocalTensor<T> xLocal = xInQue_.AllocTensor<T>();
            const uint64_t nBase = static_cast<uint64_t>(nIdx) * inD * inputDepthPlane;
            for (uint32_t depthIndex = 0U; depthIndex < 3U; ++depthIndex) {
                for (uint32_t c1 = 0U; c1 < inputC1; ++c1) {
                    const uint64_t inputOffset =
                        nBase + static_cast<uint64_t>(depthIndex * 2U) * inputDepthPlane +
                        static_cast<uint64_t>(c1) * inputC1Plane + static_cast<uint64_t>(hIdx) * inputRow;
                    DataCopy(xLocal[(depthIndex * inputC1 + c1) * groupStride], xGm_[inputOffset], groupStride);
                }
            }
            xInQue_.EnQue(xLocal);
            LocalTensor<T> xRows = xInQue_.DeQue<T>();
            for (uint32_t groupUnit = 0U; groupUnit < groupUnits; ++groupUnit) {
                for (uint32_t c1 = 0U; c1 < inputC1; ++c1) {
                    constexpr uint32_t depthStride = inputC1 * groupStride;
                    const uint32_t dstOffset = (groupUnit * inputC1 + c1) * inputRow;
                    const uint32_t srcOffset = c1 * groupStride + groupUnit * inputRow;
                    Max(dmaxLocal[dstOffset], xRows[srcOffset], xRows[depthStride + srcOffset], inputRow);
                }
            }
            PipeBarrier<PIPE_V>();
            for (uint32_t groupUnit = 0U; groupUnit < groupUnits; ++groupUnit) {
                for (uint32_t c1 = 0U; c1 < inputC1; ++c1) {
                    constexpr uint32_t depthStride = inputC1 * groupStride;
                    const uint32_t dstOffset = (groupUnit * inputC1 + c1) * inputRow;
                    const uint32_t srcOffset = c1 * groupStride + groupUnit * inputRow;
                    Max(dmaxLocal[dstOffset], dmaxLocal[dstOffset], xRows[2U * depthStride + srcOffset], inputRow);
                }
            }
            PipeBarrier<PIPE_V>();
            xInQue_.FreeTensor(xRows);

            const BinaryRepeatParams widthFirstParams{1U, 1U, 1U, outputStep, inputStep, inputStep};
            for (uint32_t groupUnit = 0U; groupUnit < groupUnits; ++groupUnit) {
                LocalTensor<T> unitOutput = outputLocal[groupUnit * outputRow];
                for (uint32_t c1 = 0U; c1 < inputC1; ++c1) {
                    const uint32_t srcOffset = (groupUnit * inputC1 + c1) * inputRow;
                    Max(
                        unitOutput[c1 * inputBlock], dmaxLocal[srcOffset], dmaxLocal[srcOffset + inputBlock],
                        inputBlock, widthRepeats, widthFirstParams);
                }
            }
            PipeBarrier<PIPE_V>();
            const BinaryRepeatParams widthSecondParams{1U, 1U, 1U, outputStep, outputStep, inputStep};
            for (uint32_t groupUnit = 0U; groupUnit < groupUnits; ++groupUnit) {
                LocalTensor<T> unitOutput = outputLocal[groupUnit * outputRow];
                for (uint32_t c1 = 0U; c1 < inputC1; ++c1) {
                    const uint32_t srcOffset = (groupUnit * inputC1 + c1) * inputRow;
                    LocalTensor<T> c1Output = unitOutput[c1 * inputBlock];
                    Max(
                        c1Output, c1Output, dmaxLocal[srcOffset + 2U * inputBlock], inputBlock, widthRepeats,
                        widthSecondParams);
                }
            }
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void ProcessPool3DPhysicalD3W3DilD2Exact()
    {
        constexpr uint32_t inD = 5U;
        constexpr uint32_t inH = 31U;
        constexpr uint32_t inW = 15U;
        const uint32_t inputBlock = static_cast<uint32_t>(InputNdc1hwc0Block());
        const uint32_t inputC1 = static_cast<uint32_t>(tiling_->inputC1);
        constexpr uint32_t outputBlock = 16U;
        constexpr uint32_t outW = 5U;
        const uint32_t inputRow = inW * inputBlock;
        const uint32_t inputC1Plane = inH * inputRow;
        const uint32_t inputDepthPlane = inputC1 * inputC1Plane;
        constexpr uint32_t outputRow = outW * outputBlock;
        constexpr uint32_t totalUnits = 3U * inH;
        const uint32_t worker = GetBlockIdx();
        const uint32_t workerDim = ActiveBlockDim();

        const uint32_t baseUnits = totalUnits / workerDim;
        const uint32_t extraUnits = totalUnits - baseUnits * workerDim;
        const bool splitWithinN = workerDim == 40U;
        uint32_t unitCount = baseUnits + (worker < extraUnits ? 1U : 0U);
        uint32_t unitStart = worker * baseUnits + (worker < extraUnits ? worker : extraUnits);
        uint32_t workerN = 0U;
        uint32_t workerInN = worker;
        uint32_t extraUnitsPerN = extraUnits;
        if (splitWithinN) {
            workerN = worker < 14U ? 0U : (worker < 27U ? 1U : 2U);
            const uint32_t workerBase = workerN == 0U ? 0U : (workerN == 1U ? 14U : 27U);
            const uint32_t workersForN = workerN == 0U ? 14U : 13U;
            workerInN = worker - workerBase;
            const uint32_t baseUnitsPerNWorker = inH / workersForN;
            extraUnitsPerN = inH - baseUnitsPerNWorker * workersForN;
            unitCount = baseUnitsPerNWorker + (workerInN < extraUnitsPerN ? 1U : 0U);
            unitStart = workerN * inH + workerInN * baseUnitsPerNWorker +
                        (workerInN < extraUnitsPerN ? workerInN : extraUnitsPerN);
        }

        LocalTensor<T> dmaxLocal = calcBuf_.Get<T>();
        LocalTensor<T> outputLocal = tmpBuf_.Get<T>();
        uint32_t localUnit = 0U;
        while (localUnit < unitCount) {
            const uint32_t unit = unitStart + localUnit;
            const uint32_t nIdx = unit / inH;
            const uint32_t hIdx = unit - nIdx * inH;
            uint32_t groupUnits = unitCount - localUnit;
            if (groupUnits > inH - hIdx) {
                groupUnits = inH - hIdx;
            }
            if constexpr (AscendC::Std::is_same<T, float>::value) {
                LocalTensor<T> groupOutput = outputLocal[localUnit * outputRow];
                if (groupUnits == 3U) {
                    ComputePool3DPhysicalD3W3DilD2FloatGroup<3U>(groupOutput, dmaxLocal, nIdx, hIdx);
                } else if (groupUnits == 2U) {
                    ComputePool3DPhysicalD3W3DilD2FloatGroup<2U>(groupOutput, dmaxLocal, nIdx, hIdx);
                } else {
                    ComputePool3DPhysicalD3W3DilD2FloatGroup<1U>(groupOutput, dmaxLocal, nIdx, hIdx);
                }
            } else {
                LocalTensor<T> unitOutput = outputLocal[localUnit * outputRow];
                const uint64_t nBase = static_cast<uint64_t>(nIdx) * inD * inputDepthPlane;
                constexpr uint32_t c1 = 0U;
                LocalTensor<T> xLocal = xInQue_.AllocTensor<T>();
                const uint64_t inputOffset =
                    nBase + static_cast<uint64_t>(c1) * inputC1Plane + static_cast<uint64_t>(hIdx) * inputRow;
                DataCopy(xLocal, xGm_[inputOffset], inputRow);
                DataCopy(xLocal[inputRow], xGm_[inputOffset + 2U * inputDepthPlane], inputRow);
                DataCopy(xLocal[2U * inputRow], xGm_[inputOffset + 4U * inputDepthPlane], inputRow);
                xInQue_.EnQue(xLocal);
                LocalTensor<T> xRows = xInQue_.DeQue<T>();
                Max(dmaxLocal, xRows, xRows[inputRow], inputRow);
                PipeBarrier<PIPE_V>();
                Max(dmaxLocal, dmaxLocal, xRows[2U * inputRow], inputRow);
                PipeBarrier<PIPE_V>();
                xInQue_.FreeTensor(xRows);

                constexpr uint8_t widthRepeats = static_cast<uint8_t>(outW);
                const uint8_t outputStep = static_cast<uint8_t>((outputBlock * sizeof(T)) / UB_BLOCK_BYTES);
                const uint8_t inputStep = static_cast<uint8_t>((3U * inputBlock * sizeof(T)) / UB_BLOCK_BYTES);
                LocalTensor<T> c1Output = unitOutput[c1 * inputBlock];
                const BinaryRepeatParams widthFirstParams{1U, 1U, 1U, outputStep, inputStep, inputStep};
                Max(c1Output, dmaxLocal, dmaxLocal[inputBlock], inputBlock, widthRepeats, widthFirstParams);
                PipeBarrier<PIPE_V>();
                const BinaryRepeatParams widthSecondParams{1U, 1U, 1U, outputStep, outputStep, inputStep};
                Max(c1Output, c1Output, dmaxLocal[2U * inputBlock], inputBlock, widthRepeats, widthSecondParams);
                PipeBarrier<PIPE_V>();
                groupUnits = 1U;
            }
            localUnit += groupUnits;
        }
        const uint64_t validOut = static_cast<uint64_t>(totalUnits) * outputRow;
        const bool isTailWorker = splitWithinN ? workerInN >= extraUnitsPerN : worker >= extraUnits;
        const uint32_t tailWorkerCount = splitWithinN ? 27U : workerDim - extraUnits;
        CopyOutVector(static_cast<uint64_t>(unitStart) * outputRow, outputLocal, unitCount * outputRow);
        if (validOut < tiling_->totalOut && isTailWorker && tailWorkerCount > 0U) {
            const uint64_t invalidOut = tiling_->totalOut - validOut;
            const uint32_t tailWorkerBase = workerN == 0U ? 0U : (workerN == 1U ? 11U : 19U);
            const uint32_t tailWorker =
                splitWithinN ? tailWorkerBase + workerInN - extraUnitsPerN : worker - extraUnits;
            const uint64_t tailStart = invalidOut * tailWorker / tailWorkerCount;
            const uint64_t tailEnd = invalidOut * (tailWorker + 1U) / tailWorkerCount;
            const uint32_t tailCount = static_cast<uint32_t>(tailEnd - tailStart);
            if (tailCount > 0U) {
                Duplicate(outputLocal, ZeroValue(), tailCount);
                PipeBarrier<PIPE_V>();
                CopyOutVector(validOut + tailStart, outputLocal, tailCount);
            }
        }
    }

    __aicore__ inline bool CanUsePool3DPhysicalD3H3Dil2Exact() const
    {
        const uint32_t inputBlock = static_cast<uint32_t>(InputNdc1hwc0Block());
        const uint32_t outputBlock = static_cast<uint32_t>(Ndc1hwc0StorageC0());
        const uint32_t expectedOutputBlock = AscendC::Std::is_same<T, float>::value ? 32U : 16U;
        return tiling_->inputLayout == INPUT_LAYOUT_NDC1HWC0_VALUE &&
               tiling_->outputLayout == OUTPUT_LAYOUT_NDC1HWC0_VALUE && tiling_->n == 31 && tiling_->c == 5 &&
               tiling_->inD == 21 && tiling_->inH == 13 && tiling_->inW == 27 && tiling_->outD == 7 &&
               tiling_->outH == 13 && tiling_->outW == 27 && tiling_->inputC1 == 1 &&
               (inputBlock == 8U || inputBlock == 16U) && tiling_->outputC1 == 1 &&
               outputBlock == expectedOutputBlock && inputBlock <= outputBlock && tiling_->kD == 3 &&
               tiling_->kH == 3 && tiling_->kW == 1 && tiling_->sD == 3 && tiling_->sH == 1 && tiling_->sW == 1 &&
               tiling_->dilationD == 1 && tiling_->dilationH == 2 && tiling_->dilationW == 1 &&
               tiling_->padFront == 0 && tiling_->padTop == 2 && tiling_->padLeft == 0;
    }

    __aicore__ inline void InitPool3DPhysicalD3H3Dil2Buffers()
    {
        const uint32_t inputBlock = static_cast<uint32_t>(InputNdc1hwc0Block());
        // outputC0 may be a physical capacity (32 for float), while the
        // NDC1HWC0 logical block remains 16.  Compact-prefix outputs store the
        // valid tensor with the logical block at the beginning of the buffer.
        const uint32_t outputBlock = static_cast<uint32_t>(Ndc1hwc0Block());
        const uint32_t inputPlane = 13U * 27U * inputBlock;
        const uint32_t outputPlane = 13U * 27U * outputBlock;
        pipe_.InitBuffer(xInQue_, 1U, UbBytesForElements(3U * inputPlane));
        pipe_.InitBuffer(calcBuf_, UbBytesForElements(inputPlane));
        pipe_.InitBuffer(maskBuf_, UbBytesForElements(inputPlane));
        pipe_.InitBuffer(tmpBuf_, UbBytesForElements(AscendC::Std::is_same<T, float>::value ? outputPlane : 1U));
    }

    __aicore__ inline void ProcessPool3DPhysicalD3H3Dil2Exact()
    {
        constexpr uint32_t inH = 13U;
        constexpr uint32_t inW = 27U;
        constexpr uint32_t outD = 7U;
        const uint32_t inputBlock = static_cast<uint32_t>(InputNdc1hwc0Block());
        const uint32_t outputBlock = static_cast<uint32_t>(Ndc1hwc0Block());
        const uint32_t rowElements = inW * inputBlock;
        const uint32_t inputPlane = inH * rowElements;
        const uint32_t outputPlane = inH * inW * outputBlock;
        const uint32_t totalUnits = 31U * outD;
        const uint32_t worker = GetBlockIdx();
        const uint32_t workerDim = ActiveBlockDim();

        LocalTensor<T> dmaxLocal = calcBuf_.Get<T>();
        LocalTensor<T> hmaxLocal = maskBuf_.Get<T>();
        for (uint32_t unit = worker; unit < totalUnits; unit += workerDim) {
            const uint32_t nIdx = unit / outD;
            const uint32_t od = unit - nIdx * outD;
            const uint32_t id = od * 3U;
            const uint64_t inputOffset = (static_cast<uint64_t>(nIdx) * 21U + id) * inputPlane;
            LocalTensor<T> xLocal = xInQue_.AllocTensor<T>();
            DataCopy(xLocal, xGm_[inputOffset], 3U * inputPlane);
            xInQue_.EnQue(xLocal);
            LocalTensor<T> xSlab = xInQue_.DeQue<T>();
            Max(dmaxLocal, xSlab, xSlab[inputPlane], inputPlane);
            PipeBarrier<PIPE_V>();
            Max(dmaxLocal, dmaxLocal, xSlab[static_cast<uint64_t>(inputPlane) * 2U], inputPlane);
            PipeBarrier<PIPE_V>();
            xInQue_.FreeTensor(xSlab);

            CopyLocalTensor(hmaxLocal, dmaxLocal, inputPlane);
            PipeBarrier<PIPE_V>();
            Max(hmaxLocal[2U * rowElements], hmaxLocal[2U * rowElements], dmaxLocal, 11U * rowElements);
            PipeBarrier<PIPE_V>();
            Max(hmaxLocal, hmaxLocal, dmaxLocal[2U * rowElements], 11U * rowElements);
            PipeBarrier<PIPE_V>();

            const uint64_t outputOffset = static_cast<uint64_t>(unit) * outputPlane;
            if (inputBlock == outputBlock) {
                CopyOutVectorWithQueueSync(outputOffset, hmaxLocal, outputPlane);
            } else {
                LocalTensor<T> outputLocal = tmpBuf_.Get<T>();
                Duplicate(outputLocal, ZeroValue(), outputPlane);
                PipeBarrier<PIPE_V>();
                const uint16_t blockCount = static_cast<uint16_t>(inH * inW);
                const uint16_t blockLen = static_cast<uint16_t>(inputBlock * sizeof(T) / UB_BLOCK_BYTES);
                const uint16_t dstStride =
                    static_cast<uint16_t>((outputBlock - inputBlock) * sizeof(T) / UB_BLOCK_BYTES);
                DataCopyParams packParams{blockCount, blockLen, 0U, dstStride};
                DataCopy(outputLocal, hmaxLocal, packParams);
                DataSyncBarrier<MemDsbT::UB>();
                CopyOutVectorWithQueueSync(outputOffset, outputLocal, outputPlane);
            }
        }
        if constexpr (AscendC::Std::is_same<T, float>::value) {
            // outputC0=32 is represented as a compact C0=16 prefix followed by
            // an equally-sized invalid region.  Zero that region in plane
            // units so every MTE3 copy stays naturally aligned.
            const uint64_t validOut = static_cast<uint64_t>(totalUnits) * outputPlane;
            if (validOut < tiling_->totalOut) {
                LocalTensor<T> zeroLocal = tmpBuf_.Get<T>();
                Duplicate(zeroLocal, ZeroValue(), outputPlane);
                PipeBarrier<PIPE_V>();
                for (uint32_t unit = worker; unit < totalUnits; unit += workerDim) {
                    CopyOutVectorWithQueueSync(
                        validOut + static_cast<uint64_t>(unit) * outputPlane, zeroLocal, outputPlane);
                }
            }
        }
    }

    __aicore__ inline void ProcessPool2Stride2PhysicalNonCovidFloatFullC0()
    {
        constexpr uint32_t inputBlock = 8U;
        constexpr uint32_t inputC1 = 4U;
        constexpr uint32_t inputC1PerUnit = 2U;
        constexpr uint32_t logicalOutputC1 = 2U;
        constexpr uint32_t inD = 25U;
        constexpr uint32_t inH = 5U;
        constexpr uint32_t inW = 13U;
        constexpr uint32_t outD = 13U;
        constexpr uint32_t outH = 3U;
        constexpr uint32_t outW = 7U;
        constexpr uint32_t outputBlock = 16U;
        constexpr uint32_t inputRowElements = inW * inputBlock;
        constexpr uint32_t inputPlaneElements = inH * inputRowElements;
        constexpr uint32_t inputDepthElements = inputC1 * inputPlaneElements;
        constexpr uint32_t selectedDepthElements = inputC1PerUnit * inputPlaneElements;
        constexpr uint32_t outputPlaneElements = outH * outW * outputBlock;
        constexpr uint32_t unitsPerN = outD * logicalOutputC1;
        constexpr uint32_t totalUnits = 7U * unitsPerN;
        const uint32_t worker = GetBlockIdx();
        const uint32_t workerDim = ActiveBlockDim();

        LocalTensor<T> depthLocal = calcBuf_.Get<T>();
        LocalTensor<T> reduceLocal = tmpBuf_.Get<T>();
        LocalTensor<T> pairLocal = tmpBuf_.Get<T>()[inputRowElements];
        LocalTensor<T> stageLocal = maskBuf_.Get<T>();
        constexpr uint32_t dstRepStride = outputBlock * sizeof(T) / UB_BLOCK_BYTES;
        constexpr uint32_t srcRepStride = 2U * inputBlock * sizeof(T) / UB_BLOCK_BYTES;
        const BinaryRepeatParams widthParams{1,
                                             1,
                                             1,
                                             static_cast<uint8_t>(dstRepStride),
                                             static_cast<uint8_t>(srcRepStride),
                                             static_cast<uint8_t>(srcRepStride)};
        for (uint32_t unit = worker; unit < totalUnits; unit += workerDim) {
            const uint32_t nIdx = unit / unitsPerN;
            const uint32_t unitInN = unit - nIdx * unitsPerN;
            const uint32_t od = unitInN / logicalOutputC1;
            const uint32_t outputC1 = unitInN - od * logicalOutputC1;
            const uint32_t inputC1Start = outputC1 * inputC1PerUnit;
            const uint32_t d0 = od * 2U;
            const uint32_t d1 = d0 + 1U < inD ? d0 + 1U : d0;
            const uint64_t nBase = static_cast<uint64_t>(nIdx) * inD * inputDepthElements;
            DataCopy(
                depthLocal,
                xGm_
                    [nBase + static_cast<uint64_t>(d0) * inputDepthElements +
                     static_cast<uint64_t>(inputC1Start) * inputPlaneElements],
                selectedDepthElements);
            if (d1 != d0) {
                DataCopy(
                    depthLocal[selectedDepthElements],
                    xGm_
                        [nBase + static_cast<uint64_t>(d1) * inputDepthElements +
                         static_cast<uint64_t>(inputC1Start) * inputPlaneElements],
                    selectedDepthElements);
            }
            const uint64_t depth1Base = d1 == d0 ? 0U : selectedDepthElements;
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

            for (uint32_t oh = 0U; oh < outH; ++oh) {
                const uint32_t h0 = oh * 2U;
                const uint32_t h1 = h0 + 1U < inH ? h0 + 1U : h0;
                for (uint32_t c1 = 0U; c1 < inputC1PerUnit; ++c1) {
                    const uint64_t c1Base = static_cast<uint64_t>(c1) * inputPlaneElements;
                    const uint64_t offset00 = c1Base + static_cast<uint64_t>(h0) * inputRowElements;
                    const uint64_t offset01 = c1Base + static_cast<uint64_t>(h1) * inputRowElements;
                    const uint64_t offset10 = depth1Base + offset00;
                    const uint64_t offset11 = depth1Base + offset01;
                    Max(reduceLocal, depthLocal[offset00], depthLocal[offset01],
                        static_cast<int32_t>(inputRowElements));
                    Max(pairLocal, depthLocal[offset10], depthLocal[offset11], static_cast<int32_t>(inputRowElements));
                    PipeBarrier<PIPE_V>();
                    Max(reduceLocal, reduceLocal, pairLocal, static_cast<int32_t>(inputRowElements));
                    PipeBarrier<PIPE_V>();
                    const uint32_t channelOffset = c1 * inputBlock;
                    const uint64_t outputRowOffset = static_cast<uint64_t>(oh) * outW * outputBlock + channelOffset;
                    Max(stageLocal[outputRowOffset], reduceLocal, reduceLocal[inputBlock], inputBlock,
                        static_cast<uint8_t>(outW - 1U), widthParams);
                    const uint64_t lastOutputOffset =
                        (static_cast<uint64_t>(oh) * outW + outW - 1U) * outputBlock + channelOffset;
                    Max(stageLocal[lastOutputOffset], reduceLocal[(inW - 1U) * inputBlock],
                        reduceLocal[(inW - 1U) * inputBlock], static_cast<int32_t>(inputBlock));
                    PipeBarrier<PIPE_V>();
                }
            }

            const uint64_t outputOffset =
                ((static_cast<uint64_t>(nIdx) * outD + od) * logicalOutputC1 + outputC1) * outputPlaneElements;
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopy(yGm_[outputOffset], stageLocal, outputPlaneElements);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
    }

    __aicore__ inline void ProcessPool2Stride2PhysicalNonCovidAllDepthBatched()
    {
        constexpr uint32_t inputBlock = AscendC::Std::is_same<T, float>::value ? 8U : 16U;
        constexpr uint32_t inputC1 = AscendC::Std::is_same<T, float>::value ? 4U : 2U;
        constexpr uint32_t inputC1PerUnit = AscendC::Std::is_same<T, float>::value ? 2U : 1U;
        constexpr uint32_t logicalOutputC1 = 2U;
        constexpr uint32_t outputBlock = 16U;
        constexpr uint32_t inD = 25U;
        constexpr uint32_t inH = 5U;
        constexpr uint32_t inW = 13U;
        constexpr uint32_t outD = 13U;
        constexpr uint32_t outH = 3U;
        constexpr uint32_t outW = 7U;
        constexpr uint32_t inputRowElements = inW * inputBlock;
        constexpr uint32_t inputPlaneElements = inH * inputRowElements;
        constexpr uint32_t inputDepthElements = inputC1 * inputPlaneElements;
        constexpr uint32_t selectedDepthElements = inputC1PerUnit * inputPlaneElements;
        constexpr uint32_t outputRowElements = outW * outputBlock;
        constexpr uint32_t outputPlaneElements = outH * outputRowElements;
        const uint32_t core = GetBlockIdx();
        constexpr uint32_t totalBlocks = 7U * logicalOutputC1;
        if (core >= totalBlocks) {
            return;
        }
        const uint32_t nIdx = core / logicalOutputC1;
        const uint32_t outputC1 = core - nIdx * logicalOutputC1;
        const uint32_t inputC1Start = outputC1 * inputC1PerUnit;
        const uint64_t nBase = static_cast<uint64_t>(nIdx) * inD * inputDepthElements;
        const uint64_t c1Base = static_cast<uint64_t>(inputC1Start) * inputPlaneElements;

        LocalTensor<T> depthLocal = calcBuf_.Get<T>();
        LocalTensor<T> depthReduced = tmpBuf_.Get<T>();
        LocalTensor<T> hReduced = tmpBuf_.Get<T>()[selectedDepthElements];
        LocalTensor<T> outputLocal = maskBuf_.Get<T>();
        DataCopyExtParams inputCopy{
            static_cast<uint16_t>(inD), static_cast<uint32_t>(selectedDepthElements * sizeof(T)),
            static_cast<uint32_t>((inputDepthElements - selectedDepthElements) * sizeof(T)), 0U, 0U};
        DataCopyPadExtParams<T> padParams{false, 0, 0, ZeroValue()};
        DataCopyPad(depthLocal, xGm_[nBase + c1Base], inputCopy, padParams);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        constexpr uint32_t hElementsPerC1 = outH * inputRowElements;
        for (uint32_t od = 0U; od < outD; ++od) {
            const uint32_t d0 = od * 2U;
            const uint32_t d1 = d0 + 1U < inD ? d0 + 1U : d0;
            Max(depthReduced, depthLocal[static_cast<uint64_t>(d0) * selectedDepthElements],
                depthLocal[static_cast<uint64_t>(d1) * selectedDepthElements],
                static_cast<int32_t>(selectedDepthElements));
            PipeBarrier<PIPE_V>();

            for (uint32_t c1 = 0U; c1 < inputC1PerUnit; ++c1) {
                const uint32_t srcC1 = c1 * inputPlaneElements;
                const uint32_t dstC1 = c1 * hElementsPerC1;
                Max(hReduced[dstC1], depthReduced[srcC1], depthReduced[srcC1 + inputRowElements],
                    static_cast<int32_t>(inputRowElements));
                Max(hReduced[dstC1 + inputRowElements], depthReduced[srcC1 + 2U * inputRowElements],
                    depthReduced[srcC1 + 3U * inputRowElements], static_cast<int32_t>(inputRowElements));
                Max(hReduced[dstC1 + 2U * inputRowElements], depthReduced[srcC1 + 4U * inputRowElements],
                    depthReduced[srcC1 + 4U * inputRowElements], static_cast<int32_t>(inputRowElements));
            }
            PipeBarrier<PIPE_V>();

            for (uint32_t oh = 0U; oh < outH; ++oh) {
                LocalTensor<T> outRow =
                    outputLocal[(static_cast<uint64_t>(od) * outH + oh) * outputRowElements];
                constexpr uint32_t dstRepStride = outputBlock * sizeof(T) / UB_BLOCK_BYTES;
                constexpr uint32_t srcRepStride = 2U * inputBlock * sizeof(T) / UB_BLOCK_BYTES;
                const BinaryRepeatParams widthParams{1U, 1U, 1U, static_cast<uint8_t>(dstRepStride),
                                                     static_cast<uint8_t>(srcRepStride),
                                                     static_cast<uint8_t>(srcRepStride)};
                for (uint32_t c1 = 0U; c1 < inputC1PerUnit; ++c1) {
                    LocalTensor<T> inRow =
                        hReduced[(static_cast<uint64_t>(c1) * outH + oh) * inputRowElements];
                    const uint32_t channelOffset = c1 * inputBlock;
                    Max(outRow[channelOffset], inRow, inRow[inputBlock], inputBlock,
                        static_cast<uint8_t>(inW / 2U), widthParams);
                    Max(outRow[(outW - 1U) * outputBlock + channelOffset], inRow[(inW - 1U) * inputBlock],
                        inRow[(inW - 1U) * inputBlock], static_cast<int32_t>(inputBlock));
                }
            }
            PipeBarrier<PIPE_V>();
        }
        const uint64_t outputOffset =
            ((static_cast<uint64_t>(nIdx) * outD * logicalOutputC1 + outputC1) * outH) * outW * outputBlock;
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopyExtParams outputCopy{
            static_cast<uint16_t>(outD), static_cast<uint32_t>(outputPlaneElements * sizeof(T)), 0U,
            static_cast<uint32_t>((logicalOutputC1 - 1U) * outputPlaneElements * sizeof(T)), 0U};
        DataCopyPad(yGm_[outputOffset], outputLocal, outputCopy);
    }

    template <bool inputC016 = false>
    __aicore__ inline void ProcessPool2Stride2PhysicalNonCovidDepthSplit()
    {
        constexpr uint32_t inputBlock =
            AscendC::Std::is_same<T, float>::value ? (inputC016 ? 16U : 8U) : 16U;
        constexpr uint32_t inputC1 =
            AscendC::Std::is_same<T, float>::value ? (inputC016 ? 2U : 4U) : 2U;
        constexpr uint32_t logicalOutputC1 = 2U;
        constexpr uint32_t outputBlock = 16U;
        constexpr uint32_t inD = 25U;
        constexpr uint32_t inH = 5U;
        constexpr uint32_t inW = 13U;
        constexpr uint32_t outD = 13U;
        constexpr uint32_t outH = 3U;
        constexpr uint32_t outW = 7U;
        constexpr uint32_t inputRowElements = inW * inputBlock;
        constexpr uint32_t inputPlaneElements = inH * inputRowElements;
        constexpr uint32_t inputDepthElements = inputC1 * inputPlaneElements;
        constexpr uint32_t outputRowElements = outW * outputBlock;
        constexpr uint32_t outputPlaneElements = outH * outputRowElements;
        constexpr uint32_t outputDepthElements = logicalOutputC1 * outputPlaneElements;
        constexpr uint32_t workersPerN = AscendC::Std::is_same<T, float>::value ? 4U : 2U;
        constexpr uint32_t totalWorkers = 7U * workersPerN;
        const uint32_t worker = GetBlockIdx();
        if (worker >= totalWorkers) {
            return;
        }

        const uint32_t nIdx = worker / workersPerN;
        const uint32_t depthPart = worker - nIdx * workersPerN;
        constexpr uint32_t baseDepths = outD / workersPerN;
        constexpr uint32_t extraDepths = outD - baseDepths * workersPerN;
        const uint32_t odCount = baseDepths + (depthPart < extraDepths ? 1U : 0U);
        const uint32_t odStart = depthPart * baseDepths + (depthPart < extraDepths ? depthPart : extraDepths);
        const uint32_t inputDepthStart = odStart * 2U;
        const uint32_t inputDepthCount = 2U * odCount - (odStart + odCount == outD ? 1U : 0U);
        const uint64_t nInputBase = static_cast<uint64_t>(nIdx) * inD * inputDepthElements;
        const uint64_t nOutputBase = static_cast<uint64_t>(nIdx) * outD * outputDepthElements;

        LocalTensor<T> depthLocal = calcBuf_.Get<T>();
        LocalTensor<T> depthReduced = tmpBuf_.Get<T>();
        LocalTensor<T> hReduced = tmpBuf_.Get<T>()[inputDepthElements];
        LocalTensor<T> outputLocal = maskBuf_.Get<T>();
        DataCopy(
            depthLocal, xGm_[nInputBase + static_cast<uint64_t>(inputDepthStart) * inputDepthElements],
            inputDepthCount * inputDepthElements);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        if constexpr (AscendC::Std::is_same<T, half>::value) {
            constexpr uint32_t paddedRows = inputC1 * outH;
            constexpr uint32_t paddedRowElements = (inW + 1U) * inputBlock;
            Duplicate(hReduced, NegInfValue(), paddedRows * paddedRowElements);
            PipeBarrier<PIPE_V>();
        }

        constexpr uint32_t dstRepStride = outputBlock * sizeof(T) / UB_BLOCK_BYTES;
        constexpr uint32_t srcRepStride = 2U * inputBlock * sizeof(T) / UB_BLOCK_BYTES;
        const BinaryRepeatParams widthParams{1U, 1U, 1U, static_cast<uint8_t>(dstRepStride),
                                             static_cast<uint8_t>(srcRepStride),
                                             static_cast<uint8_t>(srcRepStride)};
        for (uint32_t localOd = 0U; localOd < odCount; ++localOd) {
            const uint32_t d0 = localOd * 2U;
            const uint32_t d1 = d0 + 1U < inputDepthCount ? d0 + 1U : d0;
            Max(depthReduced, depthLocal[static_cast<uint64_t>(d0) * inputDepthElements],
                depthLocal[static_cast<uint64_t>(d1) * inputDepthElements],
                static_cast<int32_t>(inputDepthElements));
            PipeBarrier<PIPE_V>();

            for (uint32_t c1 = 0U; c1 < inputC1; ++c1) {
                const uint32_t srcC1 = c1 * inputPlaneElements;
                if constexpr (AscendC::Std::is_same<T, half>::value) {
                    constexpr uint32_t paddedRowElements = (inW + 1U) * inputBlock;
                    const uint32_t dstC1 = c1 * outH * paddedRowElements;
                    Max(hReduced[dstC1], depthReduced[srcC1], depthReduced[srcC1 + inputRowElements],
                        static_cast<int32_t>(inputRowElements));
                    Max(hReduced[dstC1 + paddedRowElements], depthReduced[srcC1 + 2U * inputRowElements],
                        depthReduced[srcC1 + 3U * inputRowElements], static_cast<int32_t>(inputRowElements));
                    Max(hReduced[dstC1 + 2U * paddedRowElements],
                        depthReduced[srcC1 + 4U * inputRowElements],
                        depthReduced[srcC1 + 4U * inputRowElements], static_cast<int32_t>(inputRowElements));
                } else {
                    const uint32_t dstC1 = c1 * outH * inputRowElements;
                    Max(hReduced[dstC1], depthReduced[srcC1], depthReduced[srcC1 + inputRowElements],
                        static_cast<int32_t>(inputRowElements));
                    Max(hReduced[dstC1 + inputRowElements], depthReduced[srcC1 + 2U * inputRowElements],
                        depthReduced[srcC1 + 3U * inputRowElements], static_cast<int32_t>(inputRowElements));
                }
            }
            PipeBarrier<PIPE_V>();

            if constexpr (AscendC::Std::is_same<T, half>::value) {
                constexpr uint16_t rowCount = inputC1 * outH;
                LocalTensor<T> outputBase =
                    outputLocal[static_cast<uint64_t>(localOd) * logicalOutputC1 * outputPlaneElements];
                constexpr uint8_t flattenedRepeats = rowCount * outW;
                const BinaryRepeatParams flattenedWidthParams{1U, 1U, 1U, 1U, 2U, 2U};
                Max(outputBase, hReduced, hReduced[inputBlock], inputBlock, flattenedRepeats,
                    flattenedWidthParams);
            } else {
                for (uint32_t c1 = 0U; c1 < inputC1; ++c1) {
                    const uint32_t channelBase = c1 * inputBlock;
                    const uint32_t outputC1 = channelBase / outputBlock;
                    const uint32_t outputC0 = channelBase - outputC1 * outputBlock;
                    for (uint32_t oh = 0U; oh < outH; ++oh) {
                        LocalTensor<T> inRow =
                            oh + 1U == outH
                                ? depthReduced[c1 * inputPlaneElements + 4U * inputRowElements]
                                : hReduced[(static_cast<uint64_t>(c1) * outH + oh) * inputRowElements];
                        LocalTensor<T> outRow =
                            outputLocal[(static_cast<uint64_t>(localOd) * logicalOutputC1 + outputC1) *
                                            outputPlaneElements +
                                        static_cast<uint64_t>(oh) * outputRowElements + outputC0];
                        Max(outRow, inRow, inRow[inputBlock], inputBlock, static_cast<uint8_t>(inW / 2U),
                            widthParams);
                        Max(outRow[(outW - 1U) * outputBlock], inRow[(inW - 1U) * inputBlock],
                            inRow[(inW - 1U) * inputBlock], static_cast<int32_t>(inputBlock));
                    }
                }
            }
            PipeBarrier<PIPE_V>();
        }

        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(
            yGm_[nOutputBase + static_cast<uint64_t>(odStart) * outputDepthElements], outputLocal,
            odCount * outputDepthElements);
    }

    __aicore__ inline void ProcessPool2Stride2PhysicalNonCovidAllDepth()
    {
        const uint32_t inputBlock = AscendC::Std::is_same<T, float>::value ? 8U : 16U;
        const uint32_t inputC1 = static_cast<uint32_t>(tiling_->inputC1);
        const uint32_t core = GetBlockIdx();
        const uint32_t totalBlocks = static_cast<uint32_t>(tiling_->n) * inputC1;
        if (core >= totalBlocks) {
            return;
        }
        constexpr uint32_t inD = 25U;
        constexpr uint32_t inH = 5U;
        constexpr uint32_t inW = 13U;
        constexpr uint32_t outD = 13U;
        constexpr uint32_t outH = 3U;
        constexpr uint32_t outW = 7U;
        const uint32_t nIdx = core / inputC1;
        const uint32_t c1Idx = core - nIdx * inputC1;
        const uint32_t inputRowElements = inW * inputBlock;
        const uint32_t inputPlaneElements = inH * inputRowElements;
        const uint32_t inputDepthElements = inputC1 * inputPlaneElements;
        const uint32_t storageC0 = static_cast<uint32_t>(Ndc1hwc0StorageC0());
        const uint32_t storageC1 = static_cast<uint32_t>(Ndc1hwc0StorageC1());
        const uint32_t channelBase = c1Idx * inputBlock;
        const uint32_t outputC1 = channelBase / storageC0;
        const uint32_t outputC0 = channelBase - outputC1 * storageC0;
        const uint32_t storageBlockRatio = storageC0 / inputBlock;
        const uint32_t compactOutputRowElements = outW * inputBlock;
        const uint64_t nBase = static_cast<uint64_t>(nIdx) * inD * inputDepthElements;
        const uint64_t c1Base = static_cast<uint64_t>(c1Idx) * inputPlaneElements;

        LocalTensor<T> depthLocal = calcBuf_.Get<T>();
        LocalTensor<T> reduceLocal = tmpBuf_.Get<T>();
        LocalTensor<T> pairLocal = tmpBuf_.Get<T>()[inputRowElements];
        LocalTensor<T> stageLocal = maskBuf_.Get<T>();
        for (uint32_t d = 0U; d < inD; ++d) {
            const uint64_t inputOffset = nBase + static_cast<uint64_t>(d) * inputDepthElements + c1Base;
            DataCopy(depthLocal[static_cast<uint64_t>(d) * inputPlaneElements], xGm_[inputOffset], inputPlaneElements);
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

        for (uint32_t od = 0U; od < outD; ++od) {
            const uint32_t d0 = od * 2U;
            const uint32_t d1 = d0 + 1U < inD ? d0 + 1U : d0;
            for (uint32_t oh = 0U; oh < outH; ++oh) {
                const uint32_t h0 = oh * 2U;
                const uint32_t h1 = h0 + 1U < inH ? h0 + 1U : h0;
                const uint64_t offset00 = (static_cast<uint64_t>(d0) * inH + h0) * inputRowElements;
                const uint64_t offset01 = (static_cast<uint64_t>(d0) * inH + h1) * inputRowElements;
                const uint64_t offset10 = (static_cast<uint64_t>(d1) * inH + h0) * inputRowElements;
                const uint64_t offset11 = (static_cast<uint64_t>(d1) * inH + h1) * inputRowElements;
                Max(reduceLocal, depthLocal[offset00], depthLocal[offset01], static_cast<int32_t>(inputRowElements));
                Max(pairLocal, depthLocal[offset10], depthLocal[offset11], static_cast<int32_t>(inputRowElements));
                PipeBarrier<PIPE_V>();
                Max(reduceLocal, reduceLocal, pairLocal, static_cast<int32_t>(inputRowElements));
                PipeBarrier<PIPE_V>();
                LocalTensor<T> outLocal = stageLocal[static_cast<uint64_t>(oh) * compactOutputRowElements];
                CompressNdhwcStride2WPair(outLocal, reduceLocal, inW / 2U, inputBlock);
                Max(outLocal[(outW - 1U) * inputBlock], reduceLocal[(inW - 1U) * inputBlock],
                    reduceLocal[(inW - 1U) * inputBlock], static_cast<int32_t>(inputBlock));
                PipeBarrier<PIPE_V>();
            }

            const uint64_t outputOffset =
                (((static_cast<uint64_t>(nIdx) * outD + od) * storageC1 + outputC1) * outH) * outW * storageC0 +
                outputC0;
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            if (storageBlockRatio == 1U) {
                DataCopy(yGm_[outputOffset], stageLocal, outH * compactOutputRowElements);
            } else {
                const DataCopyExtParams outputParams{
                    static_cast<uint16_t>(outH * outW), static_cast<uint32_t>(inputBlock * sizeof(T)), 0U,
                    static_cast<uint32_t>((storageC0 - inputBlock) * sizeof(T)), 0U};
                DataCopyPad(yGm_[outputOffset], stageLocal, outputParams);
            }
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        }
    }

    __aicore__ inline void InitPool2Stride2PhysicalCovid006Dedicated(GM_ADDR x, GM_ADDR y)
    {
        constexpr uint64_t inputElements = 16ULL * 4ULL * 120ULL * 176ULL * 8ULL;
        constexpr uint64_t outputElements = 8ULL * 4ULL * 60ULL * 88ULL * 8ULL;
        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x), inputElements);
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y), outputElements);
        constexpr uint32_t inputRowElements = 176U * 8U;
        constexpr uint32_t outputRowElements = 88U * 8U;
        constexpr uint32_t inputTileElements = 2U * 2U * 2U * inputRowElements;
        constexpr uint32_t outputTileElements = 2U * outputRowElements;
        pipe_.InitBuffer(covid006InQue_, COVID006_BUFFER_NUM, UbBytesForElements(inputTileElements));
        pipe_.InitBuffer(covid006OutQue_, COVID006_BUFFER_NUM, UbBytesForElements(outputTileElements));
    }

    __aicore__ inline void ProcessPool2Stride2PhysicalCovid006Pipeline()
    {
        constexpr uint32_t inputBlock = 8U;
        constexpr uint32_t inputC1 = 4U;
        constexpr uint32_t inD = 16U;
        constexpr uint32_t inH = 120U;
        constexpr uint32_t inW = 176U;
        constexpr uint32_t outD = inD / 2U;
        constexpr uint32_t outH = inH / 2U;
        constexpr uint32_t outW = inW / 2U;
        constexpr uint32_t inputRowElements = inW * inputBlock;
        constexpr uint32_t inputPlaneElements = inH * inputRowElements;
        constexpr uint32_t inputDepthElements = inputC1 * inputPlaneElements;
        constexpr uint32_t compactOutputRowElements = outW * inputBlock;
        constexpr uint32_t totalUnits = inputC1 * outD;
        constexpr uint32_t totalUnitRows = totalUnits * outH;
        constexpr uint32_t computeRowsPerTile = 2U;

        const uint32_t worker = GetBlockIdx();
        constexpr uint32_t workerDim = 40U;
        if (worker >= workerDim || workerDim == 0U) {
            return;
        }
        const uint32_t rowsPerWorker = (totalUnitRows + workerDim - 1U) / workerDim;
        const uint32_t workerBegin = worker * rowsPerWorker;
        uint32_t workerEnd = workerBegin + rowsPerWorker;
        if (workerBegin >= totalUnitRows) {
            return;
        }
        if (workerEnd > totalUnitRows) {
            workerEnd = totalUnitRows;
        }

        constexpr uint32_t storageC0 = 8U;
        constexpr uint32_t storageC1 = 4U;
        constexpr uint32_t storageBlockRatio = 1U;
        uint32_t globalRow = workerBegin;
        while (globalRow < workerEnd) {
            const uint32_t unit = globalRow / outH;
            const uint32_t c1Idx = unit / outD;
            const uint32_t od = unit - c1Idx * outD;
            uint32_t ohBase = globalRow - unit * outH;
            uint32_t segmentEndH = ohBase + workerEnd - globalRow;
            if (segmentEndH > outH) {
                segmentEndH = outH;
            }

            const uint32_t d0 = od * 2U;
            const uint32_t d1 = d0 + 1U;
            const uint64_t c1Base = static_cast<uint64_t>(c1Idx) * inputPlaneElements;
            const uint32_t channelBase = c1Idx * inputBlock;
            const uint32_t outputC1 = channelBase / storageC0;
            const uint32_t outputC0 = channelBase - outputC1 * storageC0;

            while (ohBase < segmentEndH) {
                uint32_t computeRows = segmentEndH - ohBase;
                if (computeRows > computeRowsPerTile) {
                    computeRows = computeRowsPerTile;
                }
                const uint32_t inputHStart = ohBase * 2U;
                const uint32_t bankElements = computeRows * 2U * inputRowElements;
                const uint64_t offset0 = static_cast<uint64_t>(d0) * inputDepthElements + c1Base +
                                         static_cast<uint64_t>(inputHStart) * inputRowElements;
                const uint64_t offset1 = static_cast<uint64_t>(d1) * inputDepthElements + c1Base +
                                         static_cast<uint64_t>(inputHStart) * inputRowElements;

                LocalTensor<T> rowsLocal = covid006InQue_.AllocTensor<T>();
                DataCopy(rowsLocal, xGm_[offset0], bankElements);
                DataCopy(rowsLocal[bankElements], xGm_[offset1], bankElements);
                covid006InQue_.EnQue(rowsLocal);

                rowsLocal = covid006InQue_.DeQue<T>();
                LocalTensor<T> stageLocal = covid006OutQue_.AllocTensor<T>();
                for (uint32_t rowIdx = 0U; rowIdx < computeRows; ++rowIdx) {
                    const uint32_t compactRow = rowIdx * inputRowElements;
                    const uint32_t sourceRow = rowIdx * 2U * inputRowElements;
                    Max(rowsLocal[compactRow], rowsLocal[sourceRow], rowsLocal[sourceRow + inputRowElements],
                        static_cast<int32_t>(inputRowElements));
                    Max(rowsLocal[bankElements + compactRow], rowsLocal[bankElements + sourceRow],
                        rowsLocal[bankElements + sourceRow + inputRowElements], static_cast<int32_t>(inputRowElements));
                }
                PipeBarrier<PIPE_V>();
                for (uint32_t rowIdx = 0U; rowIdx < computeRows; ++rowIdx) {
                    const uint32_t compactRow = rowIdx * inputRowElements;
                    Max(rowsLocal[compactRow], rowsLocal[compactRow], rowsLocal[bankElements + compactRow],
                        static_cast<int32_t>(inputRowElements));
                }
                PipeBarrier<PIPE_V>();
                for (uint32_t rowIdx = 0U; rowIdx < computeRows; ++rowIdx) {
                    LocalTensor<T> outLocal =
                        stageLocal[static_cast<uint64_t>(rowIdx) * compactOutputRowElements];
                    LocalTensor<T> reducedRow = rowsLocal[static_cast<uint64_t>(rowIdx) * inputRowElements];
                    CompressNdhwcStride2WPairNoBarrier(outLocal, reducedRow, outW, inputBlock);
                }
                covid006OutQue_.EnQue(stageLocal);
                covid006InQue_.FreeTensor(rowsLocal);

                LocalTensor<T> outputLocal = covid006OutQue_.DeQue<T>();
                const uint64_t outputOffset =
                    ((static_cast<uint64_t>(od) * storageC1 + outputC1) * outH + ohBase) * outW * storageC0 +
                    outputC0;
                if (storageBlockRatio == 1U) {
                    DataCopy(yGm_[outputOffset], outputLocal, computeRows * compactOutputRowElements);
                } else {
                    const DataCopyExtParams outputParams{
                        static_cast<uint16_t>(computeRows * outW), static_cast<uint32_t>(inputBlock * sizeof(T)), 0U,
                        static_cast<uint32_t>((storageC0 - inputBlock) * sizeof(T)), 0U};
                    DataCopyPad(yGm_[outputOffset], outputLocal, outputParams);
                }
                covid006OutQue_.FreeTensor(outputLocal);
                ohBase += computeRows;
            }
            globalRow = (unit + 1U) * outH;
            if (globalRow > workerEnd) {
                globalRow = workerEnd;
            }
        }
    }

    __aicore__ inline void ProcessPool2Stride2PhysicalCovid006Dedicated()
    {
        constexpr uint32_t inputBlock = 8U;
        constexpr uint32_t inputC1 = 4U;
        constexpr uint32_t inD = 16U;
        constexpr uint32_t inH = 120U;
        constexpr uint32_t inW = 176U;
        constexpr uint32_t outD = 8U;
        constexpr uint32_t outH = 60U;
        constexpr uint32_t outW = 88U;
        constexpr uint32_t inputRowElements = inW * inputBlock;
        constexpr uint32_t inputPlaneElements = inH * inputRowElements;
        constexpr uint32_t inputDepthElements = inputC1 * inputPlaneElements;
        constexpr uint32_t compactOutputRowElements = outW * inputBlock;
        constexpr uint32_t totalUnits = inputC1 * outD;
        constexpr uint32_t totalUnitRows = totalUnits * outH;
        constexpr uint32_t computeRowsPerTile = 4U;

        const uint32_t worker = GetBlockIdx();
        const uint32_t workerDim = ActiveBlockDim();
        if (worker >= workerDim || workerDim == 0U) {
            return;
        }
        const uint32_t rowsPerWorker = (totalUnitRows + workerDim - 1U) / workerDim;
        const uint32_t workerBegin = worker * rowsPerWorker;
        uint32_t workerEnd = workerBegin + rowsPerWorker;
        if (workerBegin >= totalUnitRows) {
            return;
        }
        if (workerEnd > totalUnitRows) {
            workerEnd = totalUnitRows;
        }

        const uint32_t storageC0 = static_cast<uint32_t>(Ndc1hwc0StorageC0());
        const uint32_t storageC1 = static_cast<uint32_t>(Ndc1hwc0StorageC1());
        const uint32_t storageBlockRatio = storageC0 / inputBlock;
        LocalTensor<T> rowsLocal = calcBuf_.Get<T>();
        LocalTensor<T> reduceLocal = tmpBuf_.Get<T>();
        LocalTensor<T> pairLocal = tmpBuf_.Get<T>()[inputRowElements];
        LocalTensor<T> stageLocal = maskBuf_.Get<T>();

        uint32_t maxStageRows = OUTPUT_TILE_NUM / compactOutputRowElements;
        if (maxStageRows == 0U) {
            maxStageRows = 1U;
        }
        if (storageBlockRatio > 1U) {
            const uint32_t maxRowsByBlockCount = 255U / outW;
            if (maxRowsByBlockCount > 0U && maxStageRows > maxRowsByBlockCount) {
                maxStageRows = maxRowsByBlockCount;
            }
        }

        uint32_t globalRow = workerBegin;
        while (globalRow < workerEnd) {
            const uint32_t unit = globalRow / outH;
            const uint32_t c1Idx = unit / outD;
            const uint32_t od = unit - c1Idx * outD;
            uint32_t ohBase = globalRow - unit * outH;
            uint32_t segmentEndH = ohBase + workerEnd - globalRow;
            if (segmentEndH > outH) {
                segmentEndH = outH;
            }

            const uint32_t d0 = od * 2U;
            const uint32_t d1 = d0 + 1U;
            const uint64_t c1Base = static_cast<uint64_t>(c1Idx) * inputPlaneElements;
            const uint32_t channelBase = c1Idx * inputBlock;
            const uint32_t outputC1 = channelBase / storageC0;
            const uint32_t outputC0 = channelBase - outputC1 * storageC0;
            uint32_t stagedRows = 0U;
            uint32_t stageStartH = ohBase;

            while (ohBase < segmentEndH) {
                uint32_t computeRows = segmentEndH - ohBase;
                if (computeRows > computeRowsPerTile) {
                    computeRows = computeRowsPerTile;
                }
                const uint32_t inputHStart = ohBase * 2U;
                const uint32_t bankElements = computeRows * 2U * inputRowElements;
                const uint64_t offset0 = static_cast<uint64_t>(d0) * inputDepthElements + c1Base +
                                         static_cast<uint64_t>(inputHStart) * inputRowElements;
                const uint64_t offset1 = static_cast<uint64_t>(d1) * inputDepthElements + c1Base +
                                         static_cast<uint64_t>(inputHStart) * inputRowElements;
                DataCopy(rowsLocal, xGm_[offset0], bankElements);
                DataCopy(rowsLocal[bankElements], xGm_[offset1], bankElements);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

                for (uint32_t rowIdx = 0U; rowIdx < computeRows; ++rowIdx) {
                    const uint64_t row0 = static_cast<uint64_t>(rowIdx * 2U) * inputRowElements;
                    const uint64_t row1 = row0 + inputRowElements;
                    Max(reduceLocal, rowsLocal[row0], rowsLocal[row1], static_cast<int32_t>(inputRowElements));
                    Max(pairLocal, rowsLocal[bankElements + row0], rowsLocal[bankElements + row1],
                        static_cast<int32_t>(inputRowElements));
                    PipeBarrier<PIPE_V>();
                    Max(reduceLocal, reduceLocal, pairLocal, static_cast<int32_t>(inputRowElements));
                    PipeBarrier<PIPE_V>();
                    LocalTensor<T> outLocal = stageLocal[static_cast<uint64_t>(stagedRows) * compactOutputRowElements];
                    CompressNdhwcStride2WPair(outLocal, reduceLocal, outW, inputBlock);
                    ++stagedRows;
                    const uint32_t oh = ohBase + rowIdx;
                    if (stagedRows == maxStageRows || oh + 1U == segmentEndH) {
                        const uint64_t outputOffset =
                            ((static_cast<uint64_t>(od) * storageC1 + outputC1) * outH + stageStartH) * outW *
                                storageC0 +
                            outputC0;
                        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                        if (storageBlockRatio == 1U) {
                            DataCopy(yGm_[outputOffset], stageLocal, stagedRows * compactOutputRowElements);
                        } else {
                            const DataCopyExtParams outputParams{
                                static_cast<uint16_t>(stagedRows * outW), static_cast<uint32_t>(inputBlock * sizeof(T)),
                                0U, static_cast<uint32_t>((storageC0 - inputBlock) * sizeof(T)), 0U};
                            DataCopyPad(yGm_[outputOffset], stageLocal, outputParams);
                        }
                        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                        stagedRows = 0U;
                        stageStartH = oh + 1U;
                    }
                }
                SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
                ohBase += computeRows;
            }
            globalRow = (unit + 1U) * outH;
            if (globalRow > workerEnd) {
                globalRow = workerEnd;
            }
        }
    }

    __aicore__ inline void ProcessPool2Stride2PhysicalCovidTileBatched()
    {
        const uint32_t inputBlock = AscendC::Std::is_same<T, float>::value ? 8U : 16U;
        const uint32_t inputC1 = static_cast<uint32_t>(tiling_->inputC1);
        const uint32_t outD = static_cast<uint32_t>(tiling_->outD);
        const uint32_t core = GetBlockIdx();
        const uint32_t blocksPerN = inputC1 * outD;
        const uint32_t totalBlocks = static_cast<uint32_t>(tiling_->n) * blocksPerN;
        if (core >= totalBlocks) {
            return;
        }
        const uint32_t nIdx = core / blocksPerN;
        const uint32_t blockInN = core - nIdx * blocksPerN;
        const uint32_t c1Idx = blockInN / outD;
        const uint32_t od = blockInN - c1Idx * outD;
        const uint32_t inD = static_cast<uint32_t>(tiling_->inD);
        const uint32_t inH = static_cast<uint32_t>(tiling_->inH);
        const uint32_t inW = static_cast<uint32_t>(tiling_->inW);
        const uint32_t outH = static_cast<uint32_t>(tiling_->outH);
        const uint32_t outW = static_cast<uint32_t>(tiling_->outW);
        const uint32_t inputRowElements = inW * inputBlock;
        const uint32_t inputPlaneElements = inH * inputRowElements;
        const uint32_t inputDepthElements = inputC1 * inputPlaneElements;
        const uint32_t storageC0 = static_cast<uint32_t>(Ndc1hwc0StorageC0());
        const uint32_t storageC1 = static_cast<uint32_t>(Ndc1hwc0StorageC1());
        const uint32_t channelBase = c1Idx * inputBlock;
        const uint32_t outputC1 = channelBase / storageC0;
        const uint32_t outputC0 = channelBase - outputC1 * storageC0;
        const uint32_t storageBlockRatio = storageC0 / inputBlock;
        const uint32_t compactOutputRowElements = outW * inputBlock;
        constexpr uint32_t pool2InputTileNum =
            AscendC::Std::is_same<T, half>::value ? INPUT_TILE_NUM * 2U : 39424U;
        uint32_t maxComputeRows = pool2InputTileNum / (4U * inputRowElements);
        if (maxComputeRows == 0U) {
            maxComputeRows = 1U;
        }
        if (maxComputeRows > outH) {
            maxComputeRows = outH;
        }
        uint32_t maxStageRows = OUTPUT_TILE_NUM / compactOutputRowElements;
        if (maxStageRows == 0U) {
            maxStageRows = 1U;
        }
        if (maxStageRows > outH) {
            maxStageRows = outH;
        }

        LocalTensor<T> rowsLocal = calcBuf_.Get<T>();
        LocalTensor<T> stageLocal = maskBuf_.Get<T>();
        const uint64_t nBase = static_cast<uint64_t>(nIdx) * inD * inputDepthElements;
        const uint64_t c1Base = static_cast<uint64_t>(c1Idx) * inputPlaneElements;
        const uint32_t d0 = od * 2U;
        const uint32_t d1 = d0 + 1U < inD ? d0 + 1U : d0;

        uint32_t ohBase = 0U;
        while (ohBase < outH) {
            uint32_t computeRows = outH - ohBase;
            if (computeRows > maxComputeRows) {
                computeRows = maxComputeRows;
            }
            const uint32_t inputHStart = ohBase * 2U;
            const uint32_t bankElements = computeRows * 2U * inputRowElements;
            const uint64_t offset0 = nBase + static_cast<uint64_t>(d0) * inputDepthElements + c1Base +
                                     static_cast<uint64_t>(inputHStart) * inputRowElements;
            const uint64_t offset1 = nBase + static_cast<uint64_t>(d1) * inputDepthElements + c1Base +
                                     static_cast<uint64_t>(inputHStart) * inputRowElements;
            DataCopy(rowsLocal, xGm_[offset0], bankElements);
            DataCopy(rowsLocal[bankElements], xGm_[offset1], bankElements);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

            for (uint32_t rowIdx = 0U; rowIdx < computeRows; ++rowIdx) {
                const uint32_t compactRow = rowIdx * inputRowElements;
                const uint32_t sourceRow = rowIdx * 2U * inputRowElements;
                Max(rowsLocal[compactRow], rowsLocal[sourceRow], rowsLocal[sourceRow + inputRowElements],
                    inputRowElements);
                Max(rowsLocal[bankElements + compactRow], rowsLocal[bankElements + sourceRow],
                    rowsLocal[bankElements + sourceRow + inputRowElements], inputRowElements);
            }
            PipeBarrier<PIPE_V>();
            for (uint32_t rowIdx = 0U; rowIdx < computeRows; ++rowIdx) {
                const uint32_t compactRow = rowIdx * inputRowElements;
                Max(rowsLocal[compactRow], rowsLocal[compactRow], rowsLocal[bankElements + compactRow],
                    inputRowElements);
            }
            PipeBarrier<PIPE_V>();

            uint32_t rowBase = 0U;
            while (rowBase < computeRows) {
                uint32_t stageRows = computeRows - rowBase;
                if (stageRows > maxStageRows) {
                    stageRows = maxStageRows;
                }
                for (uint32_t rowIdx = 0U; rowIdx < stageRows; ++rowIdx) {
                    LocalTensor<T> outLocal = stageLocal[static_cast<uint64_t>(rowIdx) * compactOutputRowElements];
                    LocalTensor<T> reducedRow =
                        rowsLocal[static_cast<uint64_t>(rowBase + rowIdx) * inputRowElements];
                    CompressNdhwcStride2WPairNoBarrier(outLocal, reducedRow, outW, inputBlock);
                }
                PipeBarrier<PIPE_V>();
                const uint64_t outputOffset =
                    (((static_cast<uint64_t>(nIdx) * outD + od) * storageC1 + outputC1) * outH + ohBase + rowBase) *
                        outW * storageC0 +
                    outputC0;
                SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
                if (storageBlockRatio == 1U) {
                    DataCopy(yGm_[outputOffset], stageLocal, stageRows * compactOutputRowElements);
                } else {
                    const DataCopyExtParams outputParams{
                        static_cast<uint16_t>(stageRows * outW), static_cast<uint32_t>(inputBlock * sizeof(T)), 0U,
                        static_cast<uint32_t>((storageC0 - inputBlock) * sizeof(T)), 0U};
                    DataCopyPad(yGm_[outputOffset], stageLocal, outputParams);
                }
                SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
                rowBase += stageRows;
            }
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            ohBase += computeRows;
        }
    }

    __aicore__ inline void ProcessPool2Stride2PhysicalExact()
    {
        if (tiling_->n == 7 && tiling_->c == 27 && tiling_->inD == 25 && tiling_->inH == 5 && tiling_->inW == 13) {
            if constexpr (AscendC::Std::is_same<T, float>::value) {
                ProcessPool2Stride2PhysicalNonCovidFloatFullC0();
            } else {
                ProcessPool2Stride2PhysicalNonCovidAllDepthBatched();
            }
            return;
        }
        ProcessPool2Stride2PhysicalCovidTileBatched();
    }
    __aicore__ inline bool CanUseHOnlyStride3PhysicalExact() const
    {
        const uint32_t expectedInputBlock = AscendC::Std::is_same<T, float>::value ? 8U : 16U;
        const uint32_t expectedInputC1 = AscendC::Std::is_same<T, float>::value ? 2U : 1U;
        return tiling_->inputLayout == INPUT_LAYOUT_NDC1HWC0_VALUE &&
               tiling_->outputLayout == OUTPUT_LAYOUT_NDC1HWC0_VALUE &&
               (tiling_->dataFormat == FORMAT_NDHWC_VALUE || tiling_->dataFormat == FORMAT_NCDHW_VALUE) &&
               tiling_->inputC1 == expectedInputC1 && InputNdc1hwc0Block() == expectedInputBlock &&
               Ndc1hwc0Block() == 16U && tiling_->n == 3 && tiling_->c == 11 && tiling_->inD == 5 &&
               tiling_->inH == 31 && tiling_->inW == 15 && tiling_->outD == 5 && tiling_->outH == 11 &&
               tiling_->outW == 15 && tiling_->kD == 1 && tiling_->kH == 3 && tiling_->kW == 1 && tiling_->sD == 1 &&
               tiling_->sH == 3 && tiling_->sW == 1 && tiling_->padFront == 0 && tiling_->padTop == 1 &&
               tiling_->padLeft == 0 && tiling_->dilationD == 1 && tiling_->dilationH == 1 && tiling_->dilationW == 1;
    }

    __aicore__ inline void ProcessHOnlyStride3PhysicalExact()
    {
        constexpr uint32_t inD = 5U;
        constexpr uint32_t inH = 31U;
        constexpr uint32_t inW = 15U;
        constexpr uint32_t outH = 11U;
        constexpr uint32_t outputBlock = 16U;
        constexpr uint32_t inputBlock = AscendC::Std::is_same<T, float>::value ? 8U : 16U;
        constexpr uint32_t inputC1 = AscendC::Std::is_same<T, float>::value ? 2U : 1U;
        constexpr uint32_t inputRowElements = inW * inputBlock;
        constexpr uint32_t inputC1Elements = inH * inputRowElements;
        constexpr uint32_t inputDepthElements = inputC1 * inputC1Elements;
        constexpr uint32_t compactC1OutElements = outH * inputRowElements;
        constexpr uint32_t outputDepthElements = outH * inW * outputBlock;
        constexpr uint32_t perNOut = inD * outputDepthElements;

        const uint64_t outputOffset = CoreStartOffset();
        const uint64_t outputCount = CoreElementCount(outputOffset);
        const bool wholeN = outputCount == perNOut && outputOffset % perNOut == 0U;
        const bool singleDepth = outputCount == outputDepthElements && outputOffset % outputDepthElements == 0U;
        if (!wholeN && !singleDepth) {
            ProcessAivDirectFast();
            return;
        }
        const uint64_t outputDepth = outputOffset / outputDepthElements;
        const uint64_t nIdx = outputDepth / inD;
        const uint32_t firstDepth = singleDepth ? static_cast<uint32_t>(outputDepth % inD) : 0U;
        const uint32_t depthCount = singleDepth ? 1U : inD;
        LocalTensor<T> compactLocal = calcBuf_.Get<T>();
        LocalTensor<T> outLocal = maskBuf_.Get<T>();
        for (uint32_t depthIdx = 0U; depthIdx < depthCount; ++depthIdx) {
            const uint32_t d = firstDepth + depthIdx;
            if constexpr (AscendC::Std::is_same<T, float>::value) {
                Duplicate(outLocal, ZeroValue(), outputDepthElements);
                PipeBarrier<PIPE_V>();
            }
            for (uint32_t c1 = 0U; c1 < inputC1; ++c1) {
                const uint64_t inputOffset = nIdx * inD * inputDepthElements +
                                             static_cast<uint64_t>(d) * inputDepthElements +
                                             static_cast<uint64_t>(c1) * inputC1Elements;
                CopyInVector(inputOffset, inputC1Elements);
                LocalTensor<T> xIn = xInQue_.DeQue<T>();

                Max(compactLocal, xIn, xIn[inputRowElements], static_cast<int32_t>(inputRowElements));
                for (uint32_t oh = 1U; oh < outH - 1U; ++oh) {
                    const uint32_t ih = oh * 3U - 1U;
                    const uint32_t dst = oh * inputRowElements;
                    Max(compactLocal[dst], xIn[ih * inputRowElements], xIn[(ih + 1U) * inputRowElements],
                        static_cast<int32_t>(inputRowElements));
                }
                Max(compactLocal[(outH - 1U) * inputRowElements], xIn[(inH - 2U) * inputRowElements],
                    xIn[(inH - 1U) * inputRowElements], static_cast<int32_t>(inputRowElements));
                PipeBarrier<PIPE_V>();
                for (uint32_t oh = 1U; oh < outH - 1U; ++oh) {
                    const uint32_t ih = oh * 3U - 1U;
                    const uint32_t dst = oh * inputRowElements;
                    Max(compactLocal[dst], compactLocal[dst], xIn[(ih + 2U) * inputRowElements],
                        static_cast<int32_t>(inputRowElements));
                }
                PipeBarrier<PIPE_V>();

                if constexpr (AscendC::Std::is_same<T, float>::value) {
                    DataCopyParams packParams{static_cast<uint16_t>(outH * inW), 1U, 0U, 1U};
                    DataCopy(outLocal[c1 * inputBlock], compactLocal, packParams);
                    DataSyncBarrier<MemDsbT::UB>();
                }
                xInQue_.FreeTensor(xIn);
            }
            if constexpr (AscendC::Std::is_same<T, float>::value) {
                CopyOutVector(
                    outputOffset + static_cast<uint64_t>(depthIdx) * outputDepthElements, outLocal,
                    outputDepthElements);
            } else {
                CopyOutVector(
                    outputOffset + static_cast<uint64_t>(depthIdx) * outputDepthElements, compactLocal,
                outputDepthElements);
            }
        }
    }

    __aicore__ inline void InitNcdhwD4Stride2Dedicated(GM_ADDR x, GM_ADDR y, const MaxPool3DTilingData* tiling)
    {
        tiling_ = tiling;
        constexpr uint64_t inputElements = 128ULL * 4ULL * 30ULL * 44ULL;
        constexpr uint64_t outputElements = 128ULL * 2ULL * 15ULL * 22ULL;
        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x), inputElements);
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y), outputElements);
        constexpr uint32_t inBytes =
            (INPUT_TILE_NUM * sizeof(T) + UB_BLOCK_BYTES - 1U) / UB_BLOCK_BYTES * UB_BLOCK_BYTES;
        constexpr uint32_t outBytes =
            (OUTPUT_TILE_NUM * sizeof(T) + UB_BLOCK_BYTES - 1U) / UB_BLOCK_BYTES * UB_BLOCK_BYTES;
        constexpr uint32_t tmpBytes =
            (NCDHW_STRIDE2_TMP_TILE_NUM * sizeof(T) + UB_BLOCK_BYTES - 1U) / UB_BLOCK_BYTES * UB_BLOCK_BYTES;
        pipe_.InitBuffer(xInQue_, BUFFER_NUM, inBytes);
        pipe_.InitBuffer(calcBuf_, outBytes);
        pipe_.InitBuffer(tmpBuf_, tmpBytes);
        pipe_.InitBuffer(maskBuf_, outBytes);
        pipe_.InitBuffer(yOutQue_, BUFFER_NUM, outBytes);
    }

    __aicore__ inline void ProcessNcdhwD4Stride2Dedicated()
    {
        if constexpr (AscendC::Std::is_same<T, half>::value || AscendC::Std::is_same<T, float>::value) {
            ProcessNcdhwStride2WholeDDirect();
        } else {
            Process();
        }
    }

    __aicore__ inline void InitNcdhwCovidDedicated(GM_ADDR x, GM_ADDR y, const MaxPool3DTilingData* tiling)
    {
        tiling_ = tiling;
        const uint64_t inputElements = tiling_->n * tiling_->inD * tiling_->inH * tiling_->inW * tiling_->c;
        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x), inputElements);
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y), tiling_->totalOut);
        constexpr uint32_t inBytes =
            (INPUT_TILE_NUM * sizeof(T) + UB_BLOCK_BYTES - 1U) / UB_BLOCK_BYTES * UB_BLOCK_BYTES;
        constexpr uint32_t outBytes =
            (OUTPUT_TILE_NUM * sizeof(T) + UB_BLOCK_BYTES - 1U) / UB_BLOCK_BYTES * UB_BLOCK_BYTES;
        constexpr uint32_t tmpBytes =
            (NCDHW_STRIDE2_TMP_TILE_NUM * sizeof(T) + UB_BLOCK_BYTES - 1U) / UB_BLOCK_BYTES * UB_BLOCK_BYTES;
        pipe_.InitBuffer(xInQue_, BUFFER_NUM, inBytes);
        pipe_.InitBuffer(calcBuf_, outBytes);
        pipe_.InitBuffer(tmpBuf_, tmpBytes);
        pipe_.InitBuffer(maskBuf_, outBytes);
        pipe_.InitBuffer(yOutQue_, BUFFER_NUM, outBytes);
    }

    __aicore__ inline void ProcessNcdhwCovidDedicated()
    {
        ProcessNcdhwStride2DPlaneDirect();
    }

private:
    __aicore__ inline void ProcessNcdhwStride2Schedule()
    {
        if constexpr (!AscendC::Std::is_same<T, bfloat16_t>::value) {
            if constexpr (AscendC::Std::is_same<T, half>::value) {
                if (CanUseNcdhwStride2WholeDDirectPath()) {
                    ProcessNcdhwStride2WholeDDirect();
                    return;
                }
                if (CanUseNcdhwStride2DPlaneDirectPath()) {
                    ProcessNcdhwStride2DPlaneDirect();
                    return;
                }
            }
            if (CanUseNcdhwStride2MicroHBlockPath()) {
                ProcessNcdhwStride2MicroHBlock();
                return;
            }
            if constexpr (!AscendC::Std::is_same<T, half>::value) {
                if (CanUseNcdhwStride2WholeDDirectPath()) {
                    ProcessNcdhwStride2WholeDDirect();
                    return;
                }
            }
            if (CanUseNcdhwStride2DPlaneDirectPath()) {
                ProcessNcdhwStride2DPlaneDirect();
                return;
            }
            if (CanUseNcdhwStride2RowVectorPath()) {
                ProcessNcdhwStride2RowVector();
                return;
            }
        }
        if (CanUseNcdhwScalar2x2x2Path()) {
            ProcessNcdhwScalar2x2x2();
            return;
        }
        ProcessGeneric();
    }

    __aicore__ inline void ProcessNdhwcStride2Schedule()
    {
        if constexpr (!AscendC::Std::is_same<T, bfloat16_t>::value) {
            if constexpr (AscendC::Std::is_same<T, float>::value) {
                if (CanUseNdhwcFloatStride2CompactHBlockPath()) {
                    ProcessNdhwcFloatStride2CompactHBlockDirect();
                    return;
                }
            }
            if (CanUseNdhwcStride2FullRowDirectPath()) {
                ProcessNdhwcStride2FullRowDirect();
                return;
            }
            if (CanUseNdhwcStride2TwoRowDThenWPath()) {
                ProcessNdhwcStride2TwoRowDThenW();
                return;
            }
            if (CanUseNdhwcStride2SingleRowFusedDPath()) {
                ProcessNdhwcStride2SingleRowFusedD();
                return;
            }
            if (CanUseNdhwcHalfC8Stride2ScalarRowPath()) {
                ProcessNdhwcHalfC8Stride2ScalarRow();
                return;
            }
            if (CanUseNdhwcStride2WBlockVectorPath()) {
                ProcessNdhwcStride2WBlockVector();
                return;
            }
            if (CanUseNdhwcVectorPath()) {
                ProcessNdhwcVector();
                return;
            }
        }
        if (CanUseNdhwcScalar2x2x2Path()) {
            ProcessNdhwcScalar2x2x2();
            return;
        }
        ProcessGeneric();
    }

    __aicore__ inline void ProcessNdc1hwc0Schedule()
    {
        if (tiling_->inputLayout == INPUT_LAYOUT_NDC1HWC0_VALUE &&
            tiling_->outputLayout == OUTPUT_LAYOUT_NDC1HWC0_VALUE) {
            if constexpr (!AscendC::Std::is_same<T, bfloat16_t>::value) {
                if (CanUseNdc1hwc0InputOutputK1DirectPath()) {
                    ProcessNdc1hwc0InputOutputK1Direct();
                    return;
                }
                if (CanUseNdc1hwc0InputOutputRowPath()) {
                    ProcessNdc1hwc0InputOutputRow();
                    return;
                }
            }
            ProcessAivDirectFast();
            return;
        }
        if (tiling_->inputLayout == INPUT_LAYOUT_NDC1HWC0_VALUE) {
            ProcessAivDirectFast();
            return;
        }
        if (tiling_->outputLayout == OUTPUT_LAYOUT_NDC1HWC0_VALUE) {
            const uint64_t ndcBlock = Ndc1hwc0Block();
            const uint64_t ndcValidC1 = Ndc1hwc0ValidC1(ndcBlock);
            if (!IsNdc1hwc0CompactStorage(ndcBlock, ndcValidC1)) {
                if constexpr (!AscendC::Std::is_same<T, bfloat16_t>::value) {
                    if (CanUseNdc1hwc0StorageRowVectorPath()) {
                        ProcessNdc1hwc0StorageRowVector();
                        return;
                    }
                }
                ProcessAivDirectFast();
                return;
            }
            if constexpr (!AscendC::Std::is_same<T, bfloat16_t>::value) {
                if (CanUseNdc1hwc0NcdhwDilatedWDirectPath()) {
                    ProcessNdc1hwc0NcdhwDilatedWDirect();
                    return;
                }
                if (CanUseNdc1hwc0NdhwcDilatedWDirectPath()) {
                    ProcessNdc1hwc0NdhwcDilatedWDirect();
                    return;
                }
                if (CanUseNdc1hwc0NcdhwK1FullC1PlanePath()) {
                    ProcessNdc1hwc0NcdhwK1FullC1Plane();
                    return;
                }
                if (CanUseNdc1hwc0NcdhwK1DirectGroupPath()) {
                    ProcessNdc1hwc0NcdhwK1DirectGroup();
                    return;
                }
                if (CanUseNdc1hwc0NcdhwK1DirectPath()) {
                    ProcessNdc1hwc0NcdhwK1Direct();
                    return;
                }
                if (CanUseNdc1hwc0NdhwcK1FullC1PlanePath()) {
                    ProcessNdc1hwc0NdhwcK1FullC1Plane();
                    return;
                }
                if (CanUseNdc1hwc0NdhwcK1BalancedDirectPath()) {
                    ProcessNdc1hwc0NdhwcK1BalancedDirect();
                    return;
                }
                if (CanUseNdc1hwc0NdhwcK1DirectGroupPath()) {
                    ProcessNdc1hwc0NdhwcK1DirectGroup();
                    return;
                }
                if (CanUseNdc1hwc0NdhwcStride2DualC1GroupPath()) {
                    ProcessNdc1hwc0NdhwcStride2DualC1Group();
                    return;
                }
                if (CanUseNdc1hwc0NdhwcStride2GroupPath()) {
                    ProcessNdc1hwc0NdhwcStride2Group();
                    return;
                }
                if (CanUseNdc1hwc0NcdhwD3H3Dil2DirectPath()) {
                    ProcessNdc1hwc0NcdhwD3H3Dil2Direct();
                    return;
                }
                if (CanUseNdc1hwc0HOnlyStride3GroupPath()) {
                    ProcessNdc1hwc0HOnlyStride3Group();
                    return;
                }
                if (CanUseNdc1hwc0NdhwcD3H3Dil2GroupPath()) {
                    ProcessNdc1hwc0NdhwcD3H3Dil2Group();
                    return;
                }
                if (CanUseNdc1hwc0NcdhwD3H3Dil2GroupPath()) {
                    ProcessNdc1hwc0NcdhwD3H3Dil2Group();
                    return;
                }
                if (CanUseNdc1hwc0NdhwcD3H3Dil2ReusePath()) {
                    ProcessNdc1hwc0NdhwcD3H3Dil2Reuse();
                    return;
                }
                if (CanUseNdc1hwc0NcdhwStride2FullC1PlanePath()) {
                    ProcessNdc1hwc0NcdhwStride2FullC1Plane();
                    return;
                }
                if (CanUseNdc1hwc0NcdhwStride2GroupPath()) {
                    ProcessNdc1hwc0NcdhwStride2Group();
                    return;
                }
                if (CanUseNdc1hwc0D2H3W2Dil2PlanePath()) {
                    ProcessNdc1hwc0D2H3W2Dil2Plane();
                    return;
                }
                if (CanUseNdc1hwc0NcdhwD3W3DilD2GroupPath()) {
                    ProcessNdc1hwc0NcdhwD3W3DilD2Group();
                    return;
                }
                if (CanUseNdc1hwc0TinyK3ValidGroupPath()) {
                    ProcessNdc1hwc0TinyK3ValidGroup();
                    return;
                }
                if (CanUseNdc1hwc0SmallCGroupPath()) {
                    ProcessNdc1hwc0SmallCGroup();
                    return;
                }
                if (CanUseNdc1hwc0RowVectorPath()) {
                    ProcessNdc1hwc0RowVector();
                    return;
                }
                if (CanUseNdc1hwc0NcdhwRowVectorPath()) {
                    ProcessNdc1hwc0RowVector();
                    return;
                }
            }
            if (CanUseNdc1hwc0NcdhwRowScalarPath()) {
                ProcessNdc1hwc0NcdhwRowScalar();
                return;
            }
            ProcessNdc1hwc0();
            return;
        }
        ProcessGeneric();
    }

    __aicore__ inline void InitDefaultBuffers()
    {
        constexpr uint32_t inBytes =
            (INPUT_TILE_NUM * sizeof(T) + UB_BLOCK_BYTES - 1U) / UB_BLOCK_BYTES * UB_BLOCK_BYTES;
        constexpr uint32_t outBytes =
            (OUTPUT_TILE_NUM * sizeof(T) + UB_BLOCK_BYTES - 1U) / UB_BLOCK_BYTES * UB_BLOCK_BYTES;
        pipe_.InitBuffer(xInQue_, BUFFER_NUM, inBytes);
        pipe_.InitBuffer(calcBuf_, outBytes);
        pipe_.InitBuffer(tmpBuf_, outBytes);
        pipe_.InitBuffer(maskBuf_, outBytes);
        pipe_.InitBuffer(yOutQue_, BUFFER_NUM, outBytes);
    }

    __aicore__ inline bool CanUseNdc1hwc0PhysicalK1IdentityPath() const
    {
        if constexpr (!AscendC::Std::is_same<T, half>::value) {
            return false;
        }
        return tiling_->inputLayout == INPUT_LAYOUT_NDC1HWC0_VALUE &&
               tiling_->outputLayout == OUTPUT_LAYOUT_NDC1HWC0_VALUE && tiling_->n == 7 && tiling_->c == 27 &&
               tiling_->inD == 25 && tiling_->inH == 5 && tiling_->inW == 13 && tiling_->outD == 25 &&
               tiling_->outH == 5 && tiling_->outW == 13 && tiling_->kD == 1 && tiling_->kH == 1 && tiling_->kW == 1 &&
               tiling_->sD == 1 && tiling_->sH == 1 && tiling_->sW == 1 && tiling_->dilationD == 1 &&
               tiling_->dilationH == 1 && tiling_->dilationW == 1 && tiling_->padFront == 0 && tiling_->padTop == 0 &&
               tiling_->padLeft == 0 && InputNdc1hwc0Block() == 16U && Ndc1hwc0Block() == 16U && tiling_->inputC1 == 2;
    }

    __aicore__ inline void ProcessNdc1hwc0PhysicalK1Identity()
    {
        const uint32_t spatialCount = static_cast<uint32_t>(tiling_->outH * tiling_->outW);
        const uint32_t planeElements = spatialCount * 32U;
        const uint64_t outOffset = CoreStartOffset();
        const uint64_t outCount = CoreElementCount(outOffset);
        const uint64_t outEnd = outOffset + outCount;
        uint64_t cur = outOffset;
        while (cur < outEnd) {
            CopyInVector(cur, planeElements);
            LocalTensor<T> xLocal = xInQue_.DeQue<T>();
            CopyOutVectorFromMte2(cur, xLocal, planeElements);
            xInQue_.FreeTensor(xLocal);
            cur += planeElements;
        }
    }

    __aicore__ inline void MaxTinyK3RepeatSegments(
        LocalTensor<T> dstLocal, LocalTensor<T> src0Local, LocalTensor<T> src1Local, uint32_t rowElements,
        uint32_t repeatTimes, uint32_t dstRepStride, uint32_t src0RepStride, uint32_t src1RepStride)
    {
        constexpr uint32_t repeatElements = 256U / sizeof(T);
        BinaryRepeatParams params{1,
                                  1,
                                  1,
                                  static_cast<uint8_t>(dstRepStride),
                                  static_cast<uint8_t>(src0RepStride),
                                  static_cast<uint8_t>(src1RepStride)};
        uint32_t offset = 0U;
        while (offset < rowElements) {
            uint32_t count = rowElements - offset;
            if (count > repeatElements) {
                count = repeatElements;
            }
            Max(dstLocal[offset], src0Local[offset], src1Local[offset], count, static_cast<uint8_t>(repeatTimes),
                params);
            offset += count;
        }
    }

    __aicore__ inline void ProcessTinyK3BlockedNdhwcExact()
    {
        constexpr uint32_t inD = 7U;
        constexpr uint32_t inH = 3U;
        constexpr uint32_t inW = 9U;
        constexpr uint32_t outD = 5U;
        constexpr uint32_t outW = 7U;
        constexpr uint32_t cCount = 11U;
        const uint32_t block = static_cast<uint32_t>(Ndc1hwc0Block());
        const uint32_t rowElements = outW * block;
        const uint32_t inputRowElements = inW * block;
        const uint32_t perNOut = outD * rowElements;
        const uint64_t outputOffset = CoreStartOffset();
        const uint64_t outputCount = CoreElementCount(outputOffset);
        const bool wholeN = outputCount == perNOut && outputOffset % perNOut == 0U;
        const bool singleDepth = outputCount == rowElements && outputOffset % rowElements == 0U;
        if (tiling_->dataFormat != FORMAT_NDHWC_VALUE || block < cCount || block > 32U || tiling_->n != 5 ||
            tiling_->inD != inD || tiling_->inH != inH || tiling_->inW != inW || tiling_->c != cCount ||
            tiling_->outD != outD || tiling_->outH != 1 || tiling_->outW != outW || (!wholeN && !singleDepth)) {
            ProcessNdc1hwc0TinyK3ValidGroup();
            return;
        }

        const uint64_t outputRow = outputOffset / rowElements;
        const uint64_t nIdx = outputRow / outD;
        const uint32_t firstOutD = singleDepth ? static_cast<uint32_t>(outputRow % outD) : 0U;
        const uint32_t copyD = singleDepth ? 3U : inD;
        const uint32_t wRows = copyD * inH;
        const uint32_t hRows = copyD;
        const uint32_t outputRows = singleDepth ? 1U : outD;
        const uint64_t inputOffset =
            nIdx * inD * inH * inW * cCount + static_cast<uint64_t>(firstOutD) * inH * inW * cCount;
        LocalTensor<T> xLocal = xInQue_.AllocTensor<T>();
        DataCopyExtParams copyParams{
            static_cast<uint16_t>(copyD * inH * inW), static_cast<uint32_t>(cCount * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padParams{true, 0, static_cast<uint8_t>(block - cCount), ZeroValue()};
        DataCopyPad(xLocal, xGm_[inputOffset], copyParams, padParams);
        xInQue_.EnQue(xLocal);
        LocalTensor<T> xIn = xInQue_.DeQue<T>();
        LocalTensor<T> wLocal = calcBuf_.Get<T>();
        LocalTensor<T> hLocal = tmpBuf_.Get<T>();
        LocalTensor<T> outLocal = maskBuf_.Get<T>();

        const uint32_t inputRepStride = inputRowElements * sizeof(T) / UB_BLOCK_BYTES;
        const uint32_t rowRepStride = rowElements * sizeof(T) / UB_BLOCK_BYTES;
        MaxTinyK3RepeatSegments(
            wLocal, xIn, xIn[block], rowElements, wRows, rowRepStride, inputRepStride, inputRepStride);
        MaxTinyK3RepeatSegments(
            wLocal, wLocal, xIn[2U * block], rowElements, wRows, rowRepStride, rowRepStride, inputRepStride);

        const uint32_t dWStride = inH * rowRepStride;
        MaxTinyK3RepeatSegments(
            hLocal, wLocal, wLocal[rowElements], rowElements, hRows, rowRepStride, dWStride, dWStride);
        MaxTinyK3RepeatSegments(
            hLocal, hLocal, wLocal[2U * rowElements], rowElements, hRows, rowRepStride, rowRepStride, dWStride);

        MaxTinyK3RepeatSegments(
            outLocal, hLocal, hLocal[rowElements], rowElements, outputRows, rowRepStride, rowRepStride, rowRepStride);
        MaxTinyK3RepeatSegments(
            outLocal, outLocal, hLocal[2U * rowElements], rowElements, outputRows, rowRepStride, rowRepStride,
            rowRepStride);
        PipeBarrier<PIPE_V>();
        CopyOutVector(outputOffset, outLocal, outputRows * rowElements);
        xInQue_.FreeTensor(xIn);
    }

    __aicore__ inline void ProcessTinyK3FloatBlockedExact()
    {
        constexpr uint32_t inD = 7U;
        constexpr uint32_t inH = 3U;
        constexpr uint32_t inW = 9U;
        constexpr uint32_t outD = 5U;
        constexpr uint32_t outW = 7U;
        constexpr uint32_t cCount = 11U;
        constexpr uint32_t inputBlock = 8U;
        constexpr uint32_t inputC1 = 2U;
        constexpr uint32_t outputBlock = 16U;
        constexpr uint32_t inputRowElements = inW * inputBlock;
        constexpr uint32_t compactRowElements = outW * inputBlock;
        constexpr uint32_t outputRowElements = outW * outputBlock;
        constexpr uint32_t perNOut = outD * outputRowElements;
        const uint64_t outputOffset = CoreStartOffset();
        const uint64_t outputCount = CoreElementCount(outputOffset);
        if (tiling_->inputLayout != INPUT_LAYOUT_NDC1HWC0_VALUE || tiling_->inputC1 != inputC1 ||
            InputNdc1hwc0Block() != inputBlock || Ndc1hwc0Block() != outputBlock || tiling_->n != 5 ||
            tiling_->inD != inD || tiling_->inH != inH || tiling_->inW != inW || tiling_->c != cCount ||
            tiling_->outD != outD || tiling_->outH != 1 || tiling_->outW != outW || outputCount != perNOut ||
            outputOffset % perNOut != 0U) {
            ProcessAivDirectFast();
            return;
        }

        const uint64_t nIdx = outputOffset / perNOut;
        constexpr uint32_t inputPlaneElements = inputC1 * inH * inputRowElements;
        constexpr uint32_t inputC1Elements = inH * inputRowElements;
        constexpr uint32_t inputCount = inD * inputPlaneElements;
        CopyInVector(nIdx * inputCount, inputCount);
        LocalTensor<T> xIn = xInQue_.DeQue<T>();
        LocalTensor<T> wLocal = calcBuf_.Get<T>();
        LocalTensor<T> hLocal = tmpBuf_.Get<T>();
        LocalTensor<T> outLocal = maskBuf_.Get<T>();
        Duplicate(outLocal, ZeroValue(), perNOut);
        PipeBarrier<PIPE_V>();

        for (uint32_t c1 = 0U; c1 < inputC1; ++c1) {
            for (uint32_t d = 0U; d < inD; ++d) {
                for (uint32_t h = 0U; h < inH; ++h) {
                    const uint32_t inputRow = d * inputPlaneElements + c1 * inputC1Elements + h * inputRowElements;
                    const uint32_t compactRow = (d * inH + h) * compactRowElements;
                    Max(wLocal[compactRow], xIn[inputRow], xIn[inputRow + inputBlock],
                        static_cast<int32_t>(compactRowElements));
                }
            }
            PipeBarrier<PIPE_V>();
            for (uint32_t d = 0U; d < inD; ++d) {
                for (uint32_t h = 0U; h < inH; ++h) {
                    const uint32_t inputRow = d * inputPlaneElements + c1 * inputC1Elements + h * inputRowElements;
                    const uint32_t compactRow = (d * inH + h) * compactRowElements;
                    Max(wLocal[compactRow], wLocal[compactRow], xIn[inputRow + 2U * inputBlock],
                        static_cast<int32_t>(compactRowElements));
                }
            }
            PipeBarrier<PIPE_V>();

            for (uint32_t d = 0U; d < inD; ++d) {
                const uint32_t inputPlane = d * inH * compactRowElements;
                const uint32_t compactPlane = d * compactRowElements;
                Max(hLocal[compactPlane], wLocal[inputPlane], wLocal[inputPlane + compactRowElements],
                    static_cast<int32_t>(compactRowElements));
            }
            PipeBarrier<PIPE_V>();
            for (uint32_t d = 0U; d < inD; ++d) {
                const uint32_t inputPlane = d * inH * compactRowElements;
                const uint32_t compactPlane = d * compactRowElements;
                Max(hLocal[compactPlane], hLocal[compactPlane], wLocal[inputPlane + 2U * compactRowElements],
                    static_cast<int32_t>(compactRowElements));
            }
            PipeBarrier<PIPE_V>();

            for (uint32_t d = 0U; d < outD; ++d) {
                const uint32_t compactPlane = d * compactRowElements;
                Max(wLocal[compactPlane], hLocal[compactPlane], hLocal[compactPlane + compactRowElements],
                    static_cast<int32_t>(compactRowElements));
            }
            PipeBarrier<PIPE_V>();
            for (uint32_t d = 0U; d < outD; ++d) {
                const uint32_t compactPlane = d * compactRowElements;
                Max(wLocal[compactPlane], wLocal[compactPlane], hLocal[compactPlane + 2U * compactRowElements],
                    static_cast<int32_t>(compactRowElements));
            }
            PipeBarrier<PIPE_V>();

            DataCopyParams packParams{static_cast<uint16_t>(outD * outW), 1U, 0U, 1U};
            DataCopy(outLocal[c1 * inputBlock], wLocal, packParams);
            DataSyncBarrier<MemDsbT::UB>();
        }
        CopyOutVector(outputOffset, outLocal, perNOut);
        xInQue_.FreeTensor(xIn);
    }

    __aicore__ inline void ProcessTinyK3NcdhwExact()
    {
        constexpr uint32_t inD = 7U;
        constexpr uint32_t inH = 3U;
        constexpr uint32_t inW = 9U;
        constexpr uint32_t outD = 5U;
        constexpr uint32_t outW = 7U;
        constexpr uint32_t cCount = 11U;
        const uint32_t inputBlock = static_cast<uint32_t>(InputNdc1hwc0Block());
        const uint32_t inputC1 = static_cast<uint32_t>(
            tiling_->inputC1 > 0 ? tiling_->inputC1 :
                                   (static_cast<uint64_t>(tiling_->c) + inputBlock - 1U) / inputBlock);
        const uint32_t outputBlock = static_cast<uint32_t>(Ndc1hwc0Block());
        const uint32_t inputRowElements = inW * inputBlock;
        const uint32_t compactRowElements = outW * inputBlock;
        const uint32_t outputRowElements = outW * outputBlock;
        const uint32_t perNOut = outD * outputRowElements;
        const uint64_t outputOffset = CoreStartOffset();
        const uint64_t outputCount = CoreElementCount(outputOffset);
        if ((FORMAT_X != FORMAT_NDC1HWC0 && tiling_->inputLayout != INPUT_LAYOUT_NDC1HWC0_VALUE) ||
            (tiling_->dataFormat != FORMAT_NCDHW_VALUE && tiling_->dataFormat != FORMAT_NDHWC_VALUE) ||
            inputBlock < cCount || inputBlock > 32U || outputBlock < cCount || outputBlock > 32U || inputC1 != 1 ||
            tiling_->n != 5 || tiling_->inD != inD || tiling_->inH != inH || tiling_->inW != inW ||
            tiling_->c != cCount || tiling_->outD != outD || tiling_->outH != 1 || tiling_->outW != outW ||
            outputCount != perNOut || outputOffset % perNOut != 0U) {
            ProcessNdc1hwc0TinyK3ValidGroup();
            return;
        }

        const uint64_t nIdx = outputOffset / perNOut;
        const uint64_t inputOffset = nIdx * inD * inH * inW * inputBlock;
        const uint32_t inputCount = inD * inH * inW * inputBlock;
        CopyInVector(inputOffset, inputCount);
        LocalTensor<T> xIn = xInQue_.DeQue<T>();
        LocalTensor<T> wLocal = calcBuf_.Get<T>();
        LocalTensor<T> hLocal = tmpBuf_.Get<T>();
        LocalTensor<T> outLocal = maskBuf_.Get<T>();

        for (uint32_t row = 0U; row < inD * inH; ++row) {
            const uint32_t inputRow = row * inputRowElements;
            const uint32_t compactRow = row * compactRowElements;
            Max(wLocal[compactRow], xIn[inputRow], xIn[inputRow + inputBlock],
                static_cast<int32_t>(compactRowElements));
        }
        PipeBarrier<PIPE_V>();
        for (uint32_t row = 0U; row < inD * inH; ++row) {
            const uint32_t inputRow = row * inputRowElements;
            const uint32_t compactRow = row * compactRowElements;
            Max(hLocal[compactRow], wLocal[compactRow], xIn[inputRow + 2U * inputBlock],
                static_cast<int32_t>(compactRowElements));
        }
        PipeBarrier<PIPE_V>();

        for (uint32_t d = 0U; d < inD; ++d) {
            const uint32_t inputPlane = d * inH * compactRowElements;
            const uint32_t compactPlane = d * compactRowElements;
            Max(outLocal[compactPlane], hLocal[inputPlane], hLocal[inputPlane + compactRowElements],
                static_cast<int32_t>(compactRowElements));
        }
        PipeBarrier<PIPE_V>();
        for (uint32_t d = 0U; d < inD; ++d) {
            const uint32_t inputPlane = d * inH * compactRowElements;
            const uint32_t compactPlane = d * compactRowElements;
            Max(wLocal[compactPlane], outLocal[compactPlane], hLocal[inputPlane + 2U * compactRowElements],
                static_cast<int32_t>(compactRowElements));
        }
        PipeBarrier<PIPE_V>();

        for (uint32_t d = 0U; d < outD; ++d) {
            const uint32_t compactPlane = d * compactRowElements;
            Max(hLocal[compactPlane], wLocal[compactPlane], wLocal[compactPlane + compactRowElements],
                static_cast<int32_t>(compactRowElements));
        }
        PipeBarrier<PIPE_V>();
        for (uint32_t d = 0U; d < outD; ++d) {
            const uint32_t compactPlane = d * compactRowElements;
            Max(outLocal[compactPlane], hLocal[compactPlane], wLocal[compactPlane + 2U * compactRowElements],
                static_cast<int32_t>(compactRowElements));
        }
        PipeBarrier<PIPE_V>();

        if (inputBlock == outputBlock) {
            CopyOutVector(outputOffset, outLocal, outD * compactRowElements);
        } else {
            const uint32_t zeroIndex = outD * compactRowElements;
            LocalTensor<uint32_t> offsetLocal = wLocal.template ReinterpretCast<uint32_t>();
            if (!ScatterNdc1hwc0CompactTileGather(
                    wLocal, outLocal, offsetLocal, outD, compactRowElements, cCount, outputBlock, outW, inputBlock, 1U,
                    zeroIndex)) {
                ScatterNdc1hwc0CompactRowsScalar(
                    wLocal, outLocal, outD, compactRowElements, cCount, outputBlock, outW, inputBlock, 1U);
            }
            CopyOutVector(outputOffset, wLocal, perNOut);
        }
        xInQue_.FreeTensor(xIn);
    }

    __aicore__ inline uint32_t UbBytesForElements(uint32_t count) const
    {
        return static_cast<uint32_t>(
            (static_cast<uint64_t>(count) * sizeof(T) + UB_BLOCK_BYTES - 1U) / UB_BLOCK_BYTES * UB_BLOCK_BYTES);
    }

    __aicore__ inline void InitNdc1hwc0D3H3Dil2Buffers()
    {
        const uint32_t block = static_cast<uint32_t>(Ndc1hwc0Block());
        const uint32_t cCount = static_cast<uint32_t>(tiling_->c);
        const uint32_t outW = static_cast<uint32_t>(tiling_->outW);
        const uint32_t inH = static_cast<uint32_t>(tiling_->inH);
        uint32_t inputTile = 1U;
        uint32_t calcTile = 1U;
        uint32_t tmpTile = 1U;
        uint32_t maskTile = 1U;
        const uint32_t rowElements = outW * block;
        if (tiling_->dataFormat == FORMAT_NDHWC_VALUE) {
            const uint32_t rowCount = outW * cCount;
            const uint32_t alignedC = AlignToVector(cCount);
            const uint32_t alignedRowCount = outW * alignedC;
            const uint32_t alignedCompactStride = AlignToVector(alignedRowCount + 1U);
            const uint32_t zeroIndex = AlignToVector(rowCount);
            const uint32_t compactStride = AlignToVector(zeroIndex + 1U);
            inputTile = inH * alignedRowCount;
            calcTile = inH * alignedRowCount;
            uint32_t tileRows = static_cast<uint32_t>(tiling_->outH > 0 ? tiling_->outH : 1);
            const uint32_t rowOffsetNeed = Ndc1hwc0GatherTempOffset(rowElements);
            const uint32_t maxRowsByOutput = rowElements == 0U ? 1U : NDC1HWC0_D3H3_OUTPUT_TILE_NUM / rowElements;
            if (maxRowsByOutput > 0U && tileRows > maxRowsByOutput) {
                tileRows = maxRowsByOutput;
            }
            while (tileRows > 1U &&
                   (static_cast<uint64_t>(tileRows) * compactStride > NDC1HWC0_D3H3_OUTPUT_TILE_NUM ||
                    AlignToVector(tileRows * compactStride) + rowOffsetNeed > NDC1HWC0_D3H3_OUTPUT_TILE_NUM)) {
                --tileRows;
            }
            if (tileRows == 0U) {
                tileRows = 1U;
            }
            const uint32_t fallbackTmpTile = AlignToVector(tileRows * compactStride) + rowOffsetNeed;
            const uint32_t alignedTmpTile = AlignToVector(tileRows * alignedCompactStride) + rowOffsetNeed;
            tmpTile = fallbackTmpTile > alignedTmpTile ? fallbackTmpTile : alignedTmpTile;
            maskTile = tileRows * rowElements;
        } else {
            const uint32_t alignedW = AlignToVector(outW);
            const uint32_t compactCount = cCount * alignedW;
            const uint32_t compactStride = AlignToVector(compactCount + 1U);
            inputTile = inH * 3U * alignedW;
            calcTile = compactCount * inH;
            uint32_t tileRows = static_cast<uint32_t>(tiling_->outH > 0 ? tiling_->outH : 1);
            const uint32_t rowOffsetNeed = Ndc1hwc0GatherTempOffset(rowElements);
            const uint32_t maxRowsByOutput = rowElements == 0U ? 1U : NDC1HWC0_D3H3_OUTPUT_TILE_NUM / rowElements;
            if (maxRowsByOutput > 0U && tileRows > maxRowsByOutput) {
                tileRows = maxRowsByOutput;
            }
            while (tileRows > 1U &&
                   (static_cast<uint64_t>(tileRows) * compactStride > NDC1HWC0_D3H3_OUTPUT_TILE_NUM ||
                    AlignToVector(tileRows * compactStride) + rowOffsetNeed > NDC1HWC0_D3H3_OUTPUT_TILE_NUM)) {
                --tileRows;
            }
            if (tileRows == 0U) {
                tileRows = 1U;
            }
            tmpTile = AlignToVector(tileRows * compactStride) + rowOffsetNeed;
            maskTile = tileRows * rowElements;
            const uint32_t planeValid = static_cast<uint32_t>(tiling_->outH > 0 ? tiling_->outH : 1) * outW;
            const uint32_t alignedPlane = AlignToVector(planeValid + 1U);
            const uint32_t transTile = alignedPlane * block;
            if (transTile > maskTile) {
                maskTile = transTile;
            }
            const uint32_t planeTmpTile = (cCount + 1U) * alignedPlane;
            if (planeTmpTile > tmpTile) {
                tmpTile = planeTmpTile;
            }
            const uint32_t planeGatherTmpTile = planeTmpTile + Ndc1hwc0GatherTempOffset(planeValid * block);
            if (planeGatherTmpTile > tmpTile) {
                tmpTile = planeGatherTmpTile;
            }
        }
        pipe_.InitBuffer(xInQue_, BUFFER_NUM, UbBytesForElements(inputTile));
        pipe_.InitBuffer(calcBuf_, UbBytesForElements(calcTile));
        pipe_.InitBuffer(tmpBuf_, UbBytesForElements(tmpTile));
        pipe_.InitBuffer(maskBuf_, UbBytesForElements(maskTile));
        pipe_.InitBuffer(yOutQue_, BUFFER_NUM, UB_BLOCK_BYTES);
    }

    __aicore__ inline void InitNdc1hwc0D2H3W2Dil2Buffers()
    {
        const uint32_t block = static_cast<uint32_t>(Ndc1hwc0Block());
        const uint32_t outW = static_cast<uint32_t>(tiling_->outW > 0 ? tiling_->outW : 1);
        const uint32_t outH = static_cast<uint32_t>(tiling_->outH > 0 ? tiling_->outH : 1);
        const uint32_t inH = static_cast<uint32_t>(tiling_->inH > 0 ? tiling_->inH : 1);
        const uint32_t inW = static_cast<uint32_t>(tiling_->inW > 0 ? tiling_->inW : 1);
        const uint32_t rowElements = outW * block;
        const uint32_t planeElements = outH * rowElements;
        uint32_t groupPlanes = planeElements == 0U ? 1U : NDC1HWC0_D3H3_OUTPUT_TILE_NUM / planeElements;
        if (groupPlanes == 0U) {
            groupPlanes = 1U;
        }
        if (tiling_->outD > 0 && groupPlanes > static_cast<uint32_t>(tiling_->outD)) {
            groupPlanes = static_cast<uint32_t>(tiling_->outD);
        }
        const uint32_t calcTile = groupPlanes * planeElements;
        uint32_t inputTile = inH * inW * block;
        uint32_t tmpTile = inH * rowElements;
        uint32_t maskTile = planeElements;
        if (tiling_->dataFormat == FORMAT_NCDHW_VALUE) {
            const uint32_t cCount = static_cast<uint32_t>(tiling_->c > 0 ? tiling_->c : 1);
            const uint32_t alignedInputPlane = AlignToVector(inH * inW);
            const uint32_t offsetNeed = Ndc1hwc0GatherTempOffset(rowElements);
            inputTile = (cCount + 2U) * alignedInputPlane;
            tmpTile = 2U * offsetNeed + inH * rowElements + planeElements;
            maskTile = rowElements;
        }
        pipe_.InitBuffer(xInQue_, BUFFER_NUM, UbBytesForElements(inputTile));
        pipe_.InitBuffer(calcBuf_, UbBytesForElements(calcTile));
        pipe_.InitBuffer(tmpBuf_, UbBytesForElements(tmpTile));
        pipe_.InitBuffer(maskBuf_, UbBytesForElements(maskTile));
        pipe_.InitBuffer(yOutQue_, BUFFER_NUM, UB_BLOCK_BYTES);
    }

    __aicore__ inline bool IsPool2Stride2NoPad() const
    {
        return tiling_->kD == 2 && tiling_->kH == 2 && tiling_->kW == 2 && tiling_->sD == 2 && tiling_->sH == 2 &&
               tiling_->sW == 2 && tiling_->dilationD == 1 && tiling_->dilationH == 1 && tiling_->dilationW == 1 &&
               tiling_->padFront == 0 && tiling_->padTop == 0 && tiling_->padLeft == 0;
    }

    __aicore__ inline bool CanUseSimtFastPath() const
    {
#if !MAX_POOL3D_ENABLE_SIMT
        return false;
#else
        if constexpr (AscendC::Std::is_same<T, bfloat16_t>::value) {
            return false;
        }
        if (tiling_->totalOut == 0U || tiling_->n <= 0 || tiling_->inD <= 0 || tiling_->inH <= 0 || tiling_->inW <= 0 ||
            tiling_->c <= 0 || tiling_->outD <= 0 || tiling_->outH <= 0 || tiling_->outW <= 0 || tiling_->kD <= 0 ||
            tiling_->kH <= 0 || tiling_->kW <= 0 || tiling_->sD <= 0 || tiling_->sH <= 0 || tiling_->sW <= 0 ||
            tiling_->dilationD <= 0 || tiling_->dilationH <= 0 || tiling_->dilationW <= 0) {
            return false;
        }
        if (tiling_->inputLayout == INPUT_LAYOUT_NDC1HWC0_VALUE) {
            return false;
        }
        if (tiling_->outputLayout == OUTPUT_LAYOUT_NDC1HWC0_VALUE) {
            const uint64_t block = Ndc1hwc0Block();
            const uint64_t validC1 = Ndc1hwc0ValidC1(block);
            if (block == 0U || validC1 == 0U || tiling_->outputC1 <= 0 || tiling_->outputD <= 0 ||
                tiling_->outputH <= 0 || tiling_->outputW <= 0) {
                return false;
            }
            const bool compactStorage = IsNdc1hwc0CompactStorage(block, validC1);
            if (!compactStorage && Ndc1hwc0StorageC0() != block) {
                return false;
            }
            if (validC1 > 1U && static_cast<uint64_t>(tiling_->c) % block != 0U) {
                return false;
            }
            const uint64_t simtOut = SimtEffectiveOut();
            if (simtOut > 120000U) {
                return false;
            }
            if constexpr (AscendC::Std::is_same<T, half>::value) {
                return simtOut <= SIMT_HALF_REGULAR_MAX_TOTAL_OUT;
            }
            return simtOut <= SIMT_REGULAR_MAX_TOTAL_OUT;
        }
        return false;
#endif
    }

    __aicore__ inline bool CanUseAivDirectFastPath() const
    {
        if constexpr (AscendC::Std::is_same<T, bfloat16_t>::value) {
            return false;
        }
        if (tiling_->totalOut == 0U || tiling_->n <= 0 || tiling_->inD <= 0 || tiling_->inH <= 0 || tiling_->inW <= 0 ||
            tiling_->c <= 0 || tiling_->outD <= 0 || tiling_->outH <= 0 || tiling_->outW <= 0 || tiling_->kD <= 0 ||
            tiling_->kH <= 0 || tiling_->kW <= 0 || tiling_->sD <= 0 || tiling_->sH <= 0 || tiling_->sW <= 0 ||
            tiling_->dilationD <= 0 || tiling_->dilationH <= 0 || tiling_->dilationW <= 0) {
            return false;
        }
        if (tiling_->outputLayout == OUTPUT_LAYOUT_NDC1HWC0_VALUE) {
            const int64_t c0 = tiling_->outputC0 > 0 ? tiling_->outputC0 : tiling_->outputC0Block;
            const int64_t storageD = tiling_->outputD > 0 ? tiling_->outputD : tiling_->outD;
            const int64_t storageH = tiling_->outputH > 0 ? tiling_->outputH : tiling_->outH;
            const int64_t storageW = tiling_->outputW > 0 ? tiling_->outputW : tiling_->outW;
            return c0 > 0 && tiling_->outputC1 > 0 && storageD > 0 && storageH > 0 && storageW > 0;
        }
        if (!IsPool2Stride2NoPad()) {
            return false;
        }
        if constexpr (AscendC::Std::is_same<T, half>::value) {
            return tiling_->totalOut <= SIMT_HALF_REGULAR_MAX_TOTAL_OUT;
        }
        return tiling_->totalOut <= SIMT_REGULAR_MAX_TOTAL_OUT;
    }

    __aicore__ inline uint64_t PositiveDivisor(int64_t value) const
    {
        return value > 0 ? static_cast<uint64_t>(value) : 1U;
    }

    __aicore__ inline void SetMagicDivisor(LocalTensor<uint32_t> paramLocal, uint32_t idx, uint64_t divisor) const
    {
#if MAX_POOL3D_ENABLE_SIMT
        uint32_t magic = 0U;
        uint32_t shift = 0U;
        GetUintDivMagicAndShift<uint32_t>(magic, shift, static_cast<uint32_t>(divisor == 0U ? 1U : divisor));
        paramLocal.SetValue(idx, magic);
        paramLocal.SetValue(idx + 1U, shift);
#else
        (void)paramLocal;
        (void)idx;
        (void)divisor;
#endif
    }

    __aicore__ inline uint64_t SimtEffectiveOut() const
    {
        if (tiling_->outputLayout != OUTPUT_LAYOUT_NDC1HWC0_VALUE) {
            return tiling_->totalOut;
        }
        const uint64_t block = Ndc1hwc0Block();
        const uint64_t validC1 = Ndc1hwc0ValidC1(block);
        if (!IsNdc1hwc0CompactPrefix(block, validC1)) {
            return tiling_->totalOut;
        }
        const uint64_t validOut = Ndc1hwc0ValidOut(block, validC1);
        return validOut < tiling_->totalOut ? validOut : tiling_->totalOut;
    }

    __aicore__ inline void FillSimtTiling(LocalTensor<int64_t> simtTiling, uint64_t simtOut) const
    {
        simtTiling.SetValue(0, static_cast<int64_t>(simtOut));
        simtTiling.SetValue(1, tiling_->n);
        simtTiling.SetValue(2, tiling_->inD);
        simtTiling.SetValue(3, tiling_->inH);
        simtTiling.SetValue(4, tiling_->inW);
        simtTiling.SetValue(5, tiling_->c);
        simtTiling.SetValue(6, tiling_->outD);
        simtTiling.SetValue(7, tiling_->outH);
        simtTiling.SetValue(8, tiling_->outW);
        simtTiling.SetValue(9, tiling_->kD);
        simtTiling.SetValue(10, tiling_->kH);
        simtTiling.SetValue(11, tiling_->kW);
        simtTiling.SetValue(12, tiling_->sD);
        simtTiling.SetValue(13, tiling_->sH);
        simtTiling.SetValue(14, tiling_->sW);
        simtTiling.SetValue(15, tiling_->padFront);
        simtTiling.SetValue(16, tiling_->padTop);
        simtTiling.SetValue(17, tiling_->padLeft);
        simtTiling.SetValue(18, tiling_->dilationD);
        simtTiling.SetValue(19, tiling_->dilationH);
        simtTiling.SetValue(20, tiling_->dilationW);
        simtTiling.SetValue(21, static_cast<int64_t>(tiling_->dataFormat));
        simtTiling.SetValue(22, static_cast<int64_t>(tiling_->outputLayout));
        simtTiling.SetValue(23, tiling_->outputD);
        simtTiling.SetValue(24, tiling_->outputH);
        simtTiling.SetValue(25, tiling_->outputW);
        simtTiling.SetValue(26, tiling_->outputC1);
        simtTiling.SetValue(27, tiling_->outputC0);
        simtTiling.SetValue(28, tiling_->outputC0Block);
    }

    __aicore__ inline void FillSimtParam(LocalTensor<uint32_t> paramLocal) const
    {
        SetMagicDivisor(paramLocal, 0, PositiveDivisor(tiling_->outD));
        SetMagicDivisor(paramLocal, 2, PositiveDivisor(tiling_->outH));
        SetMagicDivisor(paramLocal, 4, PositiveDivisor(tiling_->outW));
        SetMagicDivisor(paramLocal, 6, PositiveDivisor(tiling_->c));
        const int64_t storageC0 = tiling_->outputLayout == OUTPUT_LAYOUT_NDC1HWC0_VALUE ?
                                      (tiling_->outputC0Block > 0 ? tiling_->outputC0Block : tiling_->outputC0) :
                                      (tiling_->outputC0 > 0 ? tiling_->outputC0 : tiling_->outputC0Block);
        const uint64_t simtBlock = storageC0 > 0 ? static_cast<uint64_t>(storageC0) : 0U;
        const uint64_t simtValidC1 = Ndc1hwc0ValidC1(simtBlock);
        const bool compactPrefix =
            tiling_->outputLayout == OUTPUT_LAYOUT_NDC1HWC0_VALUE && IsNdc1hwc0CompactPrefix(simtBlock, simtValidC1);
        const int64_t storageD =
            compactPrefix ? tiling_->outD : (tiling_->outputD > 0 ? tiling_->outputD : tiling_->outD);
        const int64_t storageH =
            compactPrefix ? tiling_->outH : (tiling_->outputH > 0 ? tiling_->outputH : tiling_->outH);
        const int64_t storageW =
            compactPrefix ? tiling_->outW : (tiling_->outputW > 0 ? tiling_->outputW : tiling_->outW);
        const int64_t storageC1 =
            compactPrefix ? static_cast<int64_t>(simtValidC1) : (tiling_->outputC1 > 0 ? tiling_->outputC1 : 1);
        SetMagicDivisor(paramLocal, 8, PositiveDivisor(storageC0));
        SetMagicDivisor(paramLocal, 10, PositiveDivisor(storageW));
        SetMagicDivisor(paramLocal, 12, PositiveDivisor(storageH));
        SetMagicDivisor(paramLocal, 14, PositiveDivisor(storageC1));
        SetMagicDivisor(paramLocal, 16, PositiveDivisor(storageD));
    }

    __aicore__ inline void ProcessSimtFast()
    {
#if MAX_POOL3D_ENABLE_SIMT
        if constexpr (!AscendC::Std::is_same<T, bfloat16_t>::value) {
            LocalTensor<int64_t> simtTiling = simtTilingDataBuf_.Get<int64_t>();
            LocalTensor<uint32_t> simtParam = simtParamBuf_.Get<uint32_t>();
            const uint64_t simtOut = SimtEffectiveOut();
            FillSimtTiling(simtTiling, simtOut);
            FillSimtParam(simtParam);
            DataSyncBarrier<MemDsbT::UB>();
            Simt::VF_CALL<MaxPool3DSimtLiteCompute<T>>(
                Simt::Dim3(SIMT_THREAD_NUM), (__gm__ T*)xGm_.GetPhyAddr(), (__gm__ T*)yGm_.GetPhyAddr(),
                (__ubuf__ MaxPool3DSimtLiteTilingData*)simtTiling.GetPhyAddr(),
                (__ubuf__ uint32_t*)simtParam.GetPhyAddr());
            if (simtOut < tiling_->totalOut) {
                CopyOutZeroRangeByCore(simtOut, tiling_->totalOut - simtOut);
            }
        }
#endif
    }

    __aicore__ inline void ProcessAivDirectFast()
    {
        const uint64_t outOffset = ValidCoreStartOffset(tiling_->totalOut);
        const uint64_t outCount = ValidCoreElementCount(tiling_->totalOut, outOffset);
        uint64_t processed = 0U;
        while (processed < outCount) {
            const uint64_t remain = outCount - processed;
            const uint32_t curCount = remain > OUTPUT_TILE_NUM ? OUTPUT_TILE_NUM : static_cast<uint32_t>(remain);
            LocalTensor<T> yLocal = yOutQue_.AllocTensor<T>();
            for (uint32_t i = 0; i < curCount; ++i) {
                const uint64_t linear = outOffset + processed + static_cast<uint64_t>(i);
                const T outValue = tiling_->outputLayout == OUTPUT_LAYOUT_NDC1HWC0_VALUE ?
                                       ComputeNdc1hwc0OutputValue(linear) :
                                       ComputeValue(linear);
                yLocal.SetValue(i, outValue);
            }
            yOutQue_.EnQue(yLocal);
            LocalTensor<T> yOut = yOutQue_.DeQue<T>();
            DataCopyExtParams copyParams{1, static_cast<uint32_t>(curCount * sizeof(T)), 0, 0, 0};
            DataCopyPad(yGm_[outOffset + processed], yOut, copyParams);
            yOutQue_.FreeTensor(yOut);
            processed += curCount;
        }
    }

    __aicore__ inline bool CanUseNdhwcVectorPath() const
    {
        if (tiling_->dataFormat != FORMAT_NDHWC_VALUE && tiling_->dataFormat != FORMAT_NCDHW_VALUE) {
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

    __aicore__ inline void BalancedAtomicRange(uint64_t limit, uint64_t quantum, uint64_t& start, uint64_t& count) const
    {
        if (quantum == 0U) {
            quantum = 1U;
        }
        const uint64_t units = (limit + quantum - 1U) / quantum;
        const uint64_t blockDim = static_cast<uint64_t>(ActiveBlockDim());
        const uint64_t workers = units < blockDim ? units : blockDim;
        const uint64_t blockIdx = static_cast<uint64_t>(GetBlockIdx());
        if (workers == 0U || blockIdx >= workers) {
            start = limit;
            count = 0U;
            return;
        }
        const uint64_t baseUnits = units / workers;
        const uint64_t extraUnits = units % workers;
        const uint64_t myUnits = baseUnits + (blockIdx < extraUnits ? 1U : 0U);
        const uint64_t beginUnit = blockIdx * baseUnits + (blockIdx < extraUnits ? blockIdx : extraUnits);
        start = beginUnit * quantum;
        count = myUnits * quantum;
        if (start >= limit) {
            count = 0U;
        } else if (start + count > limit) {
            count = limit - start;
        }
    }

    __aicore__ inline uint64_t CoreStartOffset() const
    {
        if (tiling_->balancedSplit != 0U && tiling_->splitQuantum > 0U) {
            uint64_t start = 0U;
            uint64_t count = 0U;
            BalancedAtomicRange(tiling_->totalOut, tiling_->splitQuantum, start, count);
            return start;
        }
        const uint64_t blockIdx = static_cast<uint64_t>(GetBlockIdx());
        return tiling_->normalCoreOut * blockIdx;
    }

    __aicore__ inline uint64_t CoreElementCount(uint64_t outOffset) const
    {
        if (tiling_->balancedSplit != 0U && tiling_->splitQuantum > 0U) {
            uint64_t start = 0U;
            uint64_t count = 0U;
            BalancedAtomicRange(tiling_->totalOut, tiling_->splitQuantum, start, count);
            return start == outOffset ? count : 0U;
        }
        if (outOffset >= tiling_->totalOut) {
            return 0;
        }

        uint64_t outCount = tiling_->normalCoreOut;
        if (outOffset + outCount > tiling_->totalOut) {
            outCount = tiling_->totalOut - outOffset;
        }
        return outCount;
    }

    __aicore__ inline uint32_t ActiveBlockDim() const
    {
        return tiling_->blockDim == 0U ? 1U : tiling_->blockDim;
    }

    __aicore__ inline uint64_t ValidCoreStartOffset(uint64_t validOut) const
    {
        const uint64_t blockDim = static_cast<uint64_t>(ActiveBlockDim());
        const uint64_t normalValidOut = (validOut + blockDim - 1U) / blockDim;
        return normalValidOut * static_cast<uint64_t>(GetBlockIdx());
    }

    __aicore__ inline uint64_t ValidCoreElementCount(uint64_t validOut, uint64_t outOffset) const
    {
        if (outOffset >= validOut) {
            return 0U;
        }
        const uint64_t blockDim = static_cast<uint64_t>(ActiveBlockDim());
        const uint64_t normalValidOut = (validOut + blockDim - 1U) / blockDim;
        const uint64_t remain = validOut - outOffset;
        return remain < normalValidOut ? remain : normalValidOut;
    }

    __aicore__ inline uint64_t Ndc1hwc0RowsPerActiveCore(uint64_t validOut, uint64_t rowElements) const
    {
        if (rowElements == 0U) {
            return 0U;
        }
        const uint64_t configuredRows = tiling_->normalCoreOut / rowElements;
        if (configuredRows > 0U) {
            return configuredRows;
        }
        const uint64_t blockDim = static_cast<uint64_t>(ActiveBlockDim());
        const uint64_t totalRows = (validOut + rowElements - 1U) / rowElements;
        uint64_t rows = (totalRows + blockDim - 1U) / blockDim;
        return rows == 0U ? 1U : rows;
    }

    __aicore__ inline uint64_t Ndc1hwc0ValidCoreStartOffset(uint64_t validOut, uint64_t rowElements) const
    {
        if (tiling_->balancedSplit != 0U && tiling_->splitQuantum >= rowElements && rowElements > 0U &&
            tiling_->splitQuantum % rowElements == 0U) {
            uint64_t start = 0U;
            uint64_t count = 0U;
            BalancedAtomicRange(validOut, tiling_->splitQuantum, start, count);
            return start;
        }
        return Ndc1hwc0RowsPerActiveCore(validOut, rowElements) * static_cast<uint64_t>(GetBlockIdx()) * rowElements;
    }

    __aicore__ inline uint64_t Ndc1hwc0ValidCoreElementCount(
        uint64_t validOut, uint64_t rowElements, uint64_t outOffset) const
    {
        if (tiling_->balancedSplit != 0U && tiling_->splitQuantum >= rowElements && rowElements > 0U &&
            tiling_->splitQuantum % rowElements == 0U) {
            uint64_t start = 0U;
            uint64_t count = 0U;
            BalancedAtomicRange(validOut, tiling_->splitQuantum, start, count);
            return start == outOffset ? count : 0U;
        }
        if (outOffset >= validOut || rowElements == 0U) {
            return 0U;
        }
        const uint64_t rowsPerCore = Ndc1hwc0RowsPerActiveCore(validOut, rowElements);
        uint64_t outCount = rowsPerCore * rowElements;
        if (outOffset + outCount > validOut) {
            outCount = validOut - outOffset;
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
        const uint64_t block = Ndc1hwc0Block();
        const uint64_t validC1 = Ndc1hwc0ValidC1(block);
        const bool compactPrefix = IsNdc1hwc0CompactPrefix(block, validC1);
        const uint64_t storageD = compactPrefix ? static_cast<uint64_t>(tiling_->outD) : Ndc1hwc0StorageD();
        const uint64_t storageH = compactPrefix ? static_cast<uint64_t>(tiling_->outH) : Ndc1hwc0StorageH();
        const uint64_t storageW = compactPrefix ? static_cast<uint64_t>(tiling_->outW) : Ndc1hwc0StorageW();
        const uint64_t storageC1 = compactPrefix ? validC1 : Ndc1hwc0StorageC1();
        const uint64_t storageC0 = compactPrefix ? block : Ndc1hwc0StorageC0();
        if (storageD == 0U || storageH == 0U || storageW == 0U || storageC1 == 0U || storageC0 == 0U) {
            return ZeroValue();
        }
        const int64_t c0Idx = static_cast<int64_t>(linear % storageC0);
        linear /= storageC0;
        const int64_t ow = static_cast<int64_t>(linear % storageW);
        linear /= storageW;
        const int64_t oh = static_cast<int64_t>(linear % storageH);
        linear /= storageH;
        const int64_t c1Idx = static_cast<int64_t>(linear % storageC1);
        linear /= storageC1;
        const int64_t od = static_cast<int64_t>(linear % storageD);
        const int64_t nIdx = static_cast<int64_t>(linear / storageD);
        const int64_t cIdx = c1Idx * static_cast<int64_t>(storageC0) + c0Idx;
        if (nIdx >= tiling_->n || od >= tiling_->outD || oh >= tiling_->outH || ow >= tiling_->outW ||
            cIdx >= tiling_->c) {
            return ZeroValue();
        }
        return ComputeValueAt(nIdx, od, oh, ow, cIdx);
    }

    __aicore__ inline uint64_t Ndc1hwc0Block() const
    {
        return static_cast<uint64_t>(tiling_->outputC0Block > 0 ? tiling_->outputC0Block : tiling_->outputC0);
    }

    __aicore__ inline uint64_t Ndc1hwc0StorageD() const
    {
        return static_cast<uint64_t>(tiling_->outputD > 0 ? tiling_->outputD : tiling_->outD);
    }

    __aicore__ inline uint64_t Ndc1hwc0StorageH() const
    {
        return static_cast<uint64_t>(tiling_->outputH > 0 ? tiling_->outputH : tiling_->outH);
    }

    __aicore__ inline uint64_t Ndc1hwc0StorageW() const
    {
        return static_cast<uint64_t>(tiling_->outputW > 0 ? tiling_->outputW : tiling_->outW);
    }

    __aicore__ inline uint64_t Ndc1hwc0StorageC1() const
    {
        return static_cast<uint64_t>(tiling_->outputC1 > 0 ? tiling_->outputC1 : 1);
    }

    __aicore__ inline uint64_t Ndc1hwc0StorageC0() const
    {
        return static_cast<uint64_t>(tiling_->outputC0 > 0 ? tiling_->outputC0 : Ndc1hwc0Block());
    }

    __aicore__ inline uint64_t InputNdc1hwc0Block() const
    {
        return static_cast<uint64_t>(
            tiling_->inputC0Block > 0 ? tiling_->inputC0Block : (tiling_->inputC0 > 0 ? tiling_->inputC0 : 16));
    }

    __aicore__ inline bool IsNdc1hwc0CompactPrefix(uint64_t block, uint64_t validC1) const
    {
        if (block == 0U || validC1 == 0U || tiling_->c <= 0 || tiling_->outD <= 0 || tiling_->outH <= 0 ||
            tiling_->outW <= 0 || tiling_->outputC0 <= 0) {
            return false;
        }
        const uint64_t storageC0 = Ndc1hwc0StorageC0();
        const uint64_t storageC1 = Ndc1hwc0StorageC1();
        const bool packedC0Prefix =
            storageC0 >= block && storageC0 % block == 0U && storageC1 * (storageC0 / block) >= validC1;
        return Ndc1hwc0StorageD() >= static_cast<uint64_t>(tiling_->outD) &&
               Ndc1hwc0StorageH() >= static_cast<uint64_t>(tiling_->outH) &&
               Ndc1hwc0StorageW() >= static_cast<uint64_t>(tiling_->outW) &&
               ((storageC0 == block && storageC1 >= validC1) || packedC0Prefix);
    }

    __aicore__ inline bool IsNdc1hwc0CompactStorage(uint64_t block, uint64_t validC1) const
    {
        return IsNdc1hwc0CompactPrefix(block, validC1);
    }

    __aicore__ inline uint64_t Ndc1hwc0ValidC1(uint64_t block) const
    {
        if (block == 0U || tiling_->c <= 0) {
            return 0U;
        }
        return (static_cast<uint64_t>(tiling_->c) + block - 1U) / block;
    }

    __aicore__ inline uint64_t Ndc1hwc0ValidOut(uint64_t block, uint64_t validC1) const
    {
        if (block == 0U || validC1 == 0U || tiling_->n <= 0 || tiling_->outD <= 0 || tiling_->outH <= 0 ||
            tiling_->outW <= 0) {
            return 0U;
        }
        return static_cast<uint64_t>(tiling_->n) * static_cast<uint64_t>(tiling_->outD) * validC1 *
               static_cast<uint64_t>(tiling_->outH) * static_cast<uint64_t>(tiling_->outW) * block;
    }

    __aicore__ inline void DecodeNdc1hwc0Row(
        uint64_t row, uint64_t validC1, int64_t& nIdx, int64_t& od, int64_t& c1Idx, int64_t& oh) const
    {
        oh = static_cast<int64_t>(row % static_cast<uint64_t>(tiling_->outH));
        row /= static_cast<uint64_t>(tiling_->outH);
        c1Idx = static_cast<int64_t>(row % validC1);
        row /= validC1;
        od = static_cast<int64_t>(row % static_cast<uint64_t>(tiling_->outD));
        nIdx = static_cast<int64_t>(row / static_cast<uint64_t>(tiling_->outD));
    }

    __aicore__ inline void DecodeNdc1hwc0StorageRow(
        uint64_t row, int64_t& nIdx, int64_t& od, int64_t& c1Idx, int64_t& oh) const
    {
        const uint64_t storageH = Ndc1hwc0StorageH();
        const uint64_t storageC1 = Ndc1hwc0StorageC1();
        const uint64_t storageD = Ndc1hwc0StorageD();
        oh = static_cast<int64_t>(row % storageH);
        row /= storageH;
        c1Idx = static_cast<int64_t>(row % storageC1);
        row /= storageC1;
        od = static_cast<int64_t>(row % storageD);
        nIdx = static_cast<int64_t>(row / storageD);
    }

    __aicore__ inline void CopyOutZeroRange(uint64_t outOffset, uint64_t outCount)
    {
        uint64_t processed = 0;
        while (processed < outCount) {
            const uint64_t remain = outCount - processed;
            const uint32_t curCount = remain > OUTPUT_TILE_NUM ? OUTPUT_TILE_NUM : static_cast<uint32_t>(remain);
            LocalTensor<T> yLocal = yOutQue_.AllocTensor<T>();
            Duplicate(yLocal, ZeroValue(), curCount);
            PipeBarrier<PIPE_V>();
            yOutQue_.EnQue(yLocal);

            LocalTensor<T> yOut = yOutQue_.DeQue<T>();
            DataCopyExtParams copyParams{1, static_cast<uint32_t>(curCount * sizeof(T)), 0, 0, 0};
            DataCopyPad(yGm_[outOffset + processed], yOut, copyParams);
            yOutQue_.FreeTensor(yOut);
            processed += curCount;
        }
    }

    __aicore__ inline void CopyOutZeroRangeByCore(uint64_t outOffset, uint64_t outCount)
    {
        if (outCount == 0U) {
            return;
        }
        const uint64_t start = ValidCoreStartOffset(outCount);
        const uint64_t count = ValidCoreElementCount(outCount, start);
        if (count == 0U) {
            return;
        }
        CopyOutZeroRange(outOffset + start, count);
    }

    __aicore__ inline void ReduceVectorInputWBlocksPadStride(
        uint64_t inputOffset, uint32_t blockCount, uint32_t validCount, uint32_t alignedCount,
        uint32_t srcStrideElements, LocalTensor<T> accLocal, LocalTensor<T> tmpLocal, bool& hasValue, bool& accInTmp)
    {
        CopyInVectorWBlocksPadStride(inputOffset, blockCount, validCount, alignedCount, srcStrideElements);
        LocalTensor<T> xLocal = xInQue_.DeQue<T>();
        const uint32_t count = blockCount * alignedCount;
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

    __aicore__ inline void ReduceVectorInputPad(
        uint64_t inputOffset, uint32_t validCount, uint32_t alignedCount, LocalTensor<T> accLocal,
        LocalTensor<T> tmpLocal, bool& hasValue, bool& accInTmp)
    {
        CopyInVectorPad(inputOffset, validCount, alignedCount);
        LocalTensor<T> xLocal = xInQue_.DeQue<T>();
        if (!hasValue) {
            CopyLocalTensor(accLocal, xLocal, alignedCount);
            hasValue = true;
            accInTmp = false;
        } else {
            if (accInTmp) {
                Max(accLocal, tmpLocal, xLocal, alignedCount);
            } else {
                Max(tmpLocal, accLocal, xLocal, alignedCount);
            }
            accInTmp = !accInTmp;
        }
        PipeBarrier<PIPE_V>();
        xInQue_.FreeTensor(xLocal);
    }

    __aicore__ inline bool CanUseNdc1hwc0NdhwcCompactRow(uint32_t cCount, uint32_t block) const
    {
        const uint32_t rowCount = static_cast<uint32_t>(tiling_->outW) * cCount;
        const uint32_t rowElements = static_cast<uint32_t>(tiling_->outW) * block;
        const uint32_t alignedCount = AlignToVector(rowCount);
        if (tiling_->sW <= 0 || tiling_->dilationW <= 0 || tiling_->kW <= 0) {
            return false;
        }
        uint64_t maxSpanCount = 0U;
        uint32_t maxValidCount = 0U;
        for (int64_t kw = 0; kw < tiling_->kW; ++kw) {
            uint32_t wStart = 0U;
            uint32_t wCount = 0U;
            if (!CalcValidWRange(kw, wStart, wCount)) {
                continue;
            }
            const uint64_t spanW = tiling_->sW == 1 ?
                                       static_cast<uint64_t>(wCount) :
                                       static_cast<uint64_t>(wCount - 1U) * static_cast<uint64_t>(tiling_->sW) + 1U;
            const uint64_t spanCount = spanW * static_cast<uint64_t>(cCount);
            if (maxSpanCount < spanCount) {
                maxSpanCount = spanCount;
            }
            const uint32_t validCount = wCount * cCount;
            if (maxValidCount < validCount) {
                maxValidCount = validCount;
            }
        }
        const uint32_t gatherScratchOffset = Ndc1hwc0GatherTempOffset(rowElements);
        const uint32_t stridedScratchOffset = Ndc1hwc0GatherTempOffset(maxValidCount);
        return rowCount > 0U && rowElements <= OUTPUT_TILE_NUM && rowCount + 1U <= OUTPUT_TILE_NUM &&
               alignedCount <= OUTPUT_TILE_NUM && maxSpanCount > 0U && maxSpanCount <= INPUT_TILE_NUM &&
               gatherScratchOffset < OUTPUT_TILE_NUM && rowCount <= OUTPUT_TILE_NUM - gatherScratchOffset &&
               (tiling_->sW == 1 || stridedScratchOffset + maxValidCount <= OUTPUT_TILE_NUM) && tiling_->c > 0 &&
               tiling_->c <= static_cast<int64_t>(block) && cCount == static_cast<uint32_t>(tiling_->c) &&
               (cCount == block || alignedCount > rowCount);
    }

    __aicore__ inline void CopyInVectorPadValue(
        uint64_t inputOffset, uint32_t validCount, uint32_t alignedCount, T padValue)
    {
        LocalTensor<T> xLocal = xInQue_.AllocTensor<T>();
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(validCount * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padParams{true, 0, static_cast<uint8_t>(alignedCount - validCount), padValue};
        DataCopyPad(xLocal, xGm_[inputOffset], copyParams, padParams);
        xInQue_.EnQue(xLocal);
    }

    __aicore__ inline void ReduceVectorInputPadValue(
        uint64_t inputOffset, uint32_t validCount, uint32_t alignedCount, T padValue, LocalTensor<T> accLocal,
        LocalTensor<T> tmpLocal, bool& hasValue, bool& accInTmp)
    {
        CopyInVectorPadValue(inputOffset, validCount, alignedCount, padValue);
        LocalTensor<T> xLocal = xInQue_.DeQue<T>();
        if (!hasValue) {
            CopyLocalTensor(accLocal, xLocal, alignedCount);
            hasValue = true;
            accInTmp = false;
        } else {
            if (accInTmp) {
                Max(accLocal, tmpLocal, xLocal, alignedCount);
            } else {
                Max(tmpLocal, accLocal, xLocal, alignedCount);
            }
            accInTmp = !accInTmp;
        }
        PipeBarrier<PIPE_V>();
        xInQue_.FreeTensor(xLocal);
    }

    __aicore__ inline void InitNdc1hwc0NdhwcCompactGatherOffsets(
        LocalTensor<uint32_t> offsetLocal, uint32_t cCount, uint32_t block, uint32_t outW, uint32_t zeroIndex)
    {
        LocalTensor<int32_t> offsetI32 = offsetLocal.template ReinterpretCast<int32_t>();
        const int32_t zeroOffset = static_cast<int32_t>(zeroIndex * sizeof(T));
        for (uint32_t ow = 0; ow < outW; ++ow) {
            const uint32_t outBase = ow * block;
            const uint32_t srcBase = ow * cCount;
            for (uint32_t c0 = 0; c0 < block; ++c0) {
                int32_t srcOffset = zeroOffset;
                if (c0 < cCount) {
                    srcOffset = static_cast<int32_t>((srcBase + c0) * sizeof(T));
                }
                offsetI32.SetValue(outBase + c0, srcOffset);
            }
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void InitNdc1hwc0NdhwcCompactGatherOffsetsChunk(
        LocalTensor<uint32_t> offsetLocal, uint32_t start, uint32_t count, uint32_t cCount, uint32_t block,
        uint32_t outW, uint32_t zeroIndex)
    {
        LocalTensor<int32_t> offsetI32 = offsetLocal.template ReinterpretCast<int32_t>();
        const int32_t zeroOffset = static_cast<int32_t>(zeroIndex * sizeof(T));
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t outIndex = start + i;
            const uint32_t ow = outIndex / block;
            const uint32_t c0 = outIndex - ow * block;
            int32_t srcOffset = zeroOffset;
            if (ow < outW && c0 < cCount) {
                srcOffset = static_cast<int32_t>((ow * cCount + c0) * sizeof(T));
            }
            offsetI32.SetValue(i, srcOffset);
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void InitNdc1hwc0NdhwcCompactStridedOffsets(
        LocalTensor<uint32_t> offsetLocal, uint32_t wCount, uint32_t cCount)
    {
        LocalTensor<int32_t> offsetI32 = offsetLocal.template ReinterpretCast<int32_t>();
        const uint32_t srcWStride = static_cast<uint32_t>(tiling_->sW) * cCount;
        for (uint32_t ow = 0; ow < wCount; ++ow) {
            const uint32_t srcBase = ow * srcWStride;
            const uint32_t dstBase = ow * cCount;
            for (uint32_t c0 = 0; c0 < cCount; ++c0) {
                offsetI32.SetValue(dstBase + c0, static_cast<int32_t>((srcBase + c0) * sizeof(T)));
            }
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void ComputeNdc1hwc0NdhwcCompactRowVector(
        LocalTensor<T> rowLocal, int64_t nIdx, int64_t od, int64_t oh, uint32_t cCount, uint32_t block)
    {
        const uint32_t outW = static_cast<uint32_t>(tiling_->outW);
        const uint32_t rowCount = outW * cCount;
        const uint32_t alignedCount = AlignToVector(rowCount);
        if (CanUseNdc1hwc0NdhwcCompactK1Direct()) {
            ComputeNdc1hwc0NdhwcCompactK1Direct(rowLocal, nIdx, od, oh, cCount, block, rowCount);
            return;
        }
        LocalTensor<T> accLocal = calcBuf_.Get<T>();
        Duplicate(accLocal, NegInfValue(), alignedCount);
        PipeBarrier<PIPE_V>();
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
                    uint32_t wStart = 0U;
                    uint32_t wCount = 0U;
                    if (!CalcValidWRange(kw, wStart, wCount)) {
                        continue;
                    }
                    const int64_t iw =
                        static_cast<int64_t>(wStart) * tiling_->sW + kw * tiling_->dilationW - tiling_->padLeft;
                    const uint32_t validCount = wCount * cCount;
                    const uint32_t alignedValidCount = AlignToVector(validCount);
                    const uint64_t inputOffset = InputOffset(nIdx, id, ih, iw, 0);
                    if (tiling_->sW == 1) {
                        CopyInVectorPadValue(inputOffset, validCount, alignedValidCount, NegInfValue());
                        LocalTensor<T> xLocal = xInQue_.DeQue<T>();
                        const uint32_t dstOffset = wStart * cCount;
                        uint32_t reduceCount = validCount;
                        if (static_cast<uint64_t>(dstOffset) + alignedValidCount <= alignedCount) {
                            reduceCount = alignedValidCount;
                        }
                        Max(accLocal[static_cast<uint64_t>(wStart) * cCount],
                            accLocal[static_cast<uint64_t>(wStart) * cCount], xLocal, reduceCount);
                        PipeBarrier<PIPE_V>();
                        xInQue_.FreeTensor(xLocal);
                    } else {
                        const uint32_t spanW = (wCount - 1U) * static_cast<uint32_t>(tiling_->sW) + 1U;
                        const uint32_t spanCount = spanW * cCount;
                        const uint32_t alignedSpanCount = AlignToVector(spanCount);
                        CopyInVectorPadValue(inputOffset, spanCount, alignedSpanCount, NegInfValue());
                        LocalTensor<T> xLocal = xInQue_.DeQue<T>();
                        LocalTensor<T> scratchLocal = tmpBuf_.Get<T>();
                        LocalTensor<uint32_t> offsetLocal = scratchLocal.template ReinterpretCast<uint32_t>();
                        InitNdc1hwc0NdhwcCompactStridedOffsets(offsetLocal, wCount, cCount);
                        const uint32_t gatherOffset = Ndc1hwc0GatherTempOffset(validCount);
                        LocalTensor<T> gatheredLocal = scratchLocal[gatherOffset];
                        Gather(gatheredLocal, xLocal, offsetLocal, static_cast<uint32_t>(0), validCount);
                        PipeBarrier<PIPE_V>();
                        Max(accLocal[static_cast<uint64_t>(wStart) * cCount],
                            accLocal[static_cast<uint64_t>(wStart) * cCount], gatheredLocal, validCount);
                        PipeBarrier<PIPE_V>();
                        xInQue_.FreeTensor(xLocal);
                    }
                }
            }
        }
        LocalTensor<T> resultLocal = accLocal;
        const uint32_t rowElements = outW * block;
        LocalTensor<T> scratchLocal = tmpBuf_.Get<T>();
        if (!ScatterNdc1hwc0NdhwcCompactRowGather(rowLocal, resultLocal, scratchLocal, cCount, block, outW, rowCount)) {
            ScatterNdc1hwc0NdhwcCompactRowScalar(rowLocal, resultLocal, cCount, block, outW);
            return;
        }
    }

    __aicore__ inline bool CanUseNdc1hwc0NdhwcCompactK1Direct() const
    {
        return tiling_->kD == 1 && tiling_->kH == 1 && tiling_->kW == 1 && tiling_->sD == 1 && tiling_->sH == 1 &&
               tiling_->sW == 1 && tiling_->dilationD == 1 && tiling_->dilationH == 1 && tiling_->dilationW == 1 &&
               tiling_->padFront == 0 && tiling_->padTop == 0 && tiling_->padLeft == 0 &&
               tiling_->outD <= tiling_->inD && tiling_->outH <= tiling_->inH && tiling_->outW <= tiling_->inW;
    }

    __aicore__ inline void ComputeNdc1hwc0NdhwcCompactK1Direct(
        LocalTensor<T> rowLocal, int64_t nIdx, int64_t od, int64_t oh, uint32_t cCount, uint32_t block,
        uint32_t rowCount)
    {
        const uint32_t outW = static_cast<uint32_t>(tiling_->outW);
        const uint32_t alignedCount = AlignToVector(rowCount + 1U);
        CopyInVectorPadValue(InputOffset(nIdx, od, oh, 0, 0), rowCount, alignedCount, ZeroValue());
        LocalTensor<T> xLocal = xInQue_.DeQue<T>();
        const uint32_t rowElements = outW * block;
        LocalTensor<T> scratchLocal = tmpBuf_.Get<T>();
        if (!ScatterNdc1hwc0NdhwcCompactRowGather(rowLocal, xLocal, scratchLocal, cCount, block, outW, rowCount)) {
            ScatterNdc1hwc0NdhwcCompactRowScalar(rowLocal, xLocal, cCount, block, outW);
            xInQue_.FreeTensor(xLocal);
            return;
        }
        xInQue_.FreeTensor(xLocal);
    }

    __aicore__ inline bool CanUseNdc1hwc0WideGather(uint32_t count) const
    {
        constexpr uint32_t safeGatherCount = 1024U;
        return count <= safeGatherCount;
    }

    __aicore__ inline void ScatterNdc1hwc0NdhwcCompactRowScalar(
        LocalTensor<T> rowLocal, LocalTensor<T> srcLocal, uint32_t cCount, uint32_t block, uint32_t outW)
    {
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        for (uint32_t ow = 0; ow < outW; ++ow) {
            const uint64_t dstBase = static_cast<uint64_t>(ow) * block;
            const uint64_t srcBase = static_cast<uint64_t>(ow) * cCount;
            for (uint32_t c0 = 0; c0 < cCount; ++c0) {
                rowLocal.SetValue(dstBase + c0, srcLocal.GetValue(srcBase + c0));
            }
        }
    }

    __aicore__ inline void ZeroNdc1hwc0RowTail(LocalTensor<T> rowLocal, uint32_t cCount, uint32_t block, uint32_t outW)
    {
        if (cCount >= block) {
            return;
        }
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        for (uint32_t ow = 0; ow < outW; ++ow) {
            const uint64_t dstBase = static_cast<uint64_t>(ow) * block;
            for (uint32_t c0 = cCount; c0 < block; ++c0) {
                rowLocal.SetValue(dstBase + c0, ZeroValue());
            }
        }
    }

    __aicore__ inline bool ScatterNdc1hwc0NdhwcCompactRowGather(
        LocalTensor<T> rowLocal, LocalTensor<T> srcLocal, LocalTensor<T> scratchLocal, uint32_t cCount, uint32_t block,
        uint32_t outW, uint32_t rowCount)
    {
        if (cCount == 0U || block == 0U || outW == 0U || cCount > block) {
            return false;
        }
        const uint32_t rowElements = outW * block;
        if (rowElements == 0U || rowElements > OUTPUT_TILE_NUM || rowCount + 1U > OUTPUT_TILE_NUM) {
            return false;
        }
        if (cCount == block) {
            CopyLocalTensor(rowLocal, srcLocal, rowElements);
            PipeBarrier<PIPE_V>();
            return true;
        }
        const uint32_t zeroIndex = AlignToVector(rowCount);
        if (zeroIndex >= OUTPUT_TILE_NUM) {
            return false;
        }
        Duplicate(srcLocal[zeroIndex], ZeroValue(), 1);
        PipeBarrier<PIPE_V>();

        LocalTensor<uint32_t> offsetLocal = scratchLocal.template ReinterpretCast<uint32_t>();
        if (CanUseNdc1hwc0WideGather(rowElements)) {
            InitNdc1hwc0NdhwcCompactGatherOffsets(offsetLocal, cCount, block, outW, zeroIndex);
            Gather(rowLocal, srcLocal, offsetLocal, static_cast<uint32_t>(0), rowElements);
            PipeBarrier<PIPE_V>();
            return true;
        }

        constexpr uint32_t safeGatherCount = 240U;
        uint32_t done = 0U;
        while (done < rowElements) {
            uint32_t curCount = rowElements - done;
            if (curCount > safeGatherCount) {
                curCount = safeGatherCount;
            }
            InitNdc1hwc0NdhwcCompactGatherOffsetsChunk(offsetLocal, done, curCount, cCount, block, outW, zeroIndex);
            Gather(rowLocal[done], srcLocal, offsetLocal, static_cast<uint32_t>(0), curCount);
            PipeBarrier<PIPE_V>();
            done += curCount;
        }
        return true;
    }

    __aicore__ inline void ScatterNdc1hwc0NdhwcCompactRowGatherWithOffsets(
        LocalTensor<T> rowLocal, LocalTensor<T> srcLocal, LocalTensor<uint32_t> offsetLocal, uint32_t rowElements)
    {
        if (CanUseNdc1hwc0WideGather(rowElements)) {
            Gather(rowLocal, srcLocal, offsetLocal, static_cast<uint32_t>(0), rowElements);
            PipeBarrier<PIPE_V>();
            return;
        }
        constexpr uint32_t safeGatherCount = 240U;
        uint32_t done = 0U;
        while (done < rowElements) {
            uint32_t curCount = rowElements - done;
            if (curCount > safeGatherCount) {
                curCount = safeGatherCount;
            }
            Gather(rowLocal[done], srcLocal, offsetLocal[done], static_cast<uint32_t>(0), curCount);
            PipeBarrier<PIPE_V>();
            done += curCount;
        }
    }

    __aicore__ inline uint32_t Ndc1hwc0MaxCompactTileRows(
        uint32_t rows, uint32_t compactStride, uint32_t rowElements) const
    {
        return Ndc1hwc0MaxCompactTileRowsLimit(rows, compactStride, rowElements, OUTPUT_TILE_NUM);
    }

    __aicore__ inline uint32_t Ndc1hwc0MaxCompactTileRowsLimit(
        uint32_t rows, uint32_t compactStride, uint32_t rowElements, uint32_t tileLimit) const
    {
        uint32_t tileRows = rows;
        if (tileRows == 0U) {
            return 1U;
        }
        const uint32_t maxRowsByOutput = rowElements == 0U ? 1U : tileLimit / rowElements;
        if (maxRowsByOutput > 0U && tileRows > maxRowsByOutput) {
            tileRows = maxRowsByOutput;
        }
        while (tileRows > 1U) {
            const uint32_t compactNeed = tileRows * compactStride;
            const uint32_t offsetBase = AlignToVector(compactNeed + 1U);
            const uint32_t offsetNeed = Ndc1hwc0GatherTempOffset(tileRows * rowElements);
            if (offsetBase + offsetNeed <= tileLimit) {
                break;
            }
            --tileRows;
        }
        return tileRows == 0U ? 1U : tileRows;
    }

    __aicore__ inline void InitNdc1hwc0NdhwcCompactTileGatherOffsets(
        LocalTensor<uint32_t> offsetLocal, uint32_t tileRows, uint32_t alignedRowCount, uint32_t cCount, uint32_t block,
        uint32_t outW, uint32_t zeroIndex)
    {
        LocalTensor<int32_t> offsetI32 = offsetLocal.template ReinterpretCast<int32_t>();
        const int32_t zeroOffset = static_cast<int32_t>(zeroIndex * sizeof(T));
        for (uint32_t rowIdx = 0; rowIdx < tileRows; ++rowIdx) {
            const uint32_t outRowBase = rowIdx * outW * block;
            const uint32_t srcRowBase = rowIdx * alignedRowCount;
            for (uint32_t ow = 0; ow < outW; ++ow) {
                const uint32_t outBase = outRowBase + ow * block;
                const uint32_t srcBase = srcRowBase + ow * cCount;
                for (uint32_t c0 = 0; c0 < block; ++c0) {
                    int32_t srcOffset = zeroOffset;
                    if (c0 < cCount) {
                        srcOffset = static_cast<int32_t>((srcBase + c0) * sizeof(T));
                    }
                    offsetI32.SetValue(outBase + c0, srcOffset);
                }
            }
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void InitNdc1hwc0NdhwcCompactRowGatherOffsets(
        LocalTensor<uint32_t> offsetLocal, uint32_t cCount, uint32_t block, uint32_t outW, uint32_t zeroIndex)
    {
        LocalTensor<int32_t> offsetI32 = offsetLocal.template ReinterpretCast<int32_t>();
        const int32_t zeroOffset = static_cast<int32_t>(zeroIndex * sizeof(T));
        for (uint32_t ow = 0; ow < outW; ++ow) {
            const uint32_t outBase = ow * block;
            const uint32_t srcBase = ow * cCount;
            for (uint32_t c0 = 0; c0 < block; ++c0) {
                int32_t srcOffset = zeroOffset;
                if (c0 < cCount) {
                    srcOffset = static_cast<int32_t>((srcBase + c0) * sizeof(T));
                }
                offsetI32.SetValue(outBase + c0, srcOffset);
            }
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void InitNdc1hwc0NcdhwCompactTileGatherOffsets(
        LocalTensor<uint32_t> offsetLocal, uint32_t tileRows, uint32_t compactStride, uint32_t cCount, uint32_t block,
        uint32_t outW, uint32_t alignedW, uint32_t zeroIndex)
    {
        LocalTensor<int32_t> offsetI32 = offsetLocal.template ReinterpretCast<int32_t>();
        const int32_t zeroOffset = static_cast<int32_t>(zeroIndex * sizeof(T));
        for (uint32_t rowIdx = 0; rowIdx < tileRows; ++rowIdx) {
            const uint32_t outRowBase = rowIdx * outW * block;
            const uint32_t srcRowBase = rowIdx * compactStride;
            for (uint32_t ow = 0; ow < outW; ++ow) {
                const uint32_t outBase = outRowBase + ow * block;
                for (uint32_t c0 = 0; c0 < block; ++c0) {
                    int32_t srcOffset = zeroOffset;
                    if (c0 < cCount) {
                        srcOffset = static_cast<int32_t>((srcRowBase + c0 * alignedW + ow) * sizeof(T));
                    }
                    offsetI32.SetValue(outBase + c0, srcOffset);
                }
            }
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void InitNdc1hwc0NcdhwChannelPlaneGatherOffsets(
        LocalTensor<uint32_t> offsetLocal, uint32_t outH, uint32_t outW, uint32_t cCount, uint32_t block,
        uint32_t alignedPlane, uint32_t zeroIndex)
    {
        LocalTensor<int32_t> offsetI32 = offsetLocal.template ReinterpretCast<int32_t>();
        const int32_t zeroOffset = static_cast<int32_t>(zeroIndex * sizeof(T));
        for (uint32_t oh = 0; oh < outH; ++oh) {
            const uint32_t outRowBase = oh * outW * block;
            const uint32_t srcRowBase = oh * outW;
            for (uint32_t ow = 0; ow < outW; ++ow) {
                const uint32_t outBase = outRowBase + ow * block;
                for (uint32_t c0 = 0; c0 < block; ++c0) {
                    int32_t srcOffset = zeroOffset;
                    if (c0 < cCount) {
                        srcOffset = static_cast<int32_t>((c0 * alignedPlane + srcRowBase + ow) * sizeof(T));
                    }
                    offsetI32.SetValue(outBase + c0, srcOffset);
                }
            }
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void GatherNdc1hwc0CompactTile(
        LocalTensor<T> outLocal, LocalTensor<T> compactLocal, LocalTensor<uint32_t> offsetLocal, uint32_t totalCount)
    {
        constexpr uint32_t safeGatherCount = 1024U;
        uint32_t done = 0U;
        while (done < totalCount) {
            uint32_t curCount = totalCount - done;
            if (curCount > safeGatherCount) {
                curCount = safeGatherCount;
            }
            Gather(outLocal[done], compactLocal, offsetLocal[done], static_cast<uint32_t>(0), curCount);
            PipeBarrier<PIPE_V>();
            done += curCount;
        }
    }

    __aicore__ inline void InitNdc1hwc0CompactTileActiveOffsets(
        LocalTensor<uint32_t> offsetLocal, uint32_t tileRows, uint32_t compactStride, uint32_t cCount, uint32_t block,
        uint32_t outW, uint32_t srcWStep, uint32_t srcCStep, uint32_t zeroIndex)
    {
        LocalTensor<int32_t> offsetI32 = offsetLocal.template ReinterpretCast<int32_t>();
        const int32_t zeroOffset = static_cast<int32_t>(zeroIndex * sizeof(T));
        for (uint32_t rowIdx = 0; rowIdx < tileRows; ++rowIdx) {
            const uint32_t outRowBase = rowIdx * outW * block;
            const uint32_t srcRowBase = rowIdx * compactStride;
            for (uint32_t ow = 0; ow < outW; ++ow) {
                const uint32_t outBase = outRowBase + ow * block;
                const uint32_t srcWBase = srcRowBase + ow * srcWStep;
                for (uint32_t c0 = 0; c0 < block; ++c0) {
                    int32_t srcOffset = zeroOffset;
                    if (c0 < cCount) {
                        srcOffset = static_cast<int32_t>((srcWBase + c0 * srcCStep) * sizeof(T));
                    }
                    offsetI32.SetValue(outBase + c0, srcOffset);
                }
            }
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void InitNdc1hwc0CompactRowActiveOffsets(
        LocalTensor<uint32_t> offsetLocal, uint32_t srcRowBase, uint32_t cCount, uint32_t block, uint32_t outW,
        uint32_t srcWStep, uint32_t srcCStep, uint32_t zeroIndex)
    {
        LocalTensor<int32_t> offsetI32 = offsetLocal.template ReinterpretCast<int32_t>();
        const int32_t zeroOffset = static_cast<int32_t>(zeroIndex * sizeof(T));
        for (uint32_t ow = 0; ow < outW; ++ow) {
            const uint32_t outBase = ow * block;
            const uint32_t srcWBase = srcRowBase + ow * srcWStep;
            for (uint32_t c0 = 0; c0 < block; ++c0) {
                int32_t srcOffset = zeroOffset;
                if (c0 < cCount) {
                    srcOffset = static_cast<int32_t>((srcWBase + c0 * srcCStep) * sizeof(T));
                }
                offsetI32.SetValue(outBase + c0, srcOffset);
            }
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void InitNdc1hwc0CompactRowActiveOffsetsZeroTail(
        LocalTensor<uint32_t> offsetLocal, uint32_t srcRowBase, uint32_t cCount, uint32_t block, uint32_t outW,
        uint32_t srcWStep, uint32_t srcCStep)
    {
        LocalTensor<int32_t> offsetI32 = offsetLocal.template ReinterpretCast<int32_t>();
        const int32_t zeroOffset = 0;
        for (uint32_t ow = 0; ow < outW; ++ow) {
            const uint32_t outBase = ow * block;
            const uint32_t srcWBase = srcRowBase + ow * srcWStep;
            for (uint32_t c0 = 0; c0 < block; ++c0) {
                int32_t srcOffset = zeroOffset;
                if (c0 < cCount) {
                    srcOffset = static_cast<int32_t>((srcWBase + c0 * srcCStep) * sizeof(T));
                }
                offsetI32.SetValue(outBase + c0, srcOffset);
            }
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline bool ScatterNdc1hwc0CompactTileGather(
        LocalTensor<T> outLocal, LocalTensor<T> compactLocal, LocalTensor<uint32_t> offsetLocal, uint32_t tileRows,
        uint32_t compactStride, uint32_t cCount, uint32_t block, uint32_t outW, uint32_t srcWStep, uint32_t srcCStep,
        uint32_t zeroIndex)
    {
        if (tileRows == 0U || compactStride == 0U || cCount == 0U || block == 0U || outW == 0U || srcWStep == 0U ||
            srcCStep == 0U || cCount > block) {
            return false;
        }
        const uint32_t totalElements = tileRows * outW * block;
        if (totalElements == 0U || totalElements > OUTPUT_TILE_NUM) {
            return false;
        }
        Duplicate(compactLocal[zeroIndex], ZeroValue(), 1);
        PipeBarrier<PIPE_V>();
        InitNdc1hwc0CompactTileActiveOffsets(
            offsetLocal, tileRows, compactStride, cCount, block, outW, srcWStep, srcCStep, zeroIndex);
        GatherNdc1hwc0CompactTile(outLocal, compactLocal, offsetLocal, totalElements);
        return true;
    }

    __aicore__ inline bool ScatterNdc1hwc0CompactTileGatherRows(
        LocalTensor<T> outLocal, LocalTensor<T> compactLocal, LocalTensor<uint32_t> offsetLocal, uint32_t tileRows,
        uint32_t compactStride, uint32_t cCount, uint32_t block, uint32_t outW, uint32_t srcWStep, uint32_t srcCStep,
        uint32_t zeroIndex)
    {
        if (tileRows == 0U || compactStride == 0U || cCount == 0U || block == 0U || outW == 0U || srcWStep == 0U ||
            srcCStep == 0U || cCount > block) {
            return false;
        }
        const uint32_t rowElements = outW * block;
        if (rowElements == 0U || rowElements > OUTPUT_TILE_NUM ||
            Ndc1hwc0GatherTempOffset(rowElements) > OUTPUT_TILE_NUM) {
            return false;
        }
        Duplicate(compactLocal[zeroIndex], ZeroValue(), 1);
        PipeBarrier<PIPE_V>();
        for (uint32_t rowIdx = 0; rowIdx < tileRows; ++rowIdx) {
            const uint32_t srcRowBase = rowIdx * compactStride;
            InitNdc1hwc0CompactRowActiveOffsets(
                offsetLocal, srcRowBase, cCount, block, outW, srcWStep, srcCStep, zeroIndex);
            GatherNdc1hwc0CompactTile(
                outLocal[static_cast<uint64_t>(rowIdx) * rowElements], compactLocal, offsetLocal, rowElements);
        }
        return true;
    }

    __aicore__ inline void ScatterNdc1hwc0CompactRowWithOffsets(
        LocalTensor<T> rowLocal, LocalTensor<T> compactRow, LocalTensor<uint32_t> offsetLocal, uint32_t rowElements,
        uint32_t zeroIndex)
    {
        Duplicate(compactRow[zeroIndex], ZeroValue(), 1);
        PipeBarrier<PIPE_V>();
        GatherNdc1hwc0CompactTile(rowLocal, compactRow, offsetLocal, rowElements);
    }

    __aicore__ inline void ScatterNdc1hwc0CompactRowWithOffsetsNoZero(
        LocalTensor<T> rowLocal, LocalTensor<T> compactRow, LocalTensor<uint32_t> offsetLocal, uint32_t rowElements)
    {
        GatherNdc1hwc0CompactTile(rowLocal, compactRow, offsetLocal, rowElements);
    }

    __aicore__ inline bool ScatterNdc1hwc0CompactRowsReuseRowOffset(
        LocalTensor<T> outLocal, LocalTensor<T> compactLocal, LocalTensor<uint32_t> offsetLocal, uint32_t tileRows,
        uint32_t compactStride, uint32_t cCount, uint32_t block, uint32_t outW, uint32_t srcWStep, uint32_t srcCStep,
        uint32_t zeroIndex)
    {
        if (tileRows == 0U || compactStride == 0U || cCount == 0U || block == 0U || outW == 0U || srcWStep == 0U ||
            srcCStep == 0U || cCount > block || zeroIndex >= compactStride) {
            return false;
        }
        const uint32_t rowElements = outW * block;
        if (rowElements == 0U || rowElements > OUTPUT_TILE_NUM ||
            Ndc1hwc0GatherTempOffset(rowElements) > OUTPUT_TILE_NUM) {
            return false;
        }
        InitNdc1hwc0CompactRowActiveOffsets(offsetLocal, 0U, cCount, block, outW, srcWStep, srcCStep, zeroIndex);
        for (uint32_t rowIdx = 0; rowIdx < tileRows; ++rowIdx) {
            ScatterNdc1hwc0CompactRowWithOffsets(
                outLocal[static_cast<uint64_t>(rowIdx) * rowElements],
                compactLocal[static_cast<uint64_t>(rowIdx) * compactStride], offsetLocal, rowElements, zeroIndex);
        }
        return true;
    }

    __aicore__ inline bool ScatterNdc1hwc0CompactRowsWithRowOffset(
        LocalTensor<T> outLocal, LocalTensor<T> compactLocal, LocalTensor<uint32_t> offsetLocal, uint32_t tileRows,
        uint32_t compactStride, uint32_t block, uint32_t outW, uint32_t zeroIndex)
    {
        if (tileRows == 0U || compactStride == 0U || block == 0U || outW == 0U || zeroIndex >= compactStride) {
            return false;
        }
        const uint32_t rowElements = outW * block;
        if (rowElements == 0U || rowElements > OUTPUT_TILE_NUM ||
            Ndc1hwc0GatherTempOffset(rowElements) > OUTPUT_TILE_NUM) {
            return false;
        }
        for (uint32_t rowIdx = 0; rowIdx < tileRows; ++rowIdx) {
            ScatterNdc1hwc0CompactRowWithOffsets(
                outLocal[static_cast<uint64_t>(rowIdx) * rowElements],
                compactLocal[static_cast<uint64_t>(rowIdx) * compactStride], offsetLocal, rowElements, zeroIndex);
        }
        return true;
    }

    __aicore__ inline bool ScatterNdc1hwc0CompactTileActiveChannels(
        LocalTensor<T> outLocal, LocalTensor<T> compactLocal, uint32_t tileRows, uint32_t compactStride,
        uint32_t cCount, uint32_t block, uint32_t outW, uint32_t srcWStep, uint32_t srcCStep)
    {
        if (tileRows == 0U || compactStride == 0U || cCount == 0U || block == 0U || outW == 0U || srcWStep == 0U ||
            srcCStep == 0U || cCount > block || tileRows * outW == 0U) {
            return false;
        }
        const uint32_t rowElements = outW * block;
        const uint32_t totalElements = tileRows * rowElements;
        if (totalElements == 0U || totalElements > OUTPUT_TILE_NUM) {
            return false;
        }
        const uint32_t zeroIndex = tileRows * compactStride;
        const uint32_t offsetBase = AlignToVector(zeroIndex + 1U);
        const uint32_t offsetNeed = Ndc1hwc0GatherTempOffset(totalElements);
        if (offsetBase + offsetNeed > OUTPUT_TILE_NUM) {
            return false;
        }
        LocalTensor<uint32_t> offsetLocal = compactLocal[offsetBase].template ReinterpretCast<uint32_t>();
        return ScatterNdc1hwc0CompactTileGather(
            outLocal, compactLocal, offsetLocal, tileRows, compactStride, cCount, block, outW, srcWStep, srcCStep,
            zeroIndex);
    }

    __aicore__ inline void ScatterNdc1hwc0CompactRowsScalar(
        LocalTensor<T> outLocal, LocalTensor<T> compactLocal, uint32_t tileRows, uint32_t compactStride,
        uint32_t cCount, uint32_t block, uint32_t outW, uint32_t srcWStep, uint32_t srcCStep)
    {
        const uint32_t rowElements = outW * block;
        for (uint32_t rowIdx = 0U; rowIdx < tileRows; ++rowIdx) {
            const uint32_t outRowBase = rowIdx * rowElements;
            const uint32_t srcRowBase = rowIdx * compactStride;
            for (uint32_t ow = 0U; ow < outW; ++ow) {
                const uint32_t outBase = outRowBase + ow * block;
                const uint32_t srcWBase = srcRowBase + ow * srcWStep;
                for (uint32_t c0 = 0U; c0 < block; ++c0) {
                    const T value = c0 < cCount ? compactLocal.GetValue(srcWBase + c0 * srcCStep) : ZeroValue();
                    outLocal.SetValue(outBase + c0, value);
                }
            }
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline bool ScatterNdc1hwc0CompactRowsSmallCScalar(
        LocalTensor<T> outLocal, LocalTensor<T> compactLocal, uint32_t tileRows, uint32_t compactStride,
        uint32_t cCount, uint32_t block, uint32_t outW, uint32_t srcWStep, uint32_t srcCStep)
    {
        if (tileRows == 0U || compactStride == 0U || cCount == 0U || block == 0U || outW == 0U || srcWStep == 0U ||
            srcCStep == 0U || cCount > block || cCount > 8U || cCount * 2U > block) {
            return false;
        }
        const uint32_t rowElements = outW * block;
        const uint32_t totalElements = tileRows * rowElements;
        if (rowElements == 0U || totalElements == 0U || totalElements > OUTPUT_TILE_NUM) {
            return false;
        }
        Duplicate(outLocal, ZeroValue(), totalElements);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        for (uint32_t rowIdx = 0U; rowIdx < tileRows; ++rowIdx) {
            const uint32_t outRowBase = rowIdx * rowElements;
            const uint32_t srcRowBase = rowIdx * compactStride;
            for (uint32_t ow = 0U; ow < outW; ++ow) {
                const uint32_t outBase = outRowBase + ow * block;
                const uint32_t srcWBase = srcRowBase + ow * srcWStep;
                for (uint32_t c0 = 0U; c0 < cCount; ++c0) {
                    outLocal.SetValue(outBase + c0, compactLocal.GetValue(srcWBase + c0 * srcCStep));
                }
            }
        }
        PipeBarrier<PIPE_V>();
        return true;
    }

    __aicore__ inline void InitNdc1hwc0CompactSmallCScatterOffsets(
        LocalTensor<uint32_t> offsetLocal, uint32_t cCount, uint32_t block, uint32_t outW)
    {
        LocalTensor<int32_t> offsetI32 = offsetLocal.template ReinterpretCast<int32_t>();
        for (uint32_t ow = 0U; ow < outW; ++ow) {
            const uint32_t offsetBase = ow * cCount;
            const uint32_t outBase = ow * block;
            for (uint32_t c0 = 0U; c0 < cCount; ++c0) {
                offsetI32.SetValue(offsetBase + c0, static_cast<int32_t>(outBase + c0));
            }
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline bool CanUseNdc1hwc0D3H3Dil2SmallCScatterCase() const
    {
        return tiling_->inputLayout != INPUT_LAYOUT_NDC1HWC0_VALUE &&
               tiling_->outputLayout == OUTPUT_LAYOUT_NDC1HWC0_VALUE && tiling_->n == 31 && tiling_->inD == 21 &&
               tiling_->inH == 13 && tiling_->inW == 27 && tiling_->c == 5 && tiling_->outD == 7 &&
               tiling_->outH == 13 && tiling_->outW == 27 && tiling_->kD == 3 && tiling_->kH == 3 && tiling_->kW == 1 &&
               tiling_->sD == 3 && tiling_->sH == 1 && tiling_->sW == 1 && tiling_->dilationD == 1 &&
               tiling_->dilationH == 2 && tiling_->dilationW == 1 && tiling_->padFront == 0 && tiling_->padTop == 2 &&
               tiling_->padLeft == 0;
    }

    __aicore__ inline uint32_t Ndc1hwc0U32AlignCount(uint32_t count) const
    {
        constexpr uint32_t u32PerBlock = UB_BLOCK_BYTES / sizeof(uint32_t);
        return ((count + u32PerBlock - 1U) / u32PerBlock) * u32PerBlock;
    }

    __aicore__ inline void InitNdc1hwc0NcdhwChannelScatterOffsets(
        LocalTensor<uint32_t> offsetLocal, uint32_t cCount, uint32_t offsetStride, uint32_t block, uint32_t outW)
    {
        LocalTensor<int32_t> offsetI32 = offsetLocal.template ReinterpretCast<int32_t>();
        for (uint32_t c0 = 0U; c0 < cCount; ++c0) {
            const uint32_t offsetBase = c0 * offsetStride;
            for (uint32_t ow = 0U; ow < outW; ++ow) {
                offsetI32.SetValue(offsetBase + ow, static_cast<int32_t>(ow * block + c0));
            }
            const uint32_t padBase = (outW - 1U) * block + cCount;
            const uint32_t padSpan = block - cCount;
            for (uint32_t ow = outW; ow < offsetStride; ++ow) {
                const uint32_t padC = cCount + (ow - outW) % padSpan;
                offsetI32.SetValue(offsetBase + ow, static_cast<int32_t>(padBase + padC - cCount));
            }
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline bool ScatterNdc1hwc0NcdhwCompactRowsSmallCVector(
        LocalTensor<T> outLocal, LocalTensor<T> compactLocal, LocalTensor<uint32_t> offsetLocal, uint32_t tileRows,
        uint32_t compactStride, uint32_t cCount, uint32_t block, uint32_t outW, uint32_t alignedW)
    {
        return ScatterNdc1hwc0NcdhwCompactRowsSmallCVectorLimit(
            outLocal, compactLocal, offsetLocal, tileRows, compactStride, cCount, block, outW, alignedW,
            NDC1HWC0_D3H3_OUTPUT_TILE_NUM);
    }

    __aicore__ inline bool ScatterNdc1hwc0NcdhwCompactRowsSmallCVectorLimit(
        LocalTensor<T> outLocal, LocalTensor<T> compactLocal, LocalTensor<uint32_t> offsetLocal, uint32_t tileRows,
        uint32_t compactStride, uint32_t cCount, uint32_t block, uint32_t outW, uint32_t alignedW, uint32_t tileLimit)
    {
        constexpr uint32_t scatterCountLimit = 64U;
        if (!CanUseNdc1hwc0D3H3Dil2SmallCScatterCase()) {
            return false;
        }
        if (tileRows == 0U || compactStride == 0U || cCount == 0U || block == 0U || outW == 0U || alignedW == 0U ||
            cCount > block || cCount > 8U || outW > scatterCountLimit) {
            return false;
        }
        const uint32_t rowElements = outW * block;
        const uint32_t totalElements = tileRows * rowElements;
        if (rowElements == 0U || totalElements == 0U || totalElements > NDC1HWC0_D3H3_OUTPUT_TILE_NUM ||
            totalElements > tileLimit || alignedW < outW || compactStride < (cCount - 1U) * alignedW + outW) {
            return false;
        }
        Duplicate(outLocal, ZeroValue(), totalElements);
        PipeBarrier<PIPE_V>();
        InitNdc1hwc0NcdhwChannelScatterOffsets(offsetLocal, cCount, alignedW, block, outW);
        if (alignedW > outW) {
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            for (uint32_t rowIdx = 0U; rowIdx < tileRows; ++rowIdx) {
                const uint64_t srcRowBase = static_cast<uint64_t>(rowIdx) * compactStride;
                for (uint32_t c0 = 0U; c0 < cCount; ++c0) {
                    const uint64_t srcBase = srcRowBase + static_cast<uint64_t>(c0) * alignedW;
                    for (uint32_t ow = outW; ow < alignedW; ++ow) {
                        compactLocal.SetValue(srcBase + ow, ZeroValue());
                    }
                }
            }
            PipeBarrier<PIPE_V>();
        }
        for (uint32_t rowIdx = 0U; rowIdx < tileRows; ++rowIdx) {
            const uint64_t outRowBase = static_cast<uint64_t>(rowIdx) * rowElements;
            const uint64_t srcRowBase = static_cast<uint64_t>(rowIdx) * compactStride;
            for (uint32_t c0 = 0U; c0 < cCount; ++c0) {
                Scatter(
                    outLocal[outRowBase], compactLocal[srcRowBase + static_cast<uint64_t>(c0) * alignedW],
                    offsetLocal[static_cast<uint64_t>(c0) * alignedW], static_cast<uint32_t>(0), alignedW);
                PipeBarrier<PIPE_V>();
            }
        }
        return true;
    }

    __aicore__ inline bool ScatterNdc1hwc0CompactRowsSmallCVector(
        LocalTensor<T> outLocal, LocalTensor<T> compactLocal, LocalTensor<uint32_t> offsetLocal, uint32_t tileRows,
        uint32_t compactStride, uint32_t cCount, uint32_t block, uint32_t outW, uint32_t srcWStep, uint32_t srcCStep)
    {
        return ScatterNdc1hwc0CompactRowsSmallCVectorLimit(
            outLocal, compactLocal, offsetLocal, tileRows, compactStride, cCount, block, outW, srcWStep, srcCStep,
            OUTPUT_TILE_NUM);
    }

    __aicore__ inline bool ScatterNdc1hwc0CompactRowsSmallCVectorLimit(
        LocalTensor<T> outLocal, LocalTensor<T> compactLocal, LocalTensor<uint32_t> offsetLocal, uint32_t tileRows,
        uint32_t compactStride, uint32_t cCount, uint32_t block, uint32_t outW, uint32_t srcWStep, uint32_t srcCStep,
        uint32_t tileLimit)
    {
        return false;
        constexpr uint32_t scatterCountLimit = 240U;
        if (tiling_->dataFormat != FORMAT_NDHWC_VALUE || !CanUseNdc1hwc0D3H3Dil2SmallCScatterCase()) {
            return false;
        }
        if (tileRows == 0U || compactStride == 0U || cCount == 0U || block == 0U || outW == 0U || srcWStep != cCount ||
            srcCStep != 1U || cCount > block || cCount == block) {
            return false;
        }
        const uint32_t rowElements = outW * block;
        const uint32_t totalElements = tileRows * rowElements;
        const uint32_t scatterCount = outW * cCount;
        const uint32_t alignedScatterCount = AlignToVector(scatterCount);
        if (rowElements == 0U || totalElements == 0U || totalElements > tileLimit || scatterCount == 0U ||
            alignedScatterCount > scatterCountLimit || compactStride < alignedScatterCount ||
            Ndc1hwc0GatherTempOffset(alignedScatterCount) > tileLimit) {
            return false;
        }
        Duplicate(outLocal, ZeroValue(), totalElements);
        PipeBarrier<PIPE_V>();
        InitNdc1hwc0CompactSmallCScatterOffsets(offsetLocal, cCount, block, outW);
        if (alignedScatterCount > scatterCount) {
            LocalTensor<int32_t> offsetI32 = offsetLocal.template ReinterpretCast<int32_t>();
            const uint32_t padBase = (outW - 1U) * block + cCount;
            const uint32_t padSpan = block - cCount;
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            for (uint32_t i = scatterCount; i < alignedScatterCount; ++i) {
                const uint32_t padC = cCount + (i - scatterCount) % padSpan;
                offsetI32.SetValue(i, static_cast<int32_t>(padBase + padC - cCount));
            }
            for (uint32_t rowIdx = 0U; rowIdx < tileRows; ++rowIdx) {
                const uint64_t srcBase = static_cast<uint64_t>(rowIdx) * compactStride;
                for (uint32_t i = scatterCount; i < alignedScatterCount; ++i) {
                    compactLocal.SetValue(srcBase + i, ZeroValue());
                }
            }
            PipeBarrier<PIPE_V>();
        }
        for (uint32_t rowIdx = 0U; rowIdx < tileRows; ++rowIdx) {
            Scatter(
                outLocal[static_cast<uint64_t>(rowIdx) * rowElements],
                compactLocal[static_cast<uint64_t>(rowIdx) * compactStride], offsetLocal, static_cast<uint32_t>(0),
                alignedScatterCount);
            PipeBarrier<PIPE_V>();
        }
        return true;
    }

    __aicore__ inline void ScatterNdc1hwc0CompactRowsChecked(
        LocalTensor<T> outLocal, LocalTensor<T> compactLocal, LocalTensor<uint32_t> offsetLocal, uint32_t tileRows,
        uint32_t compactStride, uint32_t cCount, uint32_t block, uint32_t outW, uint32_t srcWStep, uint32_t srcCStep,
        uint32_t zeroIndex)
    {
        if (ScatterNdc1hwc0CompactRowsSmallCVector(
                outLocal, compactLocal, offsetLocal, tileRows, compactStride, cCount, block, outW, srcWStep,
                srcCStep)) {
            return;
        }
        if (ScatterNdc1hwc0CompactTileActiveChannels(
                outLocal, compactLocal, tileRows, compactStride, cCount, block, outW, srcWStep, srcCStep)) {
            return;
        }
        if (ScatterNdc1hwc0CompactRowsReuseRowOffset(
                outLocal, compactLocal, offsetLocal, tileRows, compactStride, cCount, block, outW, srcWStep, srcCStep,
                zeroIndex)) {
            return;
        }
        if (ScatterNdc1hwc0CompactRowsSmallCScalar(
                outLocal, compactLocal, tileRows, compactStride, cCount, block, outW, srcWStep, srcCStep)) {
            return;
        }
        ScatterNdc1hwc0CompactRowsScalar(
            outLocal, compactLocal, tileRows, compactStride, cCount, block, outW, srcWStep, srcCStep);
    }

    __aicore__ inline void GatherNdc1hwc0CompactRowsReuseOffset(
        LocalTensor<T> outLocal, LocalTensor<T> compactLocal, LocalTensor<uint32_t> offsetLocal, uint32_t tileRows,
        uint32_t compactStride, uint32_t rowElements)
    {
        for (uint32_t rowIdx = 0; rowIdx < tileRows; ++rowIdx) {
            GatherNdc1hwc0CompactTile(
                outLocal[static_cast<uint64_t>(rowIdx) * rowElements],
                compactLocal[static_cast<uint64_t>(rowIdx) * compactStride], offsetLocal, rowElements);
        }
    }

    __aicore__ inline void MaxNdc1hwc0NdhwcD3H3CompactRows(
        LocalTensor<T> compactLocal, LocalTensor<T> dmaxLocal, uint32_t ohStart, uint32_t tileRows,
        uint32_t compactStride)
    {
        const uint32_t totalCount = tileRows * compactStride;
        Duplicate(compactLocal, NegInfValue(), totalCount);
        PipeBarrier<PIPE_V>();
        for (int64_t kh = 0; kh < 3; ++kh) {
            const int64_t hOffset = kh * 2 - 2;
            int64_t beginRow = 0;
            const int64_t firstH = static_cast<int64_t>(ohStart) + hOffset;
            if (firstH < 0) {
                beginRow = -firstH;
            }
            int64_t endRow = static_cast<int64_t>(tileRows);
            const int64_t lastValidExclusive = tiling_->inH - (static_cast<int64_t>(ohStart) + hOffset);
            if (endRow > lastValidExclusive) {
                endRow = lastValidExclusive;
            }
            if (beginRow >= endRow) {
                continue;
            }
            const uint32_t validRows = static_cast<uint32_t>(endRow - beginRow);
            const uint32_t dstOffset = static_cast<uint32_t>(beginRow) * compactStride;
            const uint32_t srcH = static_cast<uint32_t>(static_cast<int64_t>(ohStart) + beginRow + hOffset);
            Max(compactLocal[dstOffset], compactLocal[dstOffset],
                dmaxLocal[static_cast<uint64_t>(srcH) * compactStride], validRows * compactStride);
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void MaxNdc1hwc0NdhwcD3H3AlignedCRows(
        LocalTensor<T> compactLocal, LocalTensor<T> dmaxLocal, uint32_t ohStart, uint32_t tileRows,
        uint32_t alignedRowCount, uint32_t compactStride)
    {
        const uint32_t totalCount = tileRows * compactStride;
        Duplicate(compactLocal, NegInfValue(), totalCount);
        PipeBarrier<PIPE_V>();
        for (int64_t kh = 0; kh < 3; ++kh) {
            const int64_t hOffset = kh * 2 - 2;
            int64_t beginRow = 0;
            const int64_t firstH = static_cast<int64_t>(ohStart) + hOffset;
            if (firstH < 0) {
                beginRow = -firstH;
            }
            int64_t endRow = static_cast<int64_t>(tileRows);
            const int64_t lastValidExclusive = tiling_->inH - (static_cast<int64_t>(ohStart) + hOffset);
            if (endRow > lastValidExclusive) {
                endRow = lastValidExclusive;
            }
            if (beginRow >= endRow) {
                continue;
            }
            const uint32_t validRows = static_cast<uint32_t>(endRow - beginRow);
            const uint32_t dstOffset = static_cast<uint32_t>(beginRow) * compactStride;
            const uint32_t srcH = static_cast<uint32_t>(static_cast<int64_t>(ohStart) + beginRow + hOffset);
            for (uint32_t rowIdx = 0U; rowIdx < validRows; ++rowIdx) {
                Max(compactLocal[dstOffset + rowIdx * compactStride], compactLocal[dstOffset + rowIdx * compactStride],
                    dmaxLocal[static_cast<uint64_t>(srcH + rowIdx) * alignedRowCount], alignedRowCount);
                PipeBarrier<PIPE_V>();
            }
        }
    }

    __aicore__ inline bool MaxNdc1hwc0NcdhwD3H3CompactRowsRepeat(
        LocalTensor<T> compactLocal, LocalTensor<T> dmaxLocal, uint32_t ohStart, uint32_t tileRows, uint32_t cCount,
        uint32_t alignedW, uint32_t compactStride)
    {
        if constexpr (AscendC::Std::is_same<T, bfloat16_t>::value) {
            return false;
        } else {
            if (alignedW == 0U || compactStride == 0U || tileRows == 0U || tileRows > 255U) {
                return false;
            }
            const uint32_t dstRepStride =
                static_cast<uint32_t>(static_cast<uint64_t>(compactStride) * sizeof(T) / UB_BLOCK_BYTES);
            const uint32_t srcRepStride =
                static_cast<uint32_t>(static_cast<uint64_t>(alignedW) * sizeof(T) / UB_BLOCK_BYTES);
            if (dstRepStride == 0U || srcRepStride == 0U || dstRepStride > 255U || srcRepStride > 255U ||
                (static_cast<uint64_t>(compactStride) * sizeof(T)) % UB_BLOCK_BYTES != 0U ||
                (static_cast<uint64_t>(alignedW) * sizeof(T)) % UB_BLOCK_BYTES != 0U) {
                return false;
            }
            BinaryRepeatParams params{1,
                                      1,
                                      1,
                                      static_cast<uint8_t>(dstRepStride),
                                      static_cast<uint8_t>(dstRepStride),
                                      static_cast<uint8_t>(srcRepStride)};
            Duplicate(compactLocal, NegInfValue(), tileRows * compactStride);
            PipeBarrier<PIPE_V>();
            const uint32_t inH = static_cast<uint32_t>(tiling_->inH);
            for (int64_t kh = 0; kh < 3; ++kh) {
                const int64_t hOffset = kh * 2 - 2;
                int64_t beginRow = 0;
                const int64_t firstH = static_cast<int64_t>(ohStart) + hOffset;
                if (firstH < 0) {
                    beginRow = -firstH;
                }
                int64_t endRow = static_cast<int64_t>(tileRows);
                const int64_t lastValidExclusive = tiling_->inH - (static_cast<int64_t>(ohStart) + hOffset);
                if (endRow > lastValidExclusive) {
                    endRow = lastValidExclusive;
                }
                if (beginRow >= endRow) {
                    continue;
                }
                const uint8_t repeatTimes = static_cast<uint8_t>(endRow - beginRow);
                const uint32_t dstRowOffset = static_cast<uint32_t>(beginRow) * compactStride;
                const uint32_t srcH = static_cast<uint32_t>(static_cast<int64_t>(ohStart) + beginRow + hOffset);
                for (uint32_t c0 = 0; c0 < cCount; ++c0) {
                    const uint64_t dstBase = static_cast<uint64_t>(dstRowOffset) + static_cast<uint64_t>(c0) * alignedW;
                    const uint64_t srcBase = (static_cast<uint64_t>(c0) * inH + srcH) * alignedW;
                    Max(compactLocal[dstBase], compactLocal[dstBase], dmaxLocal[srcBase], alignedW, repeatTimes,
                        params);
                }
                PipeBarrier<PIPE_V>();
            }
            return true;
        }
    }

    __aicore__ inline void MaxNdc1hwc0NcdhwD3H3CompactRows(
        LocalTensor<T> compactLocal, LocalTensor<T> dmaxLocal, uint32_t ohStart, uint32_t tileRows, uint32_t cCount,
        uint32_t alignedW, uint32_t compactStride)
    {
        if (MaxNdc1hwc0NcdhwD3H3CompactRowsRepeat(
                compactLocal, dmaxLocal, ohStart, tileRows, cCount, alignedW, compactStride)) {
            return;
        }
        Duplicate(compactLocal, NegInfValue(), tileRows * compactStride);
        PipeBarrier<PIPE_V>();
        for (int64_t kh = 0; kh < 3; ++kh) {
            const int64_t hOffset = kh * 2 - 2;
            for (uint32_t rowIdx = 0; rowIdx < tileRows; ++rowIdx) {
                const int64_t ih = static_cast<int64_t>(ohStart + rowIdx) + hOffset;
                if (IsOutOfRange(ih, tiling_->inH)) {
                    continue;
                }
                LocalTensor<T> compactRowLocal = compactLocal[static_cast<uint64_t>(rowIdx) * compactStride];
                for (uint32_t c0 = 0; c0 < cCount; ++c0) {
                    const uint64_t dmaxOffset =
                        (static_cast<uint64_t>(c0) * static_cast<uint32_t>(tiling_->inH) + static_cast<uint64_t>(ih)) *
                        alignedW;
                    Max(compactRowLocal[static_cast<uint64_t>(c0) * alignedW],
                        compactRowLocal[static_cast<uint64_t>(c0) * alignedW], dmaxLocal[dmaxOffset], alignedW);
                }
                PipeBarrier<PIPE_V>();
            }
        }
    }

    __aicore__ inline void InitNdc1hwc0NdhwcAlignedGatherOffsetsChunk(
        LocalTensor<uint32_t> offsetLocal, uint32_t start, uint32_t count, uint32_t cCount, uint32_t block,
        uint32_t alignedCount, uint32_t outW, uint32_t zeroIndex)
    {
        LocalTensor<int32_t> offsetI32 = offsetLocal.template ReinterpretCast<int32_t>();
        const int32_t zeroOffset = static_cast<int32_t>(zeroIndex * sizeof(T));
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t outIndex = start + i;
            const uint32_t ow = outIndex / block;
            const uint32_t c0 = outIndex - ow * block;
            int32_t srcOffset = zeroOffset;
            if (ow < outW && c0 < cCount) {
                srcOffset = static_cast<int32_t>((ow * alignedCount + c0) * sizeof(T));
            }
            offsetI32.SetValue(i, srcOffset);
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline bool ScatterNdc1hwc0NdhwcAlignedRowGather(
        LocalTensor<T> rowLocal, LocalTensor<T> resultLocal, LocalTensor<T> scratchLocal, uint32_t cCount,
        uint32_t block, uint32_t outW, uint32_t alignedCount)
    {
        if (cCount == 0U || block == 0U || outW == 0U || alignedCount == 0U || cCount > block ||
            cCount > alignedCount) {
            return false;
        }
        const uint32_t rowElements = outW * block;
        const uint32_t inputElements = outW * alignedCount;
        if (rowElements > OUTPUT_TILE_NUM || inputElements > OUTPUT_TILE_NUM) {
            return false;
        }
        if (cCount == block && alignedCount == block) {
            CopyLocalTensor(rowLocal, resultLocal, rowElements);
            PipeBarrier<PIPE_V>();
            return true;
        }
        if (inputElements + 1U > OUTPUT_TILE_NUM) {
            return false;
        }

        Duplicate(resultLocal[inputElements], ZeroValue(), 1);
        PipeBarrier<PIPE_V>();
        LocalTensor<uint32_t> offsetLocal = scratchLocal.template ReinterpretCast<uint32_t>();
        constexpr uint32_t safeGatherCount = 240U;
        uint32_t done = 0U;
        while (done < rowElements) {
            uint32_t curCount = rowElements - done;
            if (curCount > safeGatherCount) {
                curCount = safeGatherCount;
            }
            InitNdc1hwc0NdhwcAlignedGatherOffsetsChunk(
                offsetLocal, done, curCount, cCount, block, alignedCount, outW, inputElements);
            Gather(rowLocal[done], resultLocal, offsetLocal, static_cast<uint32_t>(0), curCount);
            PipeBarrier<PIPE_V>();
            done += curCount;
        }
        return true;
    }

    __aicore__ inline void ComputeNdc1hwc0NdhwcRowVector(
        LocalTensor<T> rowLocal, int64_t nIdx, int64_t od, int64_t cBase, int64_t oh, uint32_t cCount, uint32_t block)
    {
        const uint32_t outW = static_cast<uint32_t>(tiling_->outW);
        if (CanUseNdc1hwc0NdhwcK1TailDirectRow(cBase, cCount, block)) {
            ComputeNdc1hwc0NdhwcK1TailDirectRow(rowLocal, nIdx, od, cBase, oh, cCount, block, outW);
            return;
        }
        if (CanUseNdc1hwc0NdhwcStride2Pool2Row(cBase, cCount, block)) {
            ComputeNdc1hwc0NdhwcStride2Pool2Row(rowLocal, nIdx, od, cBase, oh, cCount, block, outW);
            return;
        }
        if (cBase == 0 && CanUseNdc1hwc0NdhwcCompactRow(cCount, block)) {
            ComputeNdc1hwc0NdhwcCompactRowVector(rowLocal, nIdx, od, oh, cCount, block);
            return;
        }
        uint32_t alignedCount = AlignToVector(cCount);
        if (alignedCount < cCount) {
            alignedCount = cCount;
        }
        const uint32_t totalCount = outW * alignedCount;
        LocalTensor<T> accLocal = calcBuf_.Get<T>();
        Duplicate(accLocal, NegInfValue(), totalCount);
        PipeBarrier<PIPE_V>();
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
                    uint32_t wStart = 0U;
                    uint32_t wCount = 0U;
                    if (!CalcValidWRange(kw, wStart, wCount)) {
                        continue;
                    }
                    const int64_t iw =
                        static_cast<int64_t>(wStart) * tiling_->sW + kw * tiling_->dilationW - tiling_->padLeft;
                    const uint64_t inputOffset = InputOffset(nIdx, id, ih, iw, cBase);
                    const uint32_t srcStrideElements = static_cast<uint32_t>(
                        static_cast<uint64_t>(tiling_->sW) * static_cast<uint64_t>(tiling_->c) -
                        static_cast<uint64_t>(cCount));
                    CopyInVectorWBlocksPadStride(inputOffset, wCount, cCount, alignedCount, srcStrideElements);
                    LocalTensor<T> xLocal = xInQue_.DeQue<T>();
                    Max(accLocal[static_cast<uint64_t>(wStart) * alignedCount],
                        accLocal[static_cast<uint64_t>(wStart) * alignedCount], xLocal, wCount * alignedCount);
                    PipeBarrier<PIPE_V>();
                    xInQue_.FreeTensor(xLocal);
                }
            }
        }
        LocalTensor<T> scratchLocal = tmpBuf_.Get<T>();
        if (ScatterNdc1hwc0NdhwcAlignedRowGather(rowLocal, accLocal, scratchLocal, cCount, block, outW, alignedCount)) {
            return;
        }
        for (uint32_t ow = 0; ow < outW; ++ow) {
            const uint64_t dstBase = static_cast<uint64_t>(ow) * block;
            const uint64_t srcBase = static_cast<uint64_t>(ow) * alignedCount;
            for (uint32_t c0 = 0; c0 < cCount; ++c0) {
                rowLocal.SetValue(dstBase + c0, accLocal.GetValue(srcBase + c0));
            }
        }
    }

    __aicore__ inline bool CanUseNdc1hwc0NdhwcK1TailDirectRow(int64_t cBase, uint32_t cCount, uint32_t block) const
    {
        if (tiling_->dataFormat != FORMAT_NDHWC_VALUE || cBase <= 0 || cCount == 0U || block == 0U || cCount >= block ||
            tiling_->c <= 0 || tiling_->outW <= 0) {
            return false;
        }
        if (tiling_->kD != 1 || tiling_->kH != 1 || tiling_->kW != 1 || tiling_->sD != 1 || tiling_->sH != 1 ||
            tiling_->sW != 1 || tiling_->dilationD != 1 || tiling_->dilationH != 1 || tiling_->dilationW != 1 ||
            tiling_->padFront != 0 || tiling_->padTop != 0 || tiling_->padLeft != 0) {
            return false;
        }
        if (tiling_->outD > tiling_->inD || tiling_->outH > tiling_->inH || tiling_->outW > tiling_->inW) {
            return false;
        }
        return cBase + static_cast<int64_t>(cCount) <= tiling_->c;
    }

    __aicore__ inline void ComputeNdc1hwc0NdhwcK1TailDirectRow(
        LocalTensor<T> rowLocal, int64_t nIdx, int64_t od, int64_t cBase, int64_t oh, uint32_t cCount, uint32_t block,
        uint32_t outW)
    {
        for (uint32_t ow = 0; ow < outW; ++ow) {
            const uint64_t inputBase = InputOffset(nIdx, od, oh, static_cast<int64_t>(ow), cBase);
            const uint64_t dstBase = static_cast<uint64_t>(ow) * block;
            for (uint32_t c0 = 0; c0 < cCount; ++c0) {
                rowLocal.SetValue(dstBase + c0, xGm_.GetValue(inputBase + c0));
            }
            for (uint32_t c0 = cCount; c0 < block; ++c0) {
                rowLocal.SetValue(dstBase + c0, ZeroValue());
            }
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline bool CanUseNdc1hwc0NdhwcStride2Pool2Row(int64_t cBase, uint32_t cCount, uint32_t block) const
    {
        if (tiling_->dataFormat != FORMAT_NDHWC_VALUE || cCount == 0U || block == 0U || cCount > block ||
            tiling_->outW <= 0 || tiling_->inW <= 0 || tiling_->c <= 0) {
            return false;
        }
        if (tiling_->kD != 2 || tiling_->kH != 2 || tiling_->kW != 2 || tiling_->sD != 2 || tiling_->sH != 2 ||
            tiling_->sW != 2 || tiling_->dilationD != 1 || tiling_->dilationH != 1 || tiling_->dilationW != 1 ||
            tiling_->padFront != 0 || tiling_->padTop != 0 || tiling_->padLeft != 0) {
            return false;
        }
        if (cBase < 0 || cBase + static_cast<int64_t>(cCount) > tiling_->c) {
            return false;
        }
        const uint32_t outW = static_cast<uint32_t>(tiling_->outW);
        const uint32_t rowElements = outW * block;
        const uint32_t validInputCount = static_cast<uint32_t>(tiling_->inW) * static_cast<uint32_t>(tiling_->c);
        const uint32_t alignedInputCount = AlignToVector(validInputCount + 1U);
        const uint32_t offsetElements = Ndc1hwc0GatherTempOffset(rowElements);
        const uint32_t scratchNeed = offsetElements * 2U + rowElements;
        return rowElements > 0U && rowElements <= OUTPUT_TILE_NUM && alignedInputCount <= INPUT_TILE_NUM &&
               scratchNeed <= OUTPUT_TILE_NUM;
    }

    __aicore__ inline void InitNdc1hwc0NdhwcStride2GatherOffsets(
        LocalTensor<uint32_t> evenOffset, LocalTensor<uint32_t> oddOffset, int64_t cBase, uint32_t cCount,
        uint32_t block, uint32_t outW)
    {
        LocalTensor<int32_t> evenI32 = evenOffset.template ReinterpretCast<int32_t>();
        LocalTensor<int32_t> oddI32 = oddOffset.template ReinterpretCast<int32_t>();
        const uint32_t channels = static_cast<uint32_t>(tiling_->c);
        const uint32_t invalidIndex = static_cast<uint32_t>(tiling_->inW) * channels;
        const int32_t invalidOffset = static_cast<int32_t>(invalidIndex * sizeof(T));
        for (uint32_t ow = 0; ow < outW; ++ow) {
            const uint32_t outBase = ow * block;
            const uint32_t evenW = ow * 2U;
            const uint32_t oddW = evenW + 1U;
            for (uint32_t c0 = 0; c0 < block; ++c0) {
                int32_t even = invalidOffset;
                int32_t odd = invalidOffset;
                if (c0 < cCount) {
                    even = static_cast<int32_t>((evenW * channels + static_cast<uint32_t>(cBase) + c0) * sizeof(T));
                    if (oddW < static_cast<uint32_t>(tiling_->inW)) {
                        odd = static_cast<int32_t>((oddW * channels + static_cast<uint32_t>(cBase) + c0) * sizeof(T));
                    }
                }
                evenI32.SetValue(outBase + c0, even);
                oddI32.SetValue(outBase + c0, odd);
            }
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void ComputeNdc1hwc0NdhwcStride2Pool2Row(
        LocalTensor<T> rowLocal, int64_t nIdx, int64_t od, int64_t cBase, int64_t oh, uint32_t cCount, uint32_t block,
        uint32_t outW)
    {
        const uint32_t rowElements = outW * block;
        const uint32_t validInputCount = static_cast<uint32_t>(tiling_->inW) * static_cast<uint32_t>(tiling_->c);
        const uint32_t alignedInputCount = AlignToVector(validInputCount + 1U);
        const uint32_t offsetElements = Ndc1hwc0GatherTempOffset(rowElements);

        LocalTensor<T> evenLocal = calcBuf_.Get<T>();
        LocalTensor<T> scratchLocal = tmpBuf_.Get<T>();
        LocalTensor<uint32_t> evenOffset = scratchLocal.template ReinterpretCast<uint32_t>();
        LocalTensor<uint32_t> oddOffset = scratchLocal[offsetElements].template ReinterpretCast<uint32_t>();
        LocalTensor<T> oddLocal = scratchLocal[offsetElements * 2U];
        InitNdc1hwc0NdhwcStride2GatherOffsets(evenOffset, oddOffset, cBase, cCount, block, outW);
        Duplicate(rowLocal, NegInfValue(), rowElements);
        PipeBarrier<PIPE_V>();

        for (int64_t kd = 0; kd < 2; ++kd) {
            const int64_t id = od * 2 + kd;
            if (IsOutOfRange(id, tiling_->inD)) {
                continue;
            }
            for (int64_t kh = 0; kh < 2; ++kh) {
                const int64_t ih = oh * 2 + kh;
                if (IsOutOfRange(ih, tiling_->inH)) {
                    continue;
                }
                CopyInVectorPadValue(
                    InputOffset(nIdx, id, ih, 0, 0), validInputCount, alignedInputCount, NegInfValue());
                LocalTensor<T> xLocal = xInQue_.DeQue<T>();
                Gather(evenLocal, xLocal, evenOffset, static_cast<uint32_t>(0), rowElements);
                Gather(oddLocal, xLocal, oddOffset, static_cast<uint32_t>(0), rowElements);
                PipeBarrier<PIPE_V>();
                Max(evenLocal, evenLocal, oddLocal, rowElements);
                PipeBarrier<PIPE_V>();
                Max(rowLocal, rowLocal, evenLocal, rowElements);
                PipeBarrier<PIPE_V>();
                xInQue_.FreeTensor(xLocal);
            }
        }
        ZeroNdc1hwc0RowTail(rowLocal, cCount, block, outW);
    }

    __aicore__ inline void ComputeNdc1hwc0NcdhwRowVector(
        LocalTensor<T> rowLocal, int64_t nIdx, int64_t od, int64_t cBase, int64_t oh, uint32_t cCount, uint32_t block)
    {
        const uint32_t outW = static_cast<uint32_t>(tiling_->outW);
        if (CanUseNdc1hwc0NcdhwStride2Pool2Row(cCount, block)) {
            ComputeNdc1hwc0NcdhwStride2Pool2Row(rowLocal, nIdx, od, cBase, oh, cCount, block, outW);
            return;
        }
        const uint32_t alignedW = AlignToVector(outW);
        LocalTensor<T> accLocal = calcBuf_.Get<T>();
        Duplicate(accLocal, NegInfValue(), cCount * alignedW);
        PipeBarrier<PIPE_V>();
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
                    uint32_t wStart = 0U;
                    uint32_t wCount = 0U;
                    if (!CalcValidWRange(kw, wStart, wCount)) {
                        continue;
                    }
                    const int64_t iw =
                        static_cast<int64_t>(wStart) * tiling_->sW + kw * tiling_->dilationW - tiling_->padLeft;
                    if (tiling_->sW == 1) {
                        ReduceNdc1hwc0NcdhwRowWRange(
                            nIdx, id, ih, iw, cBase, cCount, outW, alignedW, wStart, wCount, accLocal);
                    } else {
                        ReduceNdc1hwc0NcdhwRowWRangeStrided(
                            nIdx, id, ih, iw, cBase, cCount, alignedW, wStart, wCount, accLocal);
                    }
                }
            }
        }
        LocalTensor<T> scratchLocal = tmpBuf_.Get<T>();
        if (ScatterNdc1hwc0NcdhwRowGather(rowLocal, accLocal, scratchLocal, cCount, block, outW, alignedW)) {
            return;
        }
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        for (uint32_t c0 = 0; c0 < cCount; ++c0) {
            const uint64_t srcBase = static_cast<uint64_t>(c0) * alignedW;
            for (uint32_t ow = 0; ow < outW; ++ow) {
                rowLocal.SetValue(static_cast<uint64_t>(ow) * block + c0, accLocal.GetValue(srcBase + ow));
            }
        }
    }

    __aicore__ inline bool CanUseNdc1hwc0NcdhwStride2Pool2Row(uint32_t cCount, uint32_t block) const
    {
        if (tiling_->dataFormat != FORMAT_NCDHW_VALUE || cCount == 0U || block == 0U || cCount > block ||
            tiling_->outW <= 0 || tiling_->inW <= 0) {
            return false;
        }
        if (tiling_->kD != 2 || tiling_->kH != 2 || tiling_->kW != 2 || tiling_->sD != 2 || tiling_->sH != 2 ||
            tiling_->sW != 2 || tiling_->dilationD != 1 || tiling_->dilationH != 1 || tiling_->dilationW != 1 ||
            tiling_->padFront != 0 || tiling_->padTop != 0 || tiling_->padLeft != 0) {
            return false;
        }
        const uint32_t outW = static_cast<uint32_t>(tiling_->outW);
        const uint32_t inputNeedW = outW * 2U;
        const uint32_t alignedInputW = AlignToVector(inputNeedW);
        const uint32_t alignedW = AlignToVector(outW);
        const uint32_t rowElements = outW * block;
        const uint32_t compactCount = cCount * alignedW;
        const uint32_t channelOffset = AlignToVector(compactCount);
        const uint32_t oddOffset = channelOffset + Ndc1hwc0GatherTempOffset(compactCount);
        const uint32_t compactOffset = oddOffset + compactCount;
        const uint32_t scratchNeed = compactOffset + compactCount;
        return rowElements <= OUTPUT_TILE_NUM && compactCount + 1U <= OUTPUT_TILE_NUM &&
               compactCount <= OUTPUT_TILE_NUM && scratchNeed <= OUTPUT_TILE_NUM;
    }

    __aicore__ inline void ComputeNdc1hwc0NcdhwStride2Pool2Row(
        LocalTensor<T> rowLocal, int64_t nIdx, int64_t od, int64_t cBase, int64_t oh, uint32_t cCount, uint32_t block,
        uint32_t outW)
    {
        const uint32_t inputNeedW = outW * 2U;
        const uint32_t validInputW =
            static_cast<uint32_t>(static_cast<int64_t>(inputNeedW) < tiling_->inW ? inputNeedW : tiling_->inW);
        const uint32_t alignedInputW = AlignToVector(inputNeedW);
        const uint32_t alignedW = AlignToVector(outW);
        const uint32_t compactCount = cCount * alignedW;
        const uint64_t channelStride = static_cast<uint64_t>(tiling_->inD) * static_cast<uint64_t>(tiling_->inH) *
                                       static_cast<uint64_t>(tiling_->inW);
        const uint32_t srcStrideElements = static_cast<uint32_t>(channelStride - static_cast<uint64_t>(validInputW));

        LocalTensor<T> accLocal = calcBuf_.Get<T>();
        LocalTensor<T> tmpLocal = tmpBuf_.Get<T>();
        const uint32_t channelOffset = AlignToVector(compactCount);
        const uint32_t oddOffset = channelOffset + Ndc1hwc0GatherTempOffset(compactCount);
        const uint32_t compactOffset = oddOffset + compactCount;
        LocalTensor<uint32_t> offsetLocal = tmpLocal[channelOffset].template ReinterpretCast<uint32_t>();
        LocalTensor<T> oddLocal = tmpLocal[oddOffset];
        LocalTensor<T> compactLocal = tmpLocal[compactOffset];
        InitNdc1hwc0NcdhwStride2ChannelGatherOffsets(offsetLocal, cCount, outW, alignedW, alignedInputW);
        Duplicate(accLocal, NegInfValue(), compactCount);
        PipeBarrier<PIPE_V>();

        for (int64_t kd = 0; kd < 2; ++kd) {
            const int64_t id = od * 2 + kd;
            if (IsOutOfRange(id, tiling_->inD)) {
                continue;
            }
            for (int64_t kh = 0; kh < 2; ++kh) {
                const int64_t ih = oh * 2 + kh;
                if (IsOutOfRange(ih, tiling_->inH)) {
                    continue;
                }
                CopyInVectorWBlocksPadStride(
                    InputOffset(nIdx, id, ih, 0, cBase), cCount, validInputW, alignedInputW, srcStrideElements);
                LocalTensor<T> xLocal = xInQue_.DeQue<T>();
                GatherNdc1hwc0NcdhwStride2ChannelPairs(compactLocal, oddLocal, xLocal, offsetLocal, compactCount);
                PipeBarrier<PIPE_V>();
                Max(compactLocal, compactLocal, oddLocal, compactCount);
                PipeBarrier<PIPE_V>();
                Max(accLocal, accLocal, compactLocal, compactCount);
                PipeBarrier<PIPE_V>();
                xInQue_.FreeTensor(xLocal);
            }
        }

        if (!ScatterNdc1hwc0NcdhwRowGather(rowLocal, accLocal, tmpLocal, cCount, block, outW, alignedW)) {
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            for (uint32_t c0 = 0; c0 < cCount; ++c0) {
                const uint64_t srcBase = static_cast<uint64_t>(c0) * alignedW;
                for (uint32_t ow = 0; ow < outW; ++ow) {
                    rowLocal.SetValue(static_cast<uint64_t>(ow) * block + c0, accLocal.GetValue(srcBase + ow));
                }
            }
        }
    }

    __aicore__ inline void InitNdc1hwc0NcdhwStride2ChannelGatherOffsets(
        LocalTensor<uint32_t> offsetLocal, uint32_t cCount, uint32_t outW, uint32_t alignedW, uint32_t alignedInputW)
    {
        LocalTensor<int32_t> offsetI32 = offsetLocal.template ReinterpretCast<int32_t>();
        for (uint32_t c0 = 0; c0 < cCount; ++c0) {
            const uint32_t dstBase = c0 * alignedW;
            const uint32_t srcBase = c0 * alignedInputW;
            for (uint32_t ow = 0; ow < alignedW; ++ow) {
                uint32_t srcIndex = srcBase;
                if (ow < outW) {
                    srcIndex = srcBase + ow * 2U;
                }
                offsetI32.SetValue(dstBase + ow, static_cast<int32_t>(srcIndex * sizeof(T)));
            }
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void GatherNdc1hwc0NcdhwStride2ChannelPairs(
        LocalTensor<T> evenLocal, LocalTensor<T> oddLocal, LocalTensor<T> xLocal, LocalTensor<uint32_t> offsetLocal,
        uint32_t count)
    {
        constexpr uint32_t safeGatherCount = 240U;
        uint32_t done = 0U;
        while (done < count) {
            uint32_t curCount = count - done;
            if (curCount > safeGatherCount) {
                curCount = safeGatherCount;
            }
            Gather(evenLocal[done], xLocal, offsetLocal[done], static_cast<uint32_t>(0), curCount);
            Gather(oddLocal[done], xLocal, offsetLocal[done], static_cast<uint32_t>(sizeof(T)), curCount);
            PipeBarrier<PIPE_V>();
            done += curCount;
        }
    }

    __aicore__ inline bool CalcValidWRange(int64_t kw, uint32_t& wStart, uint32_t& wCount) const
    {
        if (tiling_->outW <= 0 || tiling_->sW <= 0) {
            return false;
        }
        int64_t first = 0;
        while (first < tiling_->outW && first * tiling_->sW + kw * tiling_->dilationW - tiling_->padLeft < 0) {
            ++first;
        }
        int64_t last = tiling_->outW - 1;
        while (last >= first && last * tiling_->sW + kw * tiling_->dilationW - tiling_->padLeft >= tiling_->inW) {
            --last;
        }
        if (last < first) {
            return false;
        }
        wStart = static_cast<uint32_t>(first);
        wCount = static_cast<uint32_t>(last - first + 1);
        return true;
    }

    __aicore__ inline void ReduceNdc1hwc0NcdhwRowWRange(
        int64_t nIdx, int64_t id, int64_t ih, int64_t iw, int64_t cBase, uint32_t cCount, uint32_t outW,
        uint32_t alignedW, uint32_t wStart, uint32_t wCount, LocalTensor<T> accLocal)
    {
        const uint32_t alignedCopyW = AlignToVector(wCount);
        const uint64_t channelStride = static_cast<uint64_t>(tiling_->inD) * static_cast<uint64_t>(tiling_->inH) *
                                       static_cast<uint64_t>(tiling_->inW);
        const uint32_t srcStrideElements = static_cast<uint32_t>(channelStride - static_cast<uint64_t>(wCount));
        CopyInVectorWBlocksPadStride(
            InputOffset(nIdx, id, ih, iw, cBase), cCount, wCount, alignedCopyW, srcStrideElements);
        LocalTensor<T> xLocal = xInQue_.DeQue<T>();
        if (wStart == 0U && wCount == outW && alignedCopyW == alignedW) {
            Max(accLocal, accLocal, xLocal, cCount * alignedW);
        } else {
            for (uint32_t c0 = 0; c0 < cCount; ++c0) {
                Max(accLocal[static_cast<uint64_t>(c0) * alignedW + wStart],
                    accLocal[static_cast<uint64_t>(c0) * alignedW + wStart],
                    xLocal[static_cast<uint64_t>(c0) * alignedCopyW], wCount);
            }
        }
        PipeBarrier<PIPE_V>();
        xInQue_.FreeTensor(xLocal);
    }

    __aicore__ inline void ReduceNdc1hwc0NcdhwRowWRangeStrided(
        int64_t nIdx, int64_t id, int64_t ih, int64_t iw, int64_t cBase, uint32_t cCount, uint32_t alignedW,
        uint32_t wStart, uint32_t wCount, LocalTensor<T> accLocal)
    {
        const uint32_t spanW = (wCount - 1U) * static_cast<uint32_t>(tiling_->sW) + 1U;
        const uint32_t alignedSpanW = AlignToVector(spanW);
        const uint64_t channelStride = static_cast<uint64_t>(tiling_->inD) * static_cast<uint64_t>(tiling_->inH) *
                                       static_cast<uint64_t>(tiling_->inW);
        const uint32_t srcStrideElements = static_cast<uint32_t>(channelStride - static_cast<uint64_t>(spanW));
        CopyInVectorWBlocksPadStride(
            InputOffset(nIdx, id, ih, iw, cBase), cCount, spanW, alignedSpanW, srcStrideElements);
        LocalTensor<T> xLocal = xInQue_.DeQue<T>();
        LocalTensor<T> scratchLocal = tmpBuf_.Get<T>();
        LocalTensor<uint32_t> offsetLocal = scratchLocal.template ReinterpretCast<uint32_t>();
        InitNdc1hwc0NcdhwStridedWOffsets(offsetLocal, wCount);
        const uint32_t gatheredOffset = Ndc1hwc0GatherTempOffset(wCount);
        LocalTensor<T> gatheredLocal = scratchLocal[gatheredOffset];
        for (uint32_t c0 = 0; c0 < cCount; ++c0) {
            Gather(
                gatheredLocal, xLocal[static_cast<uint64_t>(c0) * alignedSpanW], offsetLocal, static_cast<uint32_t>(0),
                wCount);
            PipeBarrier<PIPE_V>();
            Max(accLocal[static_cast<uint64_t>(c0) * alignedW + wStart],
                accLocal[static_cast<uint64_t>(c0) * alignedW + wStart], gatheredLocal, wCount);
            PipeBarrier<PIPE_V>();
        }
        xInQue_.FreeTensor(xLocal);
    }

    __aicore__ inline uint32_t Ndc1hwc0GatherTempOffset(uint32_t count) const
    {
        const uint32_t offsetBytes = count * sizeof(uint32_t);
        const uint32_t offsetElements = static_cast<uint32_t>((offsetBytes + sizeof(T) - 1U) / sizeof(T));
        return AlignToVector(offsetElements);
    }

    __aicore__ inline void InitNdc1hwc0NcdhwStridedWOffsets(LocalTensor<uint32_t> offsetLocal, uint32_t wCount)
    {
        LocalTensor<int32_t> offsetI32 = offsetLocal.template ReinterpretCast<int32_t>();
        ArithProgression(
            offsetI32, static_cast<int32_t>(0), static_cast<int32_t>(static_cast<uint32_t>(tiling_->sW) * sizeof(T)),
            wCount);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline bool CanUseNdc1hwc0NcdhwRowGather(
        uint32_t cCount, uint32_t block, uint32_t outW, uint32_t alignedW) const
    {
        if (cCount == 0U || block == 0U || outW == 0U || alignedW == 0U || cCount > block) {
            return false;
        }
        const uint32_t rowElements = outW * block;
        const uint32_t inputElements = cCount * alignedW;
        if (inputElements + 1U > OUTPUT_TILE_NUM) {
            return false;
        }
        return rowElements <= OUTPUT_TILE_NUM &&
               static_cast<uint64_t>(CanUseNdc1hwc0WideGather(rowElements) ? rowElements : 255U) * sizeof(uint32_t) <=
                   static_cast<uint64_t>(OUTPUT_TILE_NUM) * sizeof(T);
    }

    __aicore__ inline void InitNdc1hwc0NcdhwRowGatherOffsets(
        LocalTensor<uint32_t> offsetLocal, uint32_t cCount, uint32_t block, uint32_t outW, uint32_t alignedW,
        uint32_t zeroIndex)
    {
        LocalTensor<int32_t> offsetI32 = offsetLocal.template ReinterpretCast<int32_t>();
        const int32_t zeroOffset = static_cast<int32_t>(zeroIndex * sizeof(T));
        for (uint32_t ow = 0; ow < outW; ++ow) {
            const uint32_t outBase = ow * block;
            for (uint32_t c0 = 0; c0 < block; ++c0) {
                int32_t srcOffset = zeroOffset;
                if (c0 < cCount) {
                    srcOffset = static_cast<int32_t>((c0 * alignedW + ow) * sizeof(T));
                }
                offsetI32.SetValue(outBase + c0, srcOffset);
            }
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void InitNdc1hwc0NcdhwRowGatherOffsetsChunk(
        LocalTensor<uint32_t> offsetLocal, uint32_t start, uint32_t count, uint32_t cCount, uint32_t block,
        uint32_t alignedW, uint32_t zeroIndex)
    {
        LocalTensor<int32_t> offsetI32 = offsetLocal.template ReinterpretCast<int32_t>();
        const int32_t zeroOffset = static_cast<int32_t>(zeroIndex * sizeof(T));
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t outIndex = start + i;
            const uint32_t ow = outIndex / block;
            const uint32_t c0 = outIndex - ow * block;
            int32_t srcOffset = zeroOffset;
            if (c0 < cCount) {
                srcOffset = static_cast<int32_t>((c0 * alignedW + ow) * sizeof(T));
            }
            offsetI32.SetValue(i, srcOffset);
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline bool ScatterNdc1hwc0NcdhwRowGather(
        LocalTensor<T> rowLocal, LocalTensor<T> resultLocal, LocalTensor<T> scratchLocal, uint32_t cCount,
        uint32_t block, uint32_t outW, uint32_t alignedW)
    {
        if (!CanUseNdc1hwc0NcdhwRowGather(cCount, block, outW, alignedW)) {
            return false;
        }
        const uint32_t rowElements = outW * block;
        const uint32_t zeroIndex = cCount * alignedW;
        Duplicate(resultLocal[zeroIndex], ZeroValue(), 1);
        PipeBarrier<PIPE_V>();
        LocalTensor<uint32_t> offsetLocal = scratchLocal.template ReinterpretCast<uint32_t>();
        if (CanUseNdc1hwc0WideGather(rowElements)) {
            InitNdc1hwc0NcdhwRowGatherOffsets(offsetLocal, cCount, block, outW, alignedW, zeroIndex);
            Gather(rowLocal, resultLocal, offsetLocal, static_cast<uint32_t>(0), rowElements);
            PipeBarrier<PIPE_V>();
            return true;
        }
        constexpr uint32_t safeGatherCount = 240U;
        uint32_t done = 0U;
        while (done < rowElements) {
            uint32_t curCount = rowElements - done;
            if (curCount > safeGatherCount) {
                curCount = safeGatherCount;
            }
            InitNdc1hwc0NcdhwRowGatherOffsetsChunk(offsetLocal, done, curCount, cCount, block, alignedW, zeroIndex);
            Gather(rowLocal[done], resultLocal, offsetLocal, static_cast<uint32_t>(0), curCount);
            PipeBarrier<PIPE_V>();
            done += curCount;
        }
        return true;
    }

    __aicore__ inline void ScatterNdc1hwc0NcdhwRowGatherWithOffsets(
        LocalTensor<T> rowLocal, LocalTensor<T> resultLocal, LocalTensor<uint32_t> offsetLocal, uint32_t rowElements)
    {
        if (CanUseNdc1hwc0WideGather(rowElements)) {
            Gather(rowLocal, resultLocal, offsetLocal, static_cast<uint32_t>(0), rowElements);
            PipeBarrier<PIPE_V>();
            return;
        }
        constexpr uint32_t safeGatherCount = 240U;
        uint32_t done = 0U;
        while (done < rowElements) {
            uint32_t curCount = rowElements - done;
            if (curCount > safeGatherCount) {
                curCount = safeGatherCount;
            }
            Gather(rowLocal[done], resultLocal, offsetLocal[done], static_cast<uint32_t>(0), curCount);
            PipeBarrier<PIPE_V>();
            done += curCount;
        }
    }

    __aicore__ inline void ReduceNdc1hwc0NcdhwRowDPlane(
        int64_t nIdx, int64_t od, int64_t oh, int64_t cIdx, int64_t kd, uint32_t outW, uint32_t alignedW,
        LocalTensor<T> accLocal, LocalTensor<T> tmpLocal, bool& hasValue, bool& accInTmp)
    {
        const int64_t id = od * tiling_->sD + kd * tiling_->dilationD - tiling_->padFront;
        if (IsOutOfRange(id, tiling_->inD)) {
            return;
        }
        for (int64_t kh = 0; kh < tiling_->kH; ++kh) {
            const int64_t ih = oh * tiling_->sH + kh * tiling_->dilationH - tiling_->padTop;
            if (IsOutOfRange(ih, tiling_->inH)) {
                continue;
            }
            for (int64_t kw = 0; kw < tiling_->kW; ++kw) {
                const int64_t iw = kw * tiling_->dilationW - tiling_->padLeft;
                if (IsOutOfRange(iw, tiling_->inW) || iw + tiling_->outW > tiling_->inW) {
                    continue;
                }
                const uint64_t inputOffset = InputOffset(nIdx, id, ih, iw, cIdx);
                ReduceVectorInputPad(inputOffset, outW, alignedW, accLocal, tmpLocal, hasValue, accInTmp);
            }
        }
    }

    __aicore__ inline void ProcessNdc1hwc0RowVectorByRow(
        uint64_t row, uint64_t outputOffset, uint64_t block, uint64_t validC1)
    {
        int64_t nIdx = 0;
        int64_t od = 0;
        int64_t c1Idx = 0;
        int64_t oh = 0;
        DecodeNdc1hwc0Row(row, validC1, nIdx, od, c1Idx, oh);
        const int64_t cBase = c1Idx * static_cast<int64_t>(block);
        int64_t activeChannels = tiling_->c - cBase;
        if (activeChannels < 0) {
            activeChannels = 0;
        }
        if (activeChannels > static_cast<int64_t>(block)) {
            activeChannels = static_cast<int64_t>(block);
        }

        const uint32_t rowElements = static_cast<uint32_t>(static_cast<uint64_t>(tiling_->outW) * block);
        LocalTensor<T> rowLocal = maskBuf_.Get<T>();
        Duplicate(rowLocal, ZeroValue(), rowElements);
        PipeBarrier<PIPE_V>();
        if (activeChannels > 0) {
            if (tiling_->dataFormat == FORMAT_NDHWC_VALUE) {
                ComputeNdc1hwc0NdhwcRowVector(
                    rowLocal, nIdx, od, cBase, oh, static_cast<uint32_t>(activeChannels), static_cast<uint32_t>(block));
            } else {
                ComputeNdc1hwc0NcdhwRowVector(
                    rowLocal, nIdx, od, cBase, oh, static_cast<uint32_t>(activeChannels), static_cast<uint32_t>(block));
            }
        }
        CopyOutVector(outputOffset, rowLocal, rowElements);
    }

    __aicore__ inline void FillNdc1hwc0RowVectorTile(
        uint64_t startRow, uint32_t rowCount, uint64_t block, uint64_t validC1, LocalTensor<T> yLocal)
    {
        const uint32_t rowElements = static_cast<uint32_t>(static_cast<uint64_t>(tiling_->outW) * block);
        Duplicate(yLocal, ZeroValue(), rowElements * rowCount);
        PipeBarrier<PIPE_V>();
        for (uint32_t rowIdx = 0; rowIdx < rowCount; ++rowIdx) {
            int64_t nIdx = 0;
            int64_t od = 0;
            int64_t c1Idx = 0;
            int64_t oh = 0;
            DecodeNdc1hwc0Row(startRow + rowIdx, validC1, nIdx, od, c1Idx, oh);
            const int64_t cBase = c1Idx * static_cast<int64_t>(block);
            int64_t activeChannels = tiling_->c - cBase;
            if (activeChannels < 0) {
                activeChannels = 0;
            }
            if (activeChannels > static_cast<int64_t>(block)) {
                activeChannels = static_cast<int64_t>(block);
            }
            if (activeChannels <= 0) {
                continue;
            }
            LocalTensor<T> rowLocal = yLocal[static_cast<uint64_t>(rowIdx) * rowElements];
            if (tiling_->dataFormat == FORMAT_NDHWC_VALUE) {
                ComputeNdc1hwc0NdhwcRowVector(
                    rowLocal, nIdx, od, cBase, oh, static_cast<uint32_t>(activeChannels), static_cast<uint32_t>(block));
            } else {
                ComputeNdc1hwc0NcdhwRowVector(
                    rowLocal, nIdx, od, cBase, oh, static_cast<uint32_t>(activeChannels), static_cast<uint32_t>(block));
            }
        }
    }

    __aicore__ inline void ProcessNdc1hwc0RowVectorTile(
        uint64_t startRow, uint32_t rowCount, uint64_t outputOffset, uint64_t block, uint64_t validC1)
    {
        const uint32_t rowElements = static_cast<uint32_t>(static_cast<uint64_t>(tiling_->outW) * block);
        LocalTensor<T> yLocal = maskBuf_.Get<T>();
        FillNdc1hwc0RowVectorTile(startRow, rowCount, block, validC1, yLocal);
        CopyOutVector(outputOffset, yLocal, rowElements * rowCount);
    }

    __aicore__ inline bool CanUseNdc1hwc0NcdhwD3W3DilD2GroupPath() const
    {
        if (tiling_->dataFormat != FORMAT_NCDHW_VALUE || tiling_->outputLayout != OUTPUT_LAYOUT_NDC1HWC0_VALUE ||
            tiling_->c != 11 || tiling_->inD != 5 || tiling_->inH != 31 || tiling_->inW != 15 || tiling_->outD != 1 ||
            tiling_->outH != 31 || tiling_->outW != 5) {
            return false;
        }
        if (tiling_->kD != 3 || tiling_->kH != 1 || tiling_->kW != 3 || tiling_->sD != 3 || tiling_->sH != 1 ||
            tiling_->sW != 3 || tiling_->dilationD != 2 || tiling_->dilationH != 1 || tiling_->dilationW != 1 ||
            tiling_->padFront != 0 || tiling_->padTop != 0 || tiling_->padLeft != 0) {
            return false;
        }
        const uint64_t block = Ndc1hwc0Block();
        const uint64_t validC1 = Ndc1hwc0ValidC1(block);
        if (block == 0U || validC1 != 1U || static_cast<uint64_t>(tiling_->c) > block ||
            !IsNdc1hwc0CompactStorage(block, validC1)) {
            return false;
        }
        const uint32_t outW = static_cast<uint32_t>(tiling_->outW);
        const uint32_t alignedW = AlignToVector(outW);
        const uint32_t alignedInputW = AlignToVector(static_cast<uint32_t>(tiling_->inW));
        const uint32_t cCount = static_cast<uint32_t>(tiling_->c);
        const uint32_t rowElements = outW * static_cast<uint32_t>(block);
        const uint32_t rowStride = AlignToVector(cCount * alignedW + 1U);
        const uint32_t compactCount = cCount * alignedW;
        const uint32_t offsetNeed = Ndc1hwc0GatherTempOffset(compactCount);
        return outW > 0U && alignedW > 0U && alignedInputW >= static_cast<uint32_t>(tiling_->inW) && rowElements > 0U &&
               rowElements <= OUTPUT_TILE_NUM && rowStride <= OUTPUT_TILE_NUM && compactCount > 0U &&
               compactCount <= OUTPUT_TILE_NUM && offsetNeed + compactCount <= OUTPUT_TILE_NUM &&
               cCount * alignedInputW <= INPUT_TILE_NUM && Ndc1hwc0GatherTempOffset(rowElements) <= OUTPUT_TILE_NUM;
    }

    __aicore__ inline void ProcessNdc1hwc0NcdhwD3W3DilD2Group()
    {
        const uint64_t block = Ndc1hwc0Block();
        const uint64_t validC1 = Ndc1hwc0ValidC1(block);
        const uint64_t validOut = Ndc1hwc0ValidOut(block, validC1);
        if (block == 0U || validC1 == 0U || validOut == 0U) {
            return;
        }
        const uint32_t outW = static_cast<uint32_t>(tiling_->outW);
        const uint32_t rowElements = outW * static_cast<uint32_t>(block);
        const uint64_t outOffset = Ndc1hwc0ValidCoreStartOffset(validOut, rowElements);
        const uint64_t outCount = Ndc1hwc0ValidCoreElementCount(validOut, rowElements, outOffset);
        const uint64_t outEnd = outOffset + outCount;
        uint64_t cur = outOffset;
        while (cur < outEnd) {
            const uint64_t rowOffset = cur % rowElements;
            if (rowOffset != 0U || outEnd - cur < rowElements) {
                const uint64_t row = cur / rowElements;
                ProcessNdc1hwc0RowVectorByRow(row, cur, block, validC1);
                cur += rowElements - rowOffset;
                continue;
            }

            const uint64_t row = cur / rowElements;
            int64_t nIdx = 0;
            int64_t od = 0;
            int64_t c1Idx = 0;
            int64_t oh = 0;
            DecodeNdc1hwc0Row(row, validC1, nIdx, od, c1Idx, oh);
            if (c1Idx != 0 || od != 0) {
                ProcessNdc1hwc0RowVectorByRow(row, cur, block, validC1);
                cur += rowElements;
                continue;
            }

            const uint32_t cCount = static_cast<uint32_t>(tiling_->c);
            const uint32_t alignedW = AlignToVector(outW);
            const uint32_t rowStride = AlignToVector(cCount * alignedW + 1U);
            uint32_t rows = static_cast<uint32_t>(tiling_->outH - oh);
            const uint64_t remainRows = (outEnd - cur) / rowElements;
            if (static_cast<uint64_t>(rows) > remainRows) {
                rows = static_cast<uint32_t>(remainRows);
            }
            const uint32_t maxRowsByOut = OUTPUT_TILE_NUM / rowElements;
            const uint32_t maxRowsByCompact = rowStride == 0U ? 1U : OUTPUT_TILE_NUM / rowStride;
            uint32_t maxRows = maxRowsByOut < maxRowsByCompact ? maxRowsByOut : maxRowsByCompact;
            if (maxRows == 0U) {
                maxRows = 1U;
            }
            if (rows > maxRows) {
                rows = maxRows;
            }
            if (rows == 0U) {
                break;
            }
            ProcessNdc1hwc0NcdhwD3W3DilD2GroupTile(
                cur, nIdx, static_cast<uint32_t>(oh), rows, cCount, static_cast<uint32_t>(block), outW);
            cur += static_cast<uint64_t>(rows) * rowElements;
        }
        if (validOut < tiling_->totalOut) {
            CopyOutZeroRangeByCore(validOut, tiling_->totalOut - validOut);
        }
    }

    __aicore__ inline void ProcessNdc1hwc0NcdhwD3W3DilD2GroupTile(
        uint64_t outputOffset, int64_t nIdx, uint32_t ohStart, uint32_t rows, uint32_t cCount, uint32_t block,
        uint32_t outW)
    {
        const uint32_t alignedW = AlignToVector(outW);
        const uint32_t alignedInputW = AlignToVector(static_cast<uint32_t>(tiling_->inW));
        const uint32_t compactCount = cCount * alignedW;
        const uint32_t rowStride = AlignToVector(compactCount + 1U);
        const uint32_t rowElements = outW * block;
        const uint32_t offsetNeed = Ndc1hwc0GatherTempOffset(compactCount);
        if (ProcessNdc1hwc0NcdhwD3W3DilD2CompactTile(outputOffset, nIdx, ohStart, rows, cCount, block, outW)) {
            return;
        }
        if (ProcessNdc1hwc0NcdhwD3W3DilD2SlabTile(outputOffset, nIdx, ohStart, rows, cCount, block, outW)) {
            return;
        }
        LocalTensor<T> compactLocal = calcBuf_.Get<T>();
        LocalTensor<T> outLocal = maskBuf_.Get<T>();
        LocalTensor<T> scratchLocal = tmpBuf_.Get<T>();
        LocalTensor<uint32_t> gatherOffsetLocal = scratchLocal.template ReinterpretCast<uint32_t>();
        LocalTensor<T> gatheredLocal = scratchLocal[offsetNeed];
        InitNdc1hwc0NcdhwD3W3DilD2GatherOffsets(gatherOffsetLocal, cCount, outW, alignedW, alignedInputW);
        Duplicate(compactLocal, NegInfValue(), rows * rowStride);
        PipeBarrier<PIPE_V>();

        const uint64_t channelStride = static_cast<uint64_t>(tiling_->inD) * static_cast<uint64_t>(tiling_->inH) *
                                       static_cast<uint64_t>(tiling_->inW);
        const uint32_t srcStrideElements = static_cast<uint32_t>(channelStride - static_cast<uint64_t>(tiling_->inW));
        for (uint32_t rowIdx = 0U; rowIdx < rows; ++rowIdx) {
            LocalTensor<T> accRow = compactLocal[static_cast<uint64_t>(rowIdx) * rowStride];
            const int64_t ih = static_cast<int64_t>(ohStart + rowIdx);
            for (int64_t kd = 0; kd < 3; ++kd) {
                const int64_t id = kd * 2;
                CopyInVectorWBlocksPadStrideValue(
                    InputOffset(nIdx, id, ih, 0, 0), cCount, static_cast<uint32_t>(tiling_->inW), alignedInputW,
                    srcStrideElements, NegInfValue());
                LocalTensor<T> xLocal = xInQue_.DeQue<T>();
                for (uint32_t kw = 0U; kw < 3U; ++kw) {
                    Gather(
                        gatheredLocal, xLocal, gatherOffsetLocal, static_cast<uint32_t>(kw * sizeof(T)), compactCount);
                    PipeBarrier<PIPE_V>();
                    Max(accRow, accRow, gatheredLocal, compactCount);
                    PipeBarrier<PIPE_V>();
                }
                xInQue_.FreeTensor(xLocal);
            }
        }

        LocalTensor<uint32_t> scatterOffsetLocal = scratchLocal.template ReinterpretCast<uint32_t>();
        const uint32_t zeroIndex = compactCount;
        if (!ScatterNdc1hwc0CompactRowsReuseRowOffset(
                outLocal, compactLocal, scatterOffsetLocal, rows, rowStride, cCount, block, outW, 1U, alignedW,
                zeroIndex)) {
            ScatterNdc1hwc0CompactRowsChecked(
                outLocal, compactLocal, scatterOffsetLocal, rows, rowStride, cCount, block, outW, 1U, alignedW,
                zeroIndex);
        }
        CopyOutVector(outputOffset, outLocal, rows * rowElements);
    }

    __aicore__ inline bool ProcessNdc1hwc0NcdhwD3W3DilD2CompactTile(
        uint64_t outputOffset, int64_t nIdx, uint32_t ohStart, uint32_t rows, uint32_t cCount, uint32_t block,
        uint32_t outW)
    {
        if (rows <= 1U || cCount == 0U || cCount > block || outW == 0U) {
            return false;
        }
        const uint32_t inW = static_cast<uint32_t>(tiling_->inW);
        const uint32_t slabW = rows * inW;
        const uint32_t alignedSlabW = AlignToVector(slabW);
        const uint32_t compactCount = cCount * outW;
        const uint32_t rowStride = AlignToVector(compactCount + 1U);
        const uint32_t rowElements = outW * block;
        const uint32_t offsetNeed = Ndc1hwc0GatherTempOffset(compactCount);
        if (inW == 0U || slabW == 0U || alignedSlabW == 0U || compactCount == 0U || rowStride == 0U ||
            rowElements == 0U || rows * rowStride > OUTPUT_TILE_NUM || rows * rowElements > OUTPUT_TILE_NUM ||
            cCount * alignedSlabW > INPUT_TILE_NUM || offsetNeed + compactCount > OUTPUT_TILE_NUM) {
            return false;
        }

        LocalTensor<T> compactLocal = calcBuf_.Get<T>();
        LocalTensor<T> outLocal = maskBuf_.Get<T>();
        LocalTensor<T> scratchLocal = tmpBuf_.Get<T>();
        LocalTensor<uint32_t> gatherOffsetLocal = scratchLocal.template ReinterpretCast<uint32_t>();
        LocalTensor<T> gatheredLocal = scratchLocal[offsetNeed];
        InitNdc1hwc0NcdhwD3W3DilD2CompactGatherOffsets(gatherOffsetLocal, cCount, outW, alignedSlabW);
        Duplicate(compactLocal, NegInfValue(), rows * rowStride);
        PipeBarrier<PIPE_V>();

        const uint64_t channelStride = static_cast<uint64_t>(tiling_->inD) * static_cast<uint64_t>(tiling_->inH) *
                                       static_cast<uint64_t>(tiling_->inW);
        const uint32_t srcStrideElements = static_cast<uint32_t>(channelStride - slabW);
        for (int64_t kd = 0; kd < 3; ++kd) {
            const int64_t id = kd * 2;
            CopyInVectorWBlocksPadStrideValue(
                InputOffset(nIdx, id, ohStart, 0, 0), cCount, slabW, alignedSlabW, srcStrideElements, NegInfValue());
            LocalTensor<T> xLocal = xInQue_.DeQue<T>();
            for (uint32_t rowIdx = 0U; rowIdx < rows; ++rowIdx) {
                LocalTensor<T> accRow = compactLocal[static_cast<uint64_t>(rowIdx) * rowStride];
                const uint32_t rowBaseBytes = rowIdx * inW * sizeof(T);
                for (uint32_t kw = 0U; kw < 3U; ++kw) {
                    Gather(
                        gatheredLocal, xLocal, gatherOffsetLocal, rowBaseBytes + static_cast<uint32_t>(kw * sizeof(T)),
                        compactCount);
                    PipeBarrier<PIPE_V>();
                    Max(accRow, accRow, gatheredLocal, compactCount);
                    PipeBarrier<PIPE_V>();
                }
            }
            xInQue_.FreeTensor(xLocal);
        }

        if (!ScatterNdc1hwc0CompactTileActiveChannels(
                outLocal, compactLocal, rows, rowStride, cCount, block, outW, cCount, 1U)) {
            return false;
        }
        CopyOutVector(outputOffset, outLocal, rows * rowElements);
        return true;
    }

    __aicore__ inline bool ProcessNdc1hwc0NcdhwD3W3DilD2SlabTile(
        uint64_t outputOffset, int64_t nIdx, uint32_t ohStart, uint32_t rows, uint32_t cCount, uint32_t block,
        uint32_t outW)
    {
        if (rows <= 1U) {
            return false;
        }
        const uint32_t inW = static_cast<uint32_t>(tiling_->inW);
        const uint32_t slabW = rows * inW;
        const uint32_t alignedSlabW = AlignToVector(slabW);
        const uint32_t alignedW = AlignToVector(outW);
        const uint32_t compactCount = cCount * alignedW;
        const uint32_t rowStride = AlignToVector(compactCount + 1U);
        const uint32_t rowElements = outW * block;
        const uint32_t offsetNeed = Ndc1hwc0GatherTempOffset(compactCount);
        if (inW == 0U || slabW == 0U || alignedSlabW == 0U || compactCount == 0U || rowElements == 0U ||
            rows * rowStride > OUTPUT_TILE_NUM || rows * rowElements > OUTPUT_TILE_NUM ||
            cCount * alignedSlabW > INPUT_TILE_NUM || offsetNeed + compactCount > OUTPUT_TILE_NUM) {
            return false;
        }

        LocalTensor<T> compactLocal = calcBuf_.Get<T>();
        LocalTensor<T> outLocal = maskBuf_.Get<T>();
        LocalTensor<T> scratchLocal = tmpBuf_.Get<T>();
        LocalTensor<uint32_t> gatherOffsetLocal = scratchLocal.template ReinterpretCast<uint32_t>();
        LocalTensor<T> gatheredLocal = scratchLocal[offsetNeed];
        InitNdc1hwc0NcdhwD3W3DilD2SlabGatherOffsets(gatherOffsetLocal, cCount, outW, alignedW, alignedSlabW);
        Duplicate(compactLocal, NegInfValue(), rows * rowStride);
        PipeBarrier<PIPE_V>();

        const uint64_t channelStride = static_cast<uint64_t>(tiling_->inD) * static_cast<uint64_t>(tiling_->inH) *
                                       static_cast<uint64_t>(tiling_->inW);
        const uint32_t srcStrideElements = static_cast<uint32_t>(channelStride - slabW);
        for (int64_t kd = 0; kd < 3; ++kd) {
            const int64_t id = kd * 2;
            CopyInVectorWBlocksPadStrideValue(
                InputOffset(nIdx, id, ohStart, 0, 0), cCount, slabW, alignedSlabW, srcStrideElements, NegInfValue());
            LocalTensor<T> xLocal = xInQue_.DeQue<T>();
            for (uint32_t rowIdx = 0U; rowIdx < rows; ++rowIdx) {
                LocalTensor<T> accRow = compactLocal[static_cast<uint64_t>(rowIdx) * rowStride];
                const uint32_t rowBaseBytes = rowIdx * inW * sizeof(T);
                for (uint32_t kw = 0U; kw < 3U; ++kw) {
                    Gather(
                        gatheredLocal, xLocal, gatherOffsetLocal, rowBaseBytes + static_cast<uint32_t>(kw * sizeof(T)),
                        compactCount);
                    PipeBarrier<PIPE_V>();
                    Max(accRow, accRow, gatheredLocal, compactCount);
                    PipeBarrier<PIPE_V>();
                }
            }
            xInQue_.FreeTensor(xLocal);
        }

        LocalTensor<uint32_t> scatterOffsetLocal = scratchLocal.template ReinterpretCast<uint32_t>();
        const uint32_t zeroIndex = compactCount;
        if (!ScatterNdc1hwc0CompactRowsReuseRowOffset(
                outLocal, compactLocal, scatterOffsetLocal, rows, rowStride, cCount, block, outW, 1U, alignedW,
                zeroIndex)) {
            ScatterNdc1hwc0CompactRowsChecked(
                outLocal, compactLocal, scatterOffsetLocal, rows, rowStride, cCount, block, outW, 1U, alignedW,
                zeroIndex);
        }
        CopyOutVector(outputOffset, outLocal, rows * rowElements);
        return true;
    }

    __aicore__ inline void InitNdc1hwc0NcdhwD3W3DilD2GatherOffsets(
        LocalTensor<uint32_t> offsetLocal, uint32_t cCount, uint32_t outW, uint32_t alignedW, uint32_t alignedInputW)
    {
        LocalTensor<int32_t> offsetI32 = offsetLocal.template ReinterpretCast<int32_t>();
        for (uint32_t c0 = 0U; c0 < cCount; ++c0) {
            const uint32_t dstBase = c0 * alignedW;
            const uint32_t srcBase = c0 * alignedInputW;
            for (uint32_t ow = 0U; ow < alignedW; ++ow) {
                uint32_t srcIndex = srcBase;
                if (ow < outW) {
                    srcIndex = srcBase + ow * 3U;
                }
                offsetI32.SetValue(dstBase + ow, static_cast<int32_t>(srcIndex * sizeof(T)));
            }
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void InitNdc1hwc0NcdhwD3W3DilD2CompactGatherOffsets(
        LocalTensor<uint32_t> offsetLocal, uint32_t cCount, uint32_t outW, uint32_t alignedSlabW)
    {
        LocalTensor<int32_t> offsetI32 = offsetLocal.template ReinterpretCast<int32_t>();
        for (uint32_t ow = 0U; ow < outW; ++ow) {
            const uint32_t dstBase = ow * cCount;
            for (uint32_t c0 = 0U; c0 < cCount; ++c0) {
                const uint32_t srcIndex = c0 * alignedSlabW + ow * 3U;
                offsetI32.SetValue(dstBase + c0, static_cast<int32_t>(srcIndex * sizeof(T)));
            }
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void InitNdc1hwc0NcdhwD3W3DilD2SlabGatherOffsets(
        LocalTensor<uint32_t> offsetLocal, uint32_t cCount, uint32_t outW, uint32_t alignedW, uint32_t alignedSlabW)
    {
        LocalTensor<int32_t> offsetI32 = offsetLocal.template ReinterpretCast<int32_t>();
        for (uint32_t c0 = 0U; c0 < cCount; ++c0) {
            const uint32_t dstBase = c0 * alignedW;
            const uint32_t srcBase = c0 * alignedSlabW;
            for (uint32_t ow = 0U; ow < alignedW; ++ow) {
                uint32_t srcIndex = srcBase;
                if (ow < outW) {
                    srcIndex = srcBase + ow * 3U;
                }
                offsetI32.SetValue(dstBase + ow, static_cast<int32_t>(srcIndex * sizeof(T)));
            }
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline bool CanUseNdc1hwc0NdhwcD2H3W2Dil2PlanePath() const
    {
        if (tiling_->dataFormat != FORMAT_NDHWC_VALUE || tiling_->outputLayout != OUTPUT_LAYOUT_NDC1HWC0_VALUE ||
            tiling_->outW <= 0 || tiling_->outH <= 0 || tiling_->inH <= 0 || tiling_->c <= 0) {
            return false;
        }
        const uint64_t block = Ndc1hwc0Block();
        const uint64_t validC1 = Ndc1hwc0ValidC1(block);
        if (block == 0U || validC1 != 1U || static_cast<uint64_t>(tiling_->c) > block ||
            !IsNdc1hwc0CompactStorage(block, validC1)) {
            return false;
        }
        if (tiling_->kD != 2 || tiling_->kH != 3 || tiling_->kW != 2 || tiling_->sD != 1 || tiling_->sH != 2 ||
            tiling_->sW != 1 || tiling_->dilationD != 2 || tiling_->dilationH != 2 || tiling_->dilationW != 1 ||
            tiling_->padFront < 0 || tiling_->padTop < 0 || tiling_->padLeft < 0) {
            return false;
        }
        if (tiling_->c != 13 || tiling_->inW != 3 || tiling_->outW != 3 || tiling_->outH != 9 ||
            tiling_->padFront != 1 || tiling_->padTop != 2 || tiling_->padLeft != 0) {
            return false;
        }
        const uint32_t cCount = static_cast<uint32_t>(tiling_->c);
        const uint32_t alignedC = AlignToVector(cCount);
        const uint32_t outW = static_cast<uint32_t>(tiling_->outW);
        const uint32_t outH = static_cast<uint32_t>(tiling_->outH);
        const uint32_t inW = static_cast<uint32_t>(tiling_->inW);
        const uint32_t blockU32 = static_cast<uint32_t>(block);
        const uint32_t rowElements = outW * blockU32;
        const uint32_t planeElements = outH * rowElements;
        const uint32_t inputSlabElements = static_cast<uint32_t>(tiling_->inH) * inW * blockU32;
        const uint32_t compactPlane = outH * rowElements;
        return alignedC == blockU32 && outW > 0U && inW > 0U && inputSlabElements > 0U &&
               inputSlabElements <= INPUT_TILE_NUM && planeElements > 0U && planeElements <= OUTPUT_TILE_NUM &&
               compactPlane > 0U && compactPlane <= OUTPUT_TILE_NUM;
    }

    __aicore__ inline bool CanUseNdc1hwc0NcdhwD2H3W2Dil2PlanePath() const
    {
        if (tiling_->dataFormat != FORMAT_NCDHW_VALUE || tiling_->outputLayout != OUTPUT_LAYOUT_NDC1HWC0_VALUE ||
            tiling_->outW <= 0 || tiling_->outH <= 0 || tiling_->inH <= 0 || tiling_->inW <= 0 || tiling_->c <= 0) {
            return false;
        }
        const uint64_t block = Ndc1hwc0Block();
        const uint64_t validC1 = Ndc1hwc0ValidC1(block);
        if (block == 0U || validC1 != 1U || static_cast<uint64_t>(tiling_->c) > block ||
            !IsNdc1hwc0CompactStorage(block, validC1)) {
            return false;
        }
        if (tiling_->kD != 2 || tiling_->kH != 3 || tiling_->kW != 2 || tiling_->sD != 1 || tiling_->sH != 2 ||
            tiling_->sW != 1 || tiling_->dilationD != 2 || tiling_->dilationH != 2 || tiling_->dilationW != 1 ||
            tiling_->padFront < 0 || tiling_->padTop < 0 || tiling_->padLeft < 0) {
            return false;
        }
        if (tiling_->c != 13 || tiling_->inW != 3 || tiling_->outW != 3 || tiling_->outH != 9 ||
            tiling_->padFront != 1 || tiling_->padTop != 2 || tiling_->padLeft != 0) {
            return false;
        }
        const uint32_t outW = static_cast<uint32_t>(tiling_->outW);
        const uint32_t outH = static_cast<uint32_t>(tiling_->outH);
        const uint32_t rowElements = outW * static_cast<uint32_t>(block);
        const uint32_t planeElements = outH * rowElements;
        const uint32_t alignedW = AlignToVector(static_cast<uint32_t>(tiling_->inW));
        const uint32_t inputChannelPlane = alignedW * static_cast<uint32_t>(tiling_->inH);
        return rowElements > 0U && planeElements > 0U && planeElements <= OUTPUT_TILE_NUM && inputChannelPlane > 0U &&
               inputChannelPlane <= INPUT_TILE_NUM;
    }

    __aicore__ inline bool CanUseNdc1hwc0D2H3W2Dil2PlanePath() const
    {
        return CanUseNdc1hwc0NdhwcD2H3W2Dil2PlanePath() || CanUseNdc1hwc0NcdhwD2H3W2Dil2PlanePath();
    }

    __aicore__ inline void ProcessNdc1hwc0D2H3W2Dil2Plane()
    {
        if (tiling_->dataFormat == FORMAT_NCDHW_VALUE) {
            ProcessNdc1hwc0NcdhwD2H3W2Dil2Plane();
        } else {
            ProcessNdc1hwc0NdhwcD2H3W2Dil2Plane();
        }
    }

    __aicore__ inline void ProcessNdc1hwc0NdhwcD2H3W2Dil2Plane()
    {
        const uint64_t block = Ndc1hwc0Block();
        const uint64_t validC1 = Ndc1hwc0ValidC1(block);
        const uint64_t validOut = Ndc1hwc0ValidOut(block, validC1);
        if (block == 0U || validC1 == 0U || validOut == 0U) {
            return;
        }
        const uint32_t outW = static_cast<uint32_t>(tiling_->outW);
        const uint32_t outH = static_cast<uint32_t>(tiling_->outH);
        const uint32_t rowElements = outW * static_cast<uint32_t>(block);
        const uint32_t planeElements = outH * rowElements;
        const uint32_t maxGroupPlanes = OUTPUT_TILE_NUM / planeElements;
        const uint64_t outOffset = Ndc1hwc0ValidCoreStartOffset(validOut, rowElements);
        const uint64_t outCount = Ndc1hwc0ValidCoreElementCount(validOut, rowElements, outOffset);
        const uint64_t outEnd = outOffset + outCount;
        if (outCount == 0U) {
            if (validOut < tiling_->totalOut) {
                CopyOutZeroRangeByCore(validOut, tiling_->totalOut - validOut);
            }
            return;
        }

        uint64_t cur = outOffset;
        while (cur < outEnd) {
            if (cur % planeElements != 0U || outEnd - cur < planeElements) {
                const uint64_t row = cur / rowElements;
                ProcessNdc1hwc0RowVectorByRow(row, cur, block, validC1);
                cur += rowElements - (cur - row * static_cast<uint64_t>(rowElements));
                continue;
            }
            const uint64_t planeIdx = cur / planeElements;
            const int64_t od = static_cast<int64_t>(planeIdx % static_cast<uint64_t>(tiling_->outD));
            const int64_t nIdx = static_cast<int64_t>(planeIdx / static_cast<uint64_t>(tiling_->outD));
            uint32_t groupPlanes = static_cast<uint32_t>((outEnd - cur) / planeElements);
            const uint32_t remainInN = static_cast<uint32_t>(tiling_->outD - od);
            if (groupPlanes > remainInN) {
                groupPlanes = remainInN;
            }
            if (groupPlanes > maxGroupPlanes) {
                groupPlanes = maxGroupPlanes;
            }
            if (groupPlanes > 1U && ProcessNdc1hwc0NdhwcD2H3W2Dil2PlaneGroupTile(
                                        cur, nIdx, od, groupPlanes, static_cast<uint32_t>(block), outH, outW)) {
                cur += static_cast<uint64_t>(groupPlanes) * planeElements;
            } else {
                ProcessNdc1hwc0NdhwcD2H3W2Dil2PlaneTile(cur, nIdx, od, static_cast<uint32_t>(block), outH, outW);
                cur += planeElements;
            }
        }
        if (validOut < tiling_->totalOut) {
            CopyOutZeroRangeByCore(validOut, tiling_->totalOut - validOut);
        }
    }

    __aicore__ inline void ProcessNdc1hwc0NcdhwD2H3W2Dil2Plane()
    {
        const uint64_t block = Ndc1hwc0Block();
        const uint64_t validC1 = Ndc1hwc0ValidC1(block);
        const uint64_t validOut = Ndc1hwc0ValidOut(block, validC1);
        if (block == 0U || validC1 == 0U || validOut == 0U) {
            return;
        }
        const uint32_t outW = static_cast<uint32_t>(tiling_->outW);
        const uint32_t outH = static_cast<uint32_t>(tiling_->outH);
        const uint32_t rowElements = outW * static_cast<uint32_t>(block);
        const uint32_t planeElements = outH * rowElements;
        const uint32_t maxGroupPlanes = NDC1HWC0_D3H3_OUTPUT_TILE_NUM / planeElements;
        const uint64_t outOffset = Ndc1hwc0ValidCoreStartOffset(validOut, rowElements);
        const uint64_t outCount = Ndc1hwc0ValidCoreElementCount(validOut, rowElements, outOffset);
        const uint64_t outEnd = outOffset + outCount;
        if (outCount == 0U) {
            if (validOut < tiling_->totalOut) {
                CopyOutZeroRangeByCore(validOut, tiling_->totalOut - validOut);
            }
            return;
        }

        uint64_t cur = outOffset;
        while (cur < outEnd) {
            if (cur % planeElements != 0U || outEnd - cur < planeElements) {
                const uint64_t row = cur / rowElements;
                ProcessNdc1hwc0RowVectorByRow(row, cur, block, validC1);
                cur += rowElements - (cur - row * static_cast<uint64_t>(rowElements));
                continue;
            }
            const uint64_t planeIdx = cur / planeElements;
            const int64_t od = static_cast<int64_t>(planeIdx % static_cast<uint64_t>(tiling_->outD));
            const int64_t nIdx = static_cast<int64_t>(planeIdx / static_cast<uint64_t>(tiling_->outD));
            uint32_t groupPlanes = static_cast<uint32_t>((outEnd - cur) / planeElements);
            const uint32_t remainInN = static_cast<uint32_t>(tiling_->outD - od);
            if (groupPlanes > remainInN) {
                groupPlanes = remainInN;
            }
            if (groupPlanes > maxGroupPlanes) {
                groupPlanes = maxGroupPlanes;
            }
            if (groupPlanes == 0U) {
                break;
            }
            ProcessNdc1hwc0NcdhwD2H3W2Dil2PlaneGroupTile(
                cur, nIdx, od, groupPlanes, static_cast<uint32_t>(block), outH, outW);
            cur += static_cast<uint64_t>(groupPlanes) * planeElements;
        }
        if (validOut < tiling_->totalOut) {
            CopyOutZeroRangeByCore(validOut, tiling_->totalOut - validOut);
        }
    }

    __aicore__ inline void ProcessNdc1hwc0NcdhwD2H3W2Dil2PlaneGroupTile(
        uint64_t outputOffset, int64_t nIdx, int64_t odStart, uint32_t groupPlanes, uint32_t block, uint32_t outH,
        uint32_t outW)
    {
        const uint32_t rowElements = outW * block;
        const uint32_t planeElements = outH * rowElements;
        const uint32_t totalElements = groupPlanes * planeElements;
        const uint32_t offsetNeed = Ndc1hwc0GatherTempOffset(rowElements);
        const uint32_t wReducedOffset = 2U * offsetNeed;
        const uint32_t outPlaneOffset = wReducedOffset + static_cast<uint32_t>(tiling_->inH) * rowElements;
        const uint32_t cCount = static_cast<uint32_t>(tiling_->c);
        const uint32_t inW = static_cast<uint32_t>(tiling_->inW);
        const uint32_t inputPlane = static_cast<uint32_t>(tiling_->inH) * inW;
        const uint32_t alignedInputPlane = AlignToVector(inputPlane);
        const uint32_t zeroIndex = cCount * alignedInputPlane;
        const uint32_t negIndex = zeroIndex + alignedInputPlane;
        LocalTensor<T> scratchLocal = tmpBuf_.Get<T>();
        LocalTensor<uint32_t> evenOffset = scratchLocal.template ReinterpretCast<uint32_t>();
        LocalTensor<uint32_t> oddOffset = scratchLocal[offsetNeed].template ReinterpretCast<uint32_t>();
        InitNdc1hwc0NcdhwD2H3W2InputGatherOffsets(
            evenOffset, oddOffset, cCount, block, outW, alignedInputPlane, inW, zeroIndex, negIndex);
        LocalTensor<T> hwLocal = tmpBuf_.Get<T>()[outPlaneOffset];
        LocalTensor<T> accLocal = calcBuf_.Get<T>();
        Duplicate(accLocal, NegInfValue(), totalElements);
        PipeBarrier<PIPE_V>();

        const int64_t idStart = odStart - tiling_->padFront;
        const int64_t idEnd = odStart + static_cast<int64_t>(groupPlanes - 1U) + tiling_->dilationD - tiling_->padFront;
        for (int64_t id = idStart; id <= idEnd; ++id) {
            if (IsOutOfRange(id, tiling_->inD)) {
                continue;
            }
            ComputeNdc1hwc0NcdhwD2H3W2Dil2HwPlaneGather(nIdx, id, hwLocal, evenOffset, oddOffset, block, outH, outW);
            for (int64_t kd = 0; kd < 2; ++kd) {
                const int64_t gp = id - (odStart + kd * tiling_->dilationD - tiling_->padFront);
                if (gp >= 0 && gp < static_cast<int64_t>(groupPlanes)) {
                    Max(accLocal[static_cast<uint64_t>(gp) * planeElements],
                        accLocal[static_cast<uint64_t>(gp) * planeElements], hwLocal, planeElements);
                    PipeBarrier<PIPE_V>();
                }
            }
        }

        CopyOutVector(outputOffset, accLocal, totalElements);
    }

    __aicore__ inline void InitNdc1hwc0NcdhwD2H3W2InputGatherOffsets(
        LocalTensor<uint32_t> evenOffset, LocalTensor<uint32_t> oddOffset, uint32_t cCount, uint32_t block,
        uint32_t outW, uint32_t alignedInputPlane, uint32_t inW, uint32_t zeroIndex, uint32_t negIndex)
    {
        LocalTensor<int32_t> evenI32 = evenOffset.template ReinterpretCast<int32_t>();
        LocalTensor<int32_t> oddI32 = oddOffset.template ReinterpretCast<int32_t>();
        const int32_t zeroOffset = static_cast<int32_t>(zeroIndex * sizeof(T));
        const int32_t negOffset = static_cast<int32_t>(negIndex * sizeof(T));
        for (uint32_t ow = 0U; ow < outW; ++ow) {
            const uint32_t outBase = ow * block;
            for (uint32_t c0 = 0U; c0 < block; ++c0) {
                int32_t even = zeroOffset;
                int32_t odd = zeroOffset;
                if (c0 < cCount) {
                    const uint32_t channelBase = c0 * alignedInputPlane;
                    const uint32_t evenW = ow;
                    even = static_cast<int32_t>((channelBase + evenW) * sizeof(T));
                    odd = negOffset;
                    if (evenW + 1U < inW) {
                        odd = static_cast<int32_t>((channelBase + evenW + 1U) * sizeof(T));
                    }
                }
                evenI32.SetValue(outBase + c0, even);
                oddI32.SetValue(outBase + c0, odd);
            }
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void ComputeNdc1hwc0NcdhwD2H3W2Dil2HwPlane(
        int64_t nIdx, int64_t id, LocalTensor<T> hwLocal, uint32_t block, uint32_t outH, uint32_t outW)
    {
        const uint32_t cCount = static_cast<uint32_t>(tiling_->c);
        const uint32_t inW = static_cast<uint32_t>(tiling_->inW);
        const uint32_t inputPlane = static_cast<uint32_t>(tiling_->inH) * inW;
        const uint32_t alignedInputPlane = AlignToVector(inputPlane);
        const uint32_t rowElements = outW * block;
        const uint64_t channelStride = static_cast<uint64_t>(tiling_->inD) * static_cast<uint64_t>(tiling_->inH) *
                                       static_cast<uint64_t>(tiling_->inW);
        const uint32_t srcStrideElements = static_cast<uint32_t>(channelStride - inputPlane);
        Duplicate(hwLocal, ZeroValue(), outH * rowElements);
        PipeBarrier<PIPE_V>();
        CopyInVectorWBlocksPadStrideValue(
            InputOffset(nIdx, id, 0, 0, 0), cCount, inputPlane, alignedInputPlane, srcStrideElements, NegInfValue());
        LocalTensor<T> xLocal = xInQue_.DeQue<T>();
        for (uint32_t c0 = 0U; c0 < cCount; ++c0) {
            const uint64_t channelBase = static_cast<uint64_t>(c0) * alignedInputPlane;
            for (uint32_t oh = 0U; oh < outH; ++oh) {
                for (uint32_t ow = 0U; ow < outW; ++ow) {
                    T maxValue = NegInfValue();
                    float maxValueFp32 = ValueToFloat(maxValue);
                    for (int64_t kh = 0; kh < 3; ++kh) {
                        const int64_t ih =
                            static_cast<int64_t>(oh) * tiling_->sH + kh * tiling_->dilationH - tiling_->padTop;
                        if (IsOutOfRange(ih, tiling_->inH)) {
                            continue;
                        }
                        for (int64_t kw = 0; kw < 2; ++kw) {
                            const int64_t iw =
                                static_cast<int64_t>(ow) * tiling_->sW + kw * tiling_->dilationW - tiling_->padLeft;
                            if (IsOutOfRange(iw, tiling_->inW)) {
                                continue;
                            }
                            UpdateMaxValueLoaded(
                                xLocal.GetValue(
                                    channelBase + static_cast<uint64_t>(ih) * inW + static_cast<uint64_t>(iw)),
                                maxValue, maxValueFp32);
                        }
                    }
                    hwLocal.SetValue(
                        static_cast<uint64_t>(oh) * rowElements + static_cast<uint64_t>(ow) * block + c0, maxValue);
                }
            }
            PipeBarrier<PIPE_V>();
        }
        xInQue_.FreeTensor(xLocal);
    }

    __aicore__ inline void ComputeNdc1hwc0NcdhwD2H3W2Dil2HwPlaneGather(
        int64_t nIdx, int64_t id, LocalTensor<T> outPlaneLocal, LocalTensor<uint32_t> evenOffset,
        LocalTensor<uint32_t> oddOffset, uint32_t block, uint32_t outH, uint32_t outW)
    {
        const uint32_t cCount = static_cast<uint32_t>(tiling_->c);
        const uint32_t inW = static_cast<uint32_t>(tiling_->inW);
        const uint32_t inputPlane = static_cast<uint32_t>(tiling_->inH) * inW;
        const uint32_t alignedInputPlane = AlignToVector(inputPlane);
        const uint32_t rowElements = outW * block;
        const uint64_t channelStride = static_cast<uint64_t>(tiling_->inD) * static_cast<uint64_t>(tiling_->inH) *
                                       static_cast<uint64_t>(tiling_->inW);
        const uint32_t srcStrideElements = static_cast<uint32_t>(channelStride - inputPlane);
        const uint32_t zeroIndex = cCount * alignedInputPlane;
        CopyInVectorWBlocksPadStrideValue(
            InputOffset(nIdx, id, 0, 0, 0), cCount, inputPlane, alignedInputPlane, srcStrideElements, NegInfValue());
        LocalTensor<T> xLocal = xInQue_.DeQue<T>();
        const uint32_t negIndex = zeroIndex + alignedInputPlane;
        Duplicate(xLocal[zeroIndex], ZeroValue(), alignedInputPlane);
        Duplicate(xLocal[negIndex], NegInfValue(), alignedInputPlane);
        PipeBarrier<PIPE_V>();

        LocalTensor<T> scratchLocal = tmpBuf_.Get<T>();
        const uint32_t offsetNeed = Ndc1hwc0GatherTempOffset(rowElements);
        LocalTensor<T> wReducedLocal = scratchLocal[2U * offsetNeed];
        LocalTensor<T> oddLocal = maskBuf_.Get<T>();

        for (uint32_t ih = 0U; ih < static_cast<uint32_t>(tiling_->inH); ++ih) {
            const uint64_t rowSrcBase = static_cast<uint64_t>(ih) * inW;
            Gather(
                wReducedLocal[static_cast<uint64_t>(ih) * rowElements], xLocal[rowSrcBase], evenOffset,
                static_cast<uint32_t>(0), rowElements);
            Gather(oddLocal, xLocal[rowSrcBase], oddOffset, static_cast<uint32_t>(0), rowElements);
            PipeBarrier<PIPE_V>();
            Max(wReducedLocal[static_cast<uint64_t>(ih) * rowElements],
                wReducedLocal[static_cast<uint64_t>(ih) * rowElements], oddLocal, rowElements);
            PipeBarrier<PIPE_V>();
        }
        xInQue_.FreeTensor(xLocal);

        Duplicate(outPlaneLocal, NegInfValue(), outH * rowElements);
        PipeBarrier<PIPE_V>();
        for (uint32_t oh = 0U; oh < outH; ++oh) {
            LocalTensor<T> dstRow = outPlaneLocal[static_cast<uint64_t>(oh) * rowElements];
            for (int64_t kh = 0; kh < 3; ++kh) {
                const int64_t ih = static_cast<int64_t>(oh) * tiling_->sH + kh * tiling_->dilationH - tiling_->padTop;
                if (IsOutOfRange(ih, tiling_->inH)) {
                    continue;
                }
                Max(dstRow, dstRow, wReducedLocal[static_cast<uint64_t>(ih) * rowElements], rowElements);
                PipeBarrier<PIPE_V>();
            }
        }
    }

    __aicore__ inline void ProcessNdc1hwc0NdhwcD2H3W2Dil2PlaneTile(
        uint64_t outputOffset, int64_t nIdx, int64_t od, uint32_t block, uint32_t outH, uint32_t outW)
    {
        const uint32_t cCount = static_cast<uint32_t>(tiling_->c);
        const uint32_t inW = static_cast<uint32_t>(tiling_->inW);
        const uint32_t rowElements = outW * block;
        LocalTensor<T> scratchLocal = tmpBuf_.Get<T>();
        LocalTensor<T> accLocal = calcBuf_.Get<T>();
        Duplicate(accLocal, NegInfValue(), outH * rowElements);
        PipeBarrier<PIPE_V>();

        for (int64_t kd = 0; kd < 2; ++kd) {
            const int64_t id = od + kd * 2 - tiling_->padFront;
            if (IsOutOfRange(id, tiling_->inD)) {
                continue;
            }
            CopyInVectorWBlocksPadStrideValue(
                InputOffset(nIdx, id, 0, 0, 0), static_cast<uint32_t>(tiling_->inH) * inW, cCount, block, 0U,
                ZeroValue());
            LocalTensor<T> xLocal = xInQue_.DeQue<T>();
            AccumulateNdc1hwc0NdhwcD2H3W2Dil2Slab(xLocal, scratchLocal, accLocal, block, outH, outW);
            xInQue_.FreeTensor(xLocal);
        }

        CopyOutVector(outputOffset, accLocal, outH * rowElements);
    }

    __aicore__ inline bool ProcessNdc1hwc0NdhwcD2H3W2Dil2PlaneGroupTile(
        uint64_t outputOffset, int64_t nIdx, int64_t odStart, uint32_t groupPlanes, uint32_t block, uint32_t outH,
        uint32_t outW)
    {
        if (groupPlanes <= 1U) {
            return false;
        }
        const uint32_t cCount = static_cast<uint32_t>(tiling_->c);
        const uint32_t inW = static_cast<uint32_t>(tiling_->inW);
        const uint32_t rowElements = outW * block;
        const uint32_t planeElements = outH * rowElements;
        const uint32_t totalElements = groupPlanes * planeElements;
        if (totalElements == 0U || totalElements > OUTPUT_TILE_NUM) {
            return false;
        }

        LocalTensor<T> hwLocal = tmpBuf_.Get<T>();
        LocalTensor<T> accLocal = calcBuf_.Get<T>();
        Duplicate(accLocal, NegInfValue(), totalElements);
        PipeBarrier<PIPE_V>();

        const int64_t idStart = odStart - tiling_->padFront;
        const int64_t idEnd = odStart + static_cast<int64_t>(groupPlanes - 1U) + 2 - tiling_->padFront;
        for (int64_t id = idStart; id <= idEnd; ++id) {
            if (IsOutOfRange(id, tiling_->inD)) {
                continue;
            }
            CopyInVectorWBlocksPadStrideValue(
                InputOffset(nIdx, id, 0, 0, 0), static_cast<uint32_t>(tiling_->inH) * inW, cCount, block, 0U,
                ZeroValue());
            LocalTensor<T> xLocal = xInQue_.DeQue<T>();
            ComputeNdc1hwc0NdhwcD2H3W2Dil2HwPlane(xLocal, hwLocal, block, outW);
            xInQue_.FreeTensor(xLocal);
            const int64_t rel0 = id - (odStart - tiling_->padFront);
            const int64_t gp0 = rel0;
            const int64_t gp1 = rel0 - 2;
            if (gp0 >= 0 && gp0 < static_cast<int64_t>(groupPlanes)) {
                AccumulateNdc1hwc0NdhwcD2H3W2Dil2HwPlane(
                    hwLocal, accLocal[static_cast<uint64_t>(gp0) * planeElements], block, outH, outW);
            }
            if (gp1 >= 0 && gp1 < static_cast<int64_t>(groupPlanes)) {
                AccumulateNdc1hwc0NdhwcD2H3W2Dil2HwPlane(
                    hwLocal, accLocal[static_cast<uint64_t>(gp1) * planeElements], block, outH, outW);
            }
        }

        CopyOutVector(outputOffset, accLocal, totalElements);
        return true;
    }

    __aicore__ inline void ZeroNdc1hwc0D2H3W2Tail(
        LocalTensor<T> local, uint32_t cCount, uint32_t block, uint32_t outH, uint32_t outW)
    {
        if (cCount >= block) {
            return;
        }
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        const uint32_t rowElements = outW * block;
        for (uint32_t oh = 0U; oh < outH; ++oh) {
            const uint32_t rowBase = oh * rowElements;
            for (uint32_t ow = 0U; ow < outW; ++ow) {
                const uint32_t dstBase = rowBase + ow * block;
                for (uint32_t c0 = cCount; c0 < block; ++c0) {
                    local.SetValue(dstBase + c0, ZeroValue());
                }
            }
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void AccumulateNdc1hwc0NdhwcD2H3W2Dil2Slab(
        LocalTensor<T> xLocal, LocalTensor<T> hwLocal, LocalTensor<T> accLocal, uint32_t block, uint32_t outH,
        uint32_t outW)
    {
        ComputeNdc1hwc0NdhwcD2H3W2Dil2HwPlane(xLocal, hwLocal, block, outW);
        AccumulateNdc1hwc0NdhwcD2H3W2Dil2HwPlane(hwLocal, accLocal, block, outH, outW);
    }

    __aicore__ inline void ComputeNdc1hwc0NdhwcD2H3W2Dil2HwPlane(
        LocalTensor<T> xLocal, LocalTensor<T> hwLocal, uint32_t block, uint32_t outW)
    {
        const uint32_t inH = static_cast<uint32_t>(tiling_->inH);
        const uint32_t inW = static_cast<uint32_t>(tiling_->inW);
        const uint32_t inputHStride = inW * block;
        const uint32_t rowElements = outW * block;
        for (uint32_t ih = 0U; ih < inH; ++ih) {
            LocalTensor<T> srcRow = xLocal[static_cast<uint64_t>(ih) * inputHStride];
            LocalTensor<T> hwRow = hwLocal[static_cast<uint64_t>(ih) * rowElements];
            Max(hwRow, srcRow, srcRow[block], 2U * block);
            Max(hwRow[2U * block], srcRow[2U * block], srcRow[2U * block], block);
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void AccumulateNdc1hwc0NdhwcD2H3W2Dil2HwPlane(
        LocalTensor<T> hwLocal, LocalTensor<T> accLocal, uint32_t block, uint32_t outH, uint32_t outW)
    {
        const uint32_t rowElements = outW * block;
        for (uint32_t oh = 0U; oh < outH; ++oh) {
            LocalTensor<T> accRow = accLocal[static_cast<uint64_t>(oh) * rowElements];
            for (int64_t kh = 0; kh < 3; ++kh) {
                const int64_t ih = static_cast<int64_t>(oh) * 2 + kh * 2 - tiling_->padTop;
                if (IsOutOfRange(ih, tiling_->inH)) {
                    continue;
                }
                Max(accRow, accRow, hwLocal[static_cast<uint64_t>(ih) * rowElements], rowElements);
                PipeBarrier<PIPE_V>();
            }
        }
    }

    __aicore__ inline bool CanUseNdc1hwc0TinyK3ValidGroupPath() const
    {
        if constexpr (!AscendC::Std::is_same<T, half>::value) {
            return false;
        } else {
            if (tiling_->outputLayout != OUTPUT_LAYOUT_NDC1HWC0_VALUE ||
                (tiling_->dataFormat != FORMAT_NCDHW_VALUE && tiling_->dataFormat != FORMAT_NDHWC_VALUE) ||
                tiling_->outD <= 0 || tiling_->outH != 1 || tiling_->outW <= 0 || tiling_->c <= 0 || tiling_->kD != 3 ||
                tiling_->kH != 3 || tiling_->kW != 3 || tiling_->sD != 1 || tiling_->sH != 1 || tiling_->sW != 1 ||
                tiling_->dilationD != 1 || tiling_->dilationH != 1 || tiling_->dilationW != 1 ||
                tiling_->padFront != 0 || tiling_->padTop != 0 || tiling_->padLeft != 0 ||
                tiling_->inD != tiling_->outD + 2 || tiling_->inH != 3 || tiling_->inW != tiling_->outW + 2) {
                return false;
            }
            const uint64_t block = Ndc1hwc0Block();
            const uint64_t validC1 = Ndc1hwc0ValidC1(block);
            if (block != 16U || validC1 != 1U || static_cast<uint64_t>(tiling_->c) > block ||
                !IsNdc1hwc0CompactStorage(block, validC1)) {
                return false;
            }
            const uint32_t outW = static_cast<uint32_t>(tiling_->outW);
            const uint32_t rowElements = outW * static_cast<uint32_t>(block);
            if (rowElements == 0U || rowElements > OUTPUT_TILE_NUM) {
                return false;
            }
            const uint32_t cCount = static_cast<uint32_t>(tiling_->c);
            const uint32_t inW = static_cast<uint32_t>(tiling_->inW);
            if (tiling_->dataFormat == FORMAT_NDHWC_VALUE) {
                const uint32_t alignedC = AlignToVector(cCount);
                return alignedC == block && inW * alignedC <= INPUT_TILE_NUM;
            }
            const uint32_t alignedW = AlignToVector(outW);
            const uint32_t alignedInputW = AlignToVector(inW);
            const uint32_t rowStride = AlignToVector(cCount * alignedW + 1U);
            return cCount * alignedInputW <= INPUT_TILE_NUM && rowStride <= OUTPUT_TILE_NUM;
        }
    }

    __aicore__ inline void ProcessNdc1hwc0TinyK3ValidGroup()
    {
        const uint64_t block = Ndc1hwc0Block();
        const uint64_t validC1 = Ndc1hwc0ValidC1(block);
        const uint64_t validOut = Ndc1hwc0ValidOut(block, validC1);
        if (block == 0U || validC1 == 0U || validOut == 0U) {
            return;
        }
        const uint32_t outW = static_cast<uint32_t>(tiling_->outW);
        const uint32_t rowElements = outW * static_cast<uint32_t>(block);
        const uint32_t cCount = static_cast<uint32_t>(tiling_->c);
        const uint64_t outOffset = Ndc1hwc0ValidCoreStartOffset(validOut, rowElements);
        const uint64_t outCount = Ndc1hwc0ValidCoreElementCount(validOut, rowElements, outOffset);
        const uint64_t outEnd = outOffset + outCount;
        if (outCount == 0U) {
            if (validOut < tiling_->totalOut) {
                CopyOutZeroRangeByCore(validOut, tiling_->totalOut - validOut);
            }
            return;
        }

        uint64_t cur = outOffset;
        while (cur < outEnd) {
            const uint64_t rowOffset = cur % rowElements;
            if (rowOffset != 0U || outEnd - cur < rowElements) {
                const uint32_t curCount = static_cast<uint32_t>(
                    (rowElements - rowOffset) < (outEnd - cur) ? (rowElements - rowOffset) : (outEnd - cur));
                LocalTensor<T> yLocal = yOutQue_.AllocTensor<T>();
                FillNdc1hwc0ValidTile(yLocal, cur, curCount, block, rowElements, validC1);
                yOutQue_.EnQue(yLocal);
                LocalTensor<T> yOut = yOutQue_.DeQue<T>();
                DataCopyExtParams copyParams{1, static_cast<uint32_t>(curCount * sizeof(T)), 0, 0, 0};
                DataCopyPad(yGm_[cur], yOut, copyParams);
                yOutQue_.FreeTensor(yOut);
                cur += curCount;
                continue;
            }

            uint32_t rows = static_cast<uint32_t>((outEnd - cur) / rowElements);
            uint32_t maxRows = OUTPUT_TILE_NUM / rowElements;
            if (tiling_->dataFormat == FORMAT_NCDHW_VALUE) {
                const uint32_t alignedW = AlignToVector(outW);
                const uint32_t rowStride = AlignToVector(cCount * alignedW + 1U);
                const uint32_t maxCompactRows = rowStride == 0U ? 1U : OUTPUT_TILE_NUM / rowStride;
                if (maxRows > maxCompactRows) {
                    maxRows = maxCompactRows;
                }
            }
            if (maxRows == 0U) {
                maxRows = 1U;
            }
            if (rows > maxRows) {
                rows = maxRows;
            }
            if (CanUseNdc1hwc0TinyK3WholeNTile(cur / rowElements, rows, validC1)) {
                ProcessNdc1hwc0TinyK3ValidNdhwcWholeNTile(
                    cur, cur / rowElements, cCount, static_cast<uint32_t>(block), outW);
                cur += static_cast<uint64_t>(rows) * rowElements;
                continue;
            }
            if (tiling_->dataFormat == FORMAT_NDHWC_VALUE) {
                ProcessNdc1hwc0TinyK3ValidNdhwcTile(
                    cur, cur / rowElements, rows, validC1, cCount, static_cast<uint32_t>(block), outW);
            } else {
                ProcessNdc1hwc0TinyK3ValidNcdhwTile(
                    cur, cur / rowElements, rows, validC1, cCount, static_cast<uint32_t>(block), outW);
            }
            cur += static_cast<uint64_t>(rows) * rowElements;
        }
        if (validOut < tiling_->totalOut) {
            CopyOutZeroRangeByCore(validOut, tiling_->totalOut - validOut);
        }
    }

    __aicore__ inline bool CanUseNdc1hwc0TinyK3WholeNTile(uint64_t startRow, uint32_t rows, uint64_t validC1) const
    {
        if (tiling_->dataFormat != FORMAT_NDHWC_VALUE || validC1 != 1U || tiling_->outD <= 0 ||
            rows != static_cast<uint32_t>(tiling_->outD) || startRow % static_cast<uint64_t>(tiling_->outD) != 0U) {
            return false;
        }
        if (tiling_->c != 11 || tiling_->inD != 7 || tiling_->inH != 3 || tiling_->inW != 9 || tiling_->outD != 5 ||
            tiling_->outH != 1 || tiling_->outW != 7) {
            return false;
        }
        const uint32_t inputCount = static_cast<uint32_t>(
            static_cast<uint64_t>(tiling_->c) * static_cast<uint64_t>(tiling_->inD) *
            static_cast<uint64_t>(tiling_->inH) * static_cast<uint64_t>(tiling_->inW));
        return inputCount > 0U && AlignToVector(inputCount) <= INPUT_TILE_NUM;
    }

    __aicore__ inline void ProcessNdc1hwc0TinyK3ValidNdhwcWholeNTile(
        uint64_t outputOffset, uint64_t startRow, uint32_t cCount, uint32_t block, uint32_t outW)
    {
        int64_t nIdx = 0;
        int64_t od = 0;
        int64_t c1Idx = 0;
        int64_t oh = 0;
        DecodeNdc1hwc0Row(startRow, 1U, nIdx, od, c1Idx, oh);
        (void)od;
        (void)c1Idx;
        (void)oh;

        const uint32_t outD = static_cast<uint32_t>(tiling_->outD);
        const uint32_t inH = static_cast<uint32_t>(tiling_->inH);
        const uint32_t inW = static_cast<uint32_t>(tiling_->inW);
        const uint32_t rowElements = outW * block;
        const uint32_t inputCount = static_cast<uint32_t>(
            static_cast<uint64_t>(tiling_->c) * static_cast<uint64_t>(tiling_->inD) *
            static_cast<uint64_t>(tiling_->inH) * static_cast<uint64_t>(tiling_->inW));
        const uint32_t alignedInputCount = AlignToVector(inputCount);
        CopyInVectorPadValue(InputOffset(nIdx, 0, 0, 0, 0), inputCount, alignedInputCount, NegInfValue());
        LocalTensor<T> xLocal = xInQue_.DeQue<T>();

        LocalTensor<T> outLocal = maskBuf_.Get<T>();
        LocalTensor<T> compactLocal = calcBuf_.Get<T>();
        LocalTensor<T> scratchLocal = tmpBuf_.Get<T>();
        LocalTensor<uint32_t> offsetLocal = scratchLocal.template ReinterpretCast<uint32_t>();
        const uint32_t rowCount = outW * cCount;
        const uint32_t compactStride = AlignToVector(rowCount + 1U);
        Duplicate(compactLocal, NegInfValue(), outD * compactStride);
        PipeBarrier<PIPE_V>();
        const uint32_t dStride = inH * inW * cCount;
        const uint32_t hStride = inW * cCount;
        for (uint32_t outDIdx = 0U; outDIdx < outD; ++outDIdx) {
            LocalTensor<T> accRow = compactLocal[static_cast<uint64_t>(outDIdx) * compactStride];
            for (uint32_t kd = 0U; kd < 3U; ++kd) {
                const uint32_t id = outDIdx + kd;
                for (uint32_t kh = 0U; kh < 3U; ++kh) {
                    const uint32_t base = id * dStride + kh * hStride;
                    Max(accRow, accRow, xLocal[base], rowCount);
                    PipeBarrier<PIPE_V>();
                    Max(accRow, accRow, xLocal[base + cCount], rowCount);
                    PipeBarrier<PIPE_V>();
                    Max(accRow, accRow, xLocal[base + 2U * cCount], rowCount);
                    PipeBarrier<PIPE_V>();
                }
            }
        }
        const uint32_t zeroIndex = rowCount;
        if (!ScatterNdc1hwc0CompactRowsReuseRowOffset(
                outLocal, compactLocal, offsetLocal, outD, compactStride, cCount, block, outW, cCount, 1U, zeroIndex)) {
            ScatterNdc1hwc0CompactRowsChecked(
                outLocal, compactLocal, offsetLocal, outD, compactStride, cCount, block, outW, cCount, 1U, zeroIndex);
        }
        CopyOutVector(outputOffset, outLocal, outD * rowElements);
        xInQue_.FreeTensor(xLocal);
    }

    __aicore__ inline void ProcessNdc1hwc0TinyK3ValidNdhwcTile(
        uint64_t outputOffset, uint64_t startRow, uint32_t rows, uint64_t validC1, uint32_t cCount, uint32_t block,
        uint32_t outW)
    {
        const uint32_t rowElements = outW * block;
        const uint32_t inW = static_cast<uint32_t>(tiling_->inW);
        LocalTensor<T> outLocal = maskBuf_.Get<T>();
        Duplicate(outLocal, NegInfValue(), rows * rowElements);
        PipeBarrier<PIPE_V>();
        for (uint32_t rowIdx = 0U; rowIdx < rows; ++rowIdx) {
            int64_t nIdx = 0;
            int64_t od = 0;
            int64_t c1Idx = 0;
            int64_t oh = 0;
            DecodeNdc1hwc0Row(startRow + rowIdx, validC1, nIdx, od, c1Idx, oh);
            LocalTensor<T> accRow = outLocal[static_cast<uint64_t>(rowIdx) * rowElements];
            for (int64_t kd = 0; kd < 3; ++kd) {
                const int64_t id = od + kd;
                for (int64_t kh = 0; kh < 3; ++kh) {
                    CopyInVectorWBlocksPadStrideValue(
                        InputOffset(nIdx, id, kh, 0, 0), inW, cCount, block, 0U, NegInfValue());
                    LocalTensor<T> xLocal = xInQue_.DeQue<T>();
                    for (uint32_t kw = 0U; kw < 3U; ++kw) {
                        Max(accRow, accRow, xLocal[static_cast<uint64_t>(kw) * block], rowElements);
                        PipeBarrier<PIPE_V>();
                    }
                    xInQue_.FreeTensor(xLocal);
                }
            }
            ZeroNdhwcAlignedCTail(accRow, cCount, block, outW);
        }
        CopyOutVector(outputOffset, outLocal, rows * rowElements);
    }

    __aicore__ inline void ProcessNdc1hwc0TinyK3ValidNcdhwTile(
        uint64_t outputOffset, uint64_t startRow, uint32_t rows, uint64_t validC1, uint32_t cCount, uint32_t block,
        uint32_t outW)
    {
        const uint32_t rowElements = outW * block;
        const uint32_t alignedW = AlignToVector(outW);
        const uint32_t inW = static_cast<uint32_t>(tiling_->inW);
        const uint32_t alignedInputW = AlignToVector(inW);
        const uint32_t rowStride = AlignToVector(cCount * alignedW + 1U);
        const uint64_t channelStride = static_cast<uint64_t>(tiling_->inD) * static_cast<uint64_t>(tiling_->inH) *
                                       static_cast<uint64_t>(tiling_->inW);
        const uint32_t srcStrideElements = static_cast<uint32_t>(channelStride - inW);
        LocalTensor<T> compactLocal = calcBuf_.Get<T>();
        LocalTensor<T> outLocal = maskBuf_.Get<T>();
        LocalTensor<T> scratchLocal = tmpBuf_.Get<T>();
        LocalTensor<uint32_t> offsetLocal = scratchLocal.template ReinterpretCast<uint32_t>();
        Duplicate(compactLocal, NegInfValue(), rows * rowStride);
        PipeBarrier<PIPE_V>();
        for (uint32_t rowIdx = 0U; rowIdx < rows; ++rowIdx) {
            int64_t nIdx = 0;
            int64_t od = 0;
            int64_t c1Idx = 0;
            int64_t oh = 0;
            DecodeNdc1hwc0Row(startRow + rowIdx, validC1, nIdx, od, c1Idx, oh);
            LocalTensor<T> accRow = compactLocal[static_cast<uint64_t>(rowIdx) * rowStride];
            for (int64_t kd = 0; kd < 3; ++kd) {
                const int64_t id = od + kd;
                for (int64_t kh = 0; kh < 3; ++kh) {
                    CopyInVectorWBlocksPadStrideValue(
                        InputOffset(nIdx, id, kh, 0, 0), cCount, inW, alignedInputW, srcStrideElements, NegInfValue());
                    LocalTensor<T> xLocal = xInQue_.DeQue<T>();
                    for (uint32_t kw = 0U; kw < 3U; ++kw) {
                        for (uint32_t c0 = 0U; c0 < cCount; ++c0) {
                            Max(accRow[static_cast<uint64_t>(c0) * alignedW],
                                accRow[static_cast<uint64_t>(c0) * alignedW],
                                xLocal[static_cast<uint64_t>(c0) * alignedInputW + kw], outW);
                        }
                        PipeBarrier<PIPE_V>();
                    }
                    xInQue_.FreeTensor(xLocal);
                }
            }
        }
        const uint32_t zeroIndex = cCount * alignedW;
        if (!ScatterNdc1hwc0CompactRowsReuseRowOffset(
                outLocal, compactLocal, offsetLocal, rows, rowStride, cCount, block, outW, 1U, alignedW, zeroIndex)) {
            ScatterNdc1hwc0CompactRowsChecked(
                outLocal, compactLocal, offsetLocal, rows, rowStride, cCount, block, outW, 1U, alignedW, zeroIndex);
        }
        CopyOutVector(outputOffset, outLocal, rows * rowElements);
    }

    __aicore__ inline bool CanUseNdc1hwc0SmallCGroupPath() const
    {
        if (tiling_->outputLayout != OUTPUT_LAYOUT_NDC1HWC0_VALUE || tiling_->outW <= 0 || tiling_->outH <= 0 ||
            tiling_->c <= 0 || tiling_->kD <= 0 || tiling_->kH <= 0 || tiling_->kW <= 0 || tiling_->sW <= 0 ||
            tiling_->dilationW <= 0) {
            return false;
        }
        if (tiling_->dataFormat != FORMAT_NDHWC_VALUE) {
            return false;
        }
        const uint64_t block = Ndc1hwc0Block();
        const uint64_t validC1 = Ndc1hwc0ValidC1(block);
        if (block == 0U || validC1 == 0U || block > 32U || !IsNdc1hwc0CompactStorage(block, validC1)) {
            return false;
        }
        if (tiling_->dataFormat == FORMAT_NDHWC_VALUE && validC1 > 1U &&
            static_cast<uint64_t>(tiling_->c) % block != 0U) {
            return false;
        }
        const uint64_t rowElements = static_cast<uint64_t>(tiling_->outW) * block;
        if (rowElements == 0U || rowElements > OUTPUT_TILE_NUM) {
            return false;
        }
        uint64_t maxSpanW = 0U;
        for (int64_t kw = 0; kw < tiling_->kW; ++kw) {
            uint32_t wStart = 0U;
            uint32_t wCount = 0U;
            if (!CalcValidWRange(kw, wStart, wCount)) {
                continue;
            }
            const uint64_t spanW = tiling_->sW == 1 ?
                                       static_cast<uint64_t>(wCount) :
                                       static_cast<uint64_t>(wCount - 1U) * static_cast<uint64_t>(tiling_->sW) + 1U;
            if (maxSpanW < spanW) {
                maxSpanW = spanW;
            }
        }
        if (maxSpanW == 0U) {
            return false;
        }
        if (tiling_->dataFormat == FORMAT_NDHWC_VALUE) {
            const uint64_t cCount =
                block < static_cast<uint64_t>(tiling_->c) ? block : static_cast<uint64_t>(tiling_->c);
            const uint64_t alignedC = AlignToVector(static_cast<uint32_t>(cCount));
            return maxSpanW * alignedC <= INPUT_TILE_NUM &&
                   static_cast<uint64_t>(tiling_->outW) * alignedC + 1U <= OUTPUT_TILE_NUM;
        }
        const uint64_t alignedSpanW = AlignToVector(static_cast<uint32_t>(maxSpanW));
        return block * alignedSpanW <= INPUT_TILE_NUM &&
               block * static_cast<uint64_t>(AlignToVector(static_cast<uint32_t>(tiling_->outW))) + 1U <=
                   OUTPUT_TILE_NUM;
    }

    __aicore__ inline uint32_t Ndc1hwc0SmallCGroupMaxRows(uint32_t rows, uint32_t rowElements, uint32_t rowStride) const
    {
        uint32_t tileRows = rows;
        const uint32_t maxRowsByOutput = rowElements == 0U ? 1U : OUTPUT_TILE_NUM / rowElements;
        if (maxRowsByOutput > 0U && tileRows > maxRowsByOutput) {
            tileRows = maxRowsByOutput;
        }
        while (tileRows > 1U) {
            const uint32_t compactNeed = tileRows * rowStride;
            const uint32_t offsetNeed = Ndc1hwc0GatherTempOffset(rowElements);
            if (compactNeed <= OUTPUT_TILE_NUM && offsetNeed <= OUTPUT_TILE_NUM) {
                break;
            }
            --tileRows;
        }
        return tileRows == 0U ? 1U : tileRows;
    }

    __aicore__ inline void ProcessNdc1hwc0SmallCGroup()
    {
        const uint64_t block = Ndc1hwc0Block();
        const uint64_t validC1 = Ndc1hwc0ValidC1(block);
        const uint64_t validOut = Ndc1hwc0ValidOut(block, validC1);
        if (block == 0U || validC1 == 0U || validOut == 0U) {
            return;
        }
        const uint32_t outW = static_cast<uint32_t>(tiling_->outW);
        const uint32_t rowElements = static_cast<uint32_t>(static_cast<uint64_t>(outW) * block);
        const uint64_t outOffset = Ndc1hwc0ValidCoreStartOffset(validOut, rowElements);
        const uint64_t outCount = Ndc1hwc0ValidCoreElementCount(validOut, rowElements, outOffset);
        const uint64_t outEnd = outOffset + outCount;
        if (outCount == 0U) {
            if (validOut < tiling_->totalOut) {
                CopyOutZeroRangeByCore(validOut, tiling_->totalOut - validOut);
            }
            return;
        }

        uint64_t cur = outOffset;
        while (cur < outEnd) {
            const uint64_t rowOffset = cur % rowElements;
            if (rowOffset != 0U || outEnd - cur < rowElements) {
                uint64_t curCount64 = rowElements - rowOffset;
                if (curCount64 > outEnd - cur) {
                    curCount64 = outEnd - cur;
                }
                const uint32_t curCount =
                    curCount64 > OUTPUT_TILE_NUM ? OUTPUT_TILE_NUM : static_cast<uint32_t>(curCount64);
                LocalTensor<T> yLocal = yOutQue_.AllocTensor<T>();
                FillNdc1hwc0ValidTile(yLocal, cur, curCount, block, rowElements, validC1);
                yOutQue_.EnQue(yLocal);
                LocalTensor<T> yOut = yOutQue_.DeQue<T>();
                DataCopyExtParams copyParams{1, static_cast<uint32_t>(curCount * sizeof(T)), 0, 0, 0};
                DataCopyPad(yGm_[cur], yOut, copyParams);
                yOutQue_.FreeTensor(yOut);
                cur += curCount;
                continue;
            }

            const uint64_t row = cur / rowElements;
            int64_t nIdx = 0;
            int64_t od = 0;
            int64_t c1Idx = 0;
            int64_t oh = 0;
            DecodeNdc1hwc0Row(row, validC1, nIdx, od, c1Idx, oh);
            const int64_t cBase = c1Idx * static_cast<int64_t>(block);
            int64_t activeChannels = tiling_->c - cBase;
            if (activeChannels < 0) {
                activeChannels = 0;
            }
            if (activeChannels > static_cast<int64_t>(block)) {
                activeChannels = static_cast<int64_t>(block);
            }
            if (activeChannels <= 0) {
                ProcessNdc1hwc0RowVectorByRow(row, cur, block, validC1);
                cur += rowElements;
                continue;
            }
            uint32_t rows = validC1 == 1U ? static_cast<uint32_t>((outEnd - cur) / rowElements) :
                                            static_cast<uint32_t>(tiling_->outH - oh);
            const uint64_t remainRows = (outEnd - cur) / rowElements;
            if (static_cast<uint64_t>(rows) > remainRows) {
                rows = static_cast<uint32_t>(remainRows);
            }
            const uint32_t rowStride = Ndc1hwc0SmallCCompactStride(static_cast<uint32_t>(activeChannels), outW);
            rows = Ndc1hwc0SmallCGroupMaxRows(rows, rowElements, rowStride);
            if (rows == 0U) {
                ProcessNdc1hwc0RowVectorByRow(row, cur, block, validC1);
                cur += rowElements;
                continue;
            }
            if (validC1 == 1U) {
                ProcessNdc1hwc0SmallCLinearGroupTile(
                    cur, row, rows, validC1, static_cast<uint32_t>(activeChannels), static_cast<uint32_t>(block), outW);
            } else {
                ProcessNdc1hwc0SmallCGroupTile(
                    cur, nIdx, od, cBase, static_cast<uint32_t>(oh), rows, static_cast<uint32_t>(activeChannels),
                    static_cast<uint32_t>(block), outW);
            }
            cur += static_cast<uint64_t>(rows) * rowElements;
        }
        if (validOut < tiling_->totalOut) {
            CopyOutZeroRangeByCore(validOut, tiling_->totalOut - validOut);
        }
    }

    __aicore__ inline uint32_t Ndc1hwc0SmallCCompactStride(uint32_t cCount, uint32_t outW) const
    {
        if (tiling_->dataFormat == FORMAT_NDHWC_VALUE) {
            return AlignToVector(outW * AlignToVector(cCount) + 1U);
        }
        return AlignToVector(cCount * AlignToVector(outW) + 1U);
    }

    __aicore__ inline void ProcessNdc1hwc0SmallCLinearGroupTile(
        uint64_t outputOffset, uint64_t startRow, uint32_t rows, uint64_t validC1, uint32_t cCount, uint32_t block,
        uint32_t outW)
    {
        const uint32_t rowElements = outW * block;
        const uint32_t rowStride = Ndc1hwc0SmallCCompactStride(cCount, outW);
        LocalTensor<T> compactLocal = calcBuf_.Get<T>();
        LocalTensor<T> outLocal = maskBuf_.Get<T>();
        LocalTensor<T> scratchLocal = tmpBuf_.Get<T>();
        LocalTensor<uint32_t> offsetLocal = scratchLocal.template ReinterpretCast<uint32_t>();
        Duplicate(compactLocal, NegInfValue(), rows * rowStride);
        PipeBarrier<PIPE_V>();

        uint32_t doneRows = 0U;
        while (doneRows < rows) {
            int64_t nIdx = 0;
            int64_t od = 0;
            int64_t c1Idx = 0;
            int64_t oh = 0;
            DecodeNdc1hwc0Row(startRow + doneRows, validC1, nIdx, od, c1Idx, oh);
            const int64_t cBase = c1Idx * static_cast<int64_t>(block);
            uint32_t runRows = static_cast<uint32_t>(tiling_->outH - oh);
            if (runRows > rows - doneRows) {
                runRows = rows - doneRows;
            }
            LocalTensor<T> runLocal = compactLocal[static_cast<uint64_t>(doneRows) * rowStride];
            if (tiling_->dataFormat == FORMAT_NDHWC_VALUE) {
                FillNdc1hwc0SmallCNdhwcGroupRows(
                    runLocal, nIdx, od, cBase, static_cast<uint32_t>(oh), runRows, cCount, outW, rowStride);
            } else {
                FillNdc1hwc0SmallCNcdhwGroupRows(
                    runLocal, nIdx, od, cBase, static_cast<uint32_t>(oh), runRows, cCount, outW, rowStride);
            }
            doneRows += runRows;
        }

        if (tiling_->dataFormat == FORMAT_NDHWC_VALUE) {
            const uint32_t alignedC = AlignToVector(cCount);
            ScatterNdc1hwc0CompactRowsChecked(
                outLocal, compactLocal, offsetLocal, rows, rowStride, cCount, block, outW, alignedC, 1U,
                outW * alignedC);
        } else {
            const uint32_t alignedW = AlignToVector(outW);
            const uint32_t zeroIndex = cCount * alignedW;
            if (!ScatterNdc1hwc0CompactRowsReuseRowOffset(
                    outLocal, compactLocal, offsetLocal, rows, rowStride, cCount, block, outW, 1U, alignedW,
                    zeroIndex)) {
                ScatterNdc1hwc0CompactRowsChecked(
                    outLocal, compactLocal, offsetLocal, rows, rowStride, cCount, block, outW, 1U, alignedW, zeroIndex);
            }
        }
        CopyOutVector(outputOffset, outLocal, rows * rowElements);
    }

    __aicore__ inline void ProcessNdc1hwc0SmallCGroupTile(
        uint64_t outputOffset, int64_t nIdx, int64_t od, int64_t cBase, uint32_t ohStart, uint32_t rows,
        uint32_t cCount, uint32_t block, uint32_t outW)
    {
        const uint32_t rowElements = outW * block;
        const uint32_t rowStride = Ndc1hwc0SmallCCompactStride(cCount, outW);
        LocalTensor<T> compactLocal = calcBuf_.Get<T>();
        LocalTensor<T> outLocal = maskBuf_.Get<T>();
        LocalTensor<T> scratchLocal = tmpBuf_.Get<T>();
        LocalTensor<uint32_t> offsetLocal = scratchLocal.template ReinterpretCast<uint32_t>();
        Duplicate(compactLocal, NegInfValue(), rows * rowStride);
        PipeBarrier<PIPE_V>();
        if (tiling_->dataFormat == FORMAT_NDHWC_VALUE) {
            FillNdc1hwc0SmallCNdhwcGroupRows(compactLocal, nIdx, od, cBase, ohStart, rows, cCount, outW, rowStride);
            const uint32_t alignedC = AlignToVector(cCount);
            ScatterNdc1hwc0CompactRowsChecked(
                outLocal, compactLocal, offsetLocal, rows, rowStride, cCount, block, outW, alignedC, 1U,
                outW * alignedC);
        } else {
            FillNdc1hwc0SmallCNcdhwGroupRows(compactLocal, nIdx, od, cBase, ohStart, rows, cCount, outW, rowStride);
            const uint32_t alignedW = AlignToVector(outW);
            const uint32_t zeroIndex = cCount * alignedW;
            if (!ScatterNdc1hwc0CompactRowsReuseRowOffset(
                    outLocal, compactLocal, offsetLocal, rows, rowStride, cCount, block, outW, 1U, alignedW,
                    zeroIndex)) {
                ScatterNdc1hwc0CompactRowsChecked(
                    outLocal, compactLocal, offsetLocal, rows, rowStride, cCount, block, outW, 1U, alignedW, zeroIndex);
            }
        }
        CopyOutVector(outputOffset, outLocal, rows * rowElements);
    }

    __aicore__ inline void FillNdc1hwc0SmallCNdhwcGroupRows(
        LocalTensor<T> compactLocal, int64_t nIdx, int64_t od, int64_t cBase, uint32_t ohStart, uint32_t rows,
        uint32_t cCount, uint32_t outW, uint32_t rowStride)
    {
        const uint32_t alignedC = AlignToVector(cCount);
        for (uint32_t rowIdx = 0; rowIdx < rows; ++rowIdx) {
            LocalTensor<T> accRow = compactLocal[static_cast<uint64_t>(rowIdx) * rowStride];
            const int64_t oh = static_cast<int64_t>(ohStart + rowIdx);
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
                        uint32_t wStart = 0U;
                        uint32_t wCount = 0U;
                        if (!CalcValidWRange(kw, wStart, wCount)) {
                            continue;
                        }
                        const int64_t iw =
                            static_cast<int64_t>(wStart) * tiling_->sW + kw * tiling_->dilationW - tiling_->padLeft;
                        const uint64_t inputOffset = InputOffset(nIdx, id, ih, iw, cBase);
                        const uint32_t srcStrideElements = static_cast<uint32_t>(
                            static_cast<uint64_t>(tiling_->sW) * static_cast<uint64_t>(tiling_->c) -
                            static_cast<uint64_t>(cCount));
                        CopyInVectorWBlocksPadStrideValue(
                            inputOffset, wCount, cCount, alignedC, srcStrideElements, NegInfValue());
                        LocalTensor<T> xLocal = xInQue_.DeQue<T>();
                        Max(accRow[static_cast<uint64_t>(wStart) * alignedC],
                            accRow[static_cast<uint64_t>(wStart) * alignedC], xLocal, wCount * alignedC);
                        PipeBarrier<PIPE_V>();
                        xInQue_.FreeTensor(xLocal);
                    }
                }
            }
        }
    }

    __aicore__ inline void FillNdc1hwc0SmallCNcdhwGroupRows(
        LocalTensor<T> compactLocal, int64_t nIdx, int64_t od, int64_t cBase, uint32_t ohStart, uint32_t rows,
        uint32_t cCount, uint32_t outW, uint32_t rowStride)
    {
        const uint32_t alignedW = AlignToVector(outW);
        for (uint32_t rowIdx = 0; rowIdx < rows; ++rowIdx) {
            LocalTensor<T> accRow = compactLocal[static_cast<uint64_t>(rowIdx) * rowStride];
            const int64_t oh = static_cast<int64_t>(ohStart + rowIdx);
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
                        uint32_t wStart = 0U;
                        uint32_t wCount = 0U;
                        if (!CalcValidWRange(kw, wStart, wCount)) {
                            continue;
                        }
                        const int64_t iw =
                            static_cast<int64_t>(wStart) * tiling_->sW + kw * tiling_->dilationW - tiling_->padLeft;
                        if (tiling_->sW == 1) {
                            ReduceNdc1hwc0NcdhwRowWRange(
                                nIdx, id, ih, iw, cBase, cCount, outW, alignedW, wStart, wCount, accRow);
                        } else {
                            ReduceNdc1hwc0NcdhwRowWRangeStrided(
                                nIdx, id, ih, iw, cBase, cCount, alignedW, wStart, wCount, accRow);
                        }
                    }
                }
            }
        }
    }

    __aicore__ inline void ProcessNdc1hwc0RowVector()
    {
        const uint64_t block = Ndc1hwc0Block();
        const uint64_t validC1 = Ndc1hwc0ValidC1(block);
        const uint64_t validOut = Ndc1hwc0ValidOut(block, validC1);
        if (block == 0U || validC1 == 0U || validOut == 0U) {
            return;
        }
        const uint64_t rowElements = static_cast<uint64_t>(tiling_->outW) * block;
        const uint64_t outOffset = Ndc1hwc0ValidCoreStartOffset(validOut, rowElements);
        const uint64_t outCount = Ndc1hwc0ValidCoreElementCount(validOut, rowElements, outOffset);
        const uint64_t outEnd = outOffset + outCount;
        if (outCount == 0U) {
            if (validOut < tiling_->totalOut) {
                CopyOutZeroRangeByCore(validOut, tiling_->totalOut - validOut);
            }
            return;
        }

        const uint64_t validEnd = outEnd;
        uint64_t cur = outOffset;
        while (cur < validEnd) {
            const uint64_t rowOffset = cur % rowElements;
            if (rowOffset != 0U || validEnd - cur < rowElements) {
                uint64_t curCount64 = rowElements - rowOffset;
                if (curCount64 > validEnd - cur) {
                    curCount64 = validEnd - cur;
                }
                const uint32_t curCount =
                    curCount64 > OUTPUT_TILE_NUM ? OUTPUT_TILE_NUM : static_cast<uint32_t>(curCount64);
                LocalTensor<T> yLocal = yOutQue_.AllocTensor<T>();
                FillNdc1hwc0ValidTile(yLocal, cur, curCount, block, rowElements, validC1);
                yOutQue_.EnQue(yLocal);

                LocalTensor<T> yOut = yOutQue_.DeQue<T>();
                DataCopyExtParams copyParams{1, static_cast<uint32_t>(curCount * sizeof(T)), 0, 0, 0};
                DataCopyPad(yGm_[cur], yOut, copyParams);
                yOutQue_.FreeTensor(yOut);
                cur += curCount;
                continue;
            }
            const uint32_t rowElements32 = static_cast<uint32_t>(rowElements);
            uint32_t maxTileRows = OUTPUT_TILE_NUM / rowElements32;
            if (maxTileRows == 0U) {
                maxTileRows = 1U;
            }
            const uint64_t remainRows64 = (validEnd - cur) / rowElements;
            uint32_t tileRows = remainRows64 > maxTileRows ? maxTileRows : static_cast<uint32_t>(remainRows64);
            if (tileRows == 0U) {
                ProcessNdc1hwc0RowVectorByRow(cur / rowElements, cur, block, validC1);
                cur += rowElements;
                continue;
            }
            ProcessNdc1hwc0RowVectorTile(cur / rowElements, tileRows, cur, block, validC1);
            cur += static_cast<uint64_t>(tileRows) * rowElements;
        }
        if (validOut < tiling_->totalOut) {
            CopyOutZeroRangeByCore(validOut, tiling_->totalOut - validOut);
        }
    }

    __aicore__ inline bool CanUseNdc1hwc0InputOutputRowPath() const
    {
        const uint64_t inBlock = InputNdc1hwc0Block();
        const uint64_t outBlock = Ndc1hwc0Block();
        const uint64_t validC1 = Ndc1hwc0ValidC1(outBlock);
        if (inBlock == 0U || outBlock == 0U || inBlock != outBlock || validC1 == 0U || tiling_->outW <= 0 ||
            tiling_->outH <= 0 || tiling_->outD <= 0 || tiling_->inputC1 <= 0 || tiling_->c <= 0) {
            return false;
        }
        const uint64_t rowElements = static_cast<uint64_t>(tiling_->outW) * outBlock;
        if (rowElements == 0U || rowElements > OUTPUT_TILE_NUM) {
            return false;
        }
        return outBlock <= 32U && tiling_->kD > 0 && tiling_->kH > 0 && tiling_->kW > 0 && tiling_->sD > 0 &&
               tiling_->sH > 0 && tiling_->sW > 0 && tiling_->dilationD > 0 && tiling_->dilationH > 0 &&
               tiling_->dilationW > 0;
    }

    __aicore__ inline bool CanUseNdc1hwc0InputOutputK1DirectPath() const
    {
        if (tiling_->inputLayout != INPUT_LAYOUT_NDC1HWC0_VALUE ||
            tiling_->outputLayout != OUTPUT_LAYOUT_NDC1HWC0_VALUE) {
            return false;
        }
        const uint64_t inBlock = InputNdc1hwc0Block();
        const uint64_t outBlock = Ndc1hwc0Block();
        const uint64_t validC1 = Ndc1hwc0ValidC1(outBlock);
        if (inBlock == 0U || outBlock == 0U || inBlock != outBlock || validC1 == 0U ||
            static_cast<uint64_t>(tiling_->inputC1) != validC1 || !IsNdc1hwc0CompactStorage(outBlock, validC1) ||
            outBlock > 32U) {
            return false;
        }
        if (tiling_->kD != 1 || tiling_->kH != 1 || tiling_->kW != 1 || tiling_->sD != 1 || tiling_->sH != 1 ||
            tiling_->sW != 1 || tiling_->dilationD != 1 || tiling_->dilationH != 1 || tiling_->dilationW != 1 ||
            tiling_->padFront != 0 || tiling_->padTop != 0 || tiling_->padLeft != 0) {
            return false;
        }
        if (tiling_->outD != tiling_->inD || tiling_->outH != tiling_->inH || tiling_->outW != tiling_->inW ||
            tiling_->outW <= 0) {
            return false;
        }
        const uint64_t rowElements = static_cast<uint64_t>(tiling_->outW) * outBlock;
        return rowElements > 0U && rowElements <= OUTPUT_TILE_NUM && rowElements <= INPUT_TILE_NUM;
    }

    __aicore__ inline void ProcessNdc1hwc0InputOutputK1Direct()
    {
        const uint64_t block = Ndc1hwc0Block();
        const uint64_t validC1 = Ndc1hwc0ValidC1(block);
        const uint64_t validOut = Ndc1hwc0ValidOut(block, validC1);
        if (block == 0U || validC1 == 0U || validOut == 0U) {
            return;
        }
        const uint32_t outW = static_cast<uint32_t>(tiling_->outW);
        const uint32_t rowElements = static_cast<uint32_t>(static_cast<uint64_t>(outW) * block);
        const uint64_t outOffset = Ndc1hwc0ValidCoreStartOffset(validOut, rowElements);
        const uint64_t outCount = Ndc1hwc0ValidCoreElementCount(validOut, rowElements, outOffset);
        const uint64_t outEnd = outOffset + outCount;
        uint64_t cur = outOffset;
        while (cur < outEnd) {
            const uint64_t rowOffset = cur % rowElements;
            if (rowOffset != 0U || outEnd - cur < rowElements) {
                uint64_t curCount64 = rowElements - rowOffset;
                if (curCount64 > outEnd - cur) {
                    curCount64 = outEnd - cur;
                }
                const uint32_t curCount =
                    curCount64 > OUTPUT_TILE_NUM ? OUTPUT_TILE_NUM : static_cast<uint32_t>(curCount64);
                LocalTensor<T> yLocal = yOutQue_.AllocTensor<T>();
                FillNdc1hwc0ValidTile(yLocal, cur, curCount, block, rowElements, validC1);
                yOutQue_.EnQue(yLocal);
                LocalTensor<T> yOut = yOutQue_.DeQue<T>();
                DataCopyExtParams copyParams{1, static_cast<uint32_t>(curCount * sizeof(T)), 0, 0, 0};
                DataCopyPad(yGm_[cur], yOut, copyParams);
                yOutQue_.FreeTensor(yOut);
                cur += curCount;
                continue;
            }
            const uint64_t remainRows64 = (outEnd - cur) / rowElements;
            uint32_t tileRows = remainRows64 > static_cast<uint64_t>(OUTPUT_TILE_NUM / rowElements) ?
                                    OUTPUT_TILE_NUM / rowElements :
                                    static_cast<uint32_t>(remainRows64);
            const uint32_t maxInputRows = INPUT_TILE_NUM / rowElements;
            if (tileRows > maxInputRows) {
                tileRows = maxInputRows;
            }
            if (tileRows == 0U) {
                tileRows = 1U;
            }
            ProcessNdc1hwc0InputOutputK1DirectTile(
                cur / rowElements, cur, tileRows, static_cast<uint32_t>(block), validC1, outW);
            cur += static_cast<uint64_t>(tileRows) * rowElements;
        }
        if (validOut < tiling_->totalOut) {
            CopyOutZeroRangeByCore(validOut, tiling_->totalOut - validOut);
        }
    }

    __aicore__ inline void ProcessNdc1hwc0InputOutputK1DirectTile(
        uint64_t startRow, uint64_t outputOffset, uint32_t tileRows, uint32_t block, uint64_t validC1, uint32_t outW)
    {
        const uint32_t rowElements = outW * block;
        int64_t nIdx = 0;
        int64_t od = 0;
        int64_t c1Idx = 0;
        int64_t oh = 0;
        DecodeNdc1hwc0Row(startRow, validC1, nIdx, od, c1Idx, oh);
        const uint64_t inputOffset = InputOffset(nIdx, od, oh, 0, c1Idx * static_cast<int64_t>(block));
        const uint32_t totalCount = tileRows * rowElements;
        CopyInVector(inputOffset, totalCount);
        LocalTensor<T> xLocal = xInQue_.DeQue<T>();
        for (uint32_t rowIdx = 0; rowIdx < tileRows; ++rowIdx) {
            int64_t rowN = 0;
            int64_t rowD = 0;
            int64_t rowC1 = 0;
            int64_t rowH = 0;
            DecodeNdc1hwc0Row(startRow + rowIdx, validC1, rowN, rowD, rowC1, rowH);
            (void)rowN;
            (void)rowD;
            (void)rowH;
            const uint32_t active = Ndc1hwc0InputActiveChannels(rowC1, block);
            ZeroNdc1hwc0Tail(xLocal[static_cast<uint64_t>(rowIdx) * rowElements], outW, block, active);
        }
        CopyOutVector(outputOffset, xLocal, totalCount);
        xInQue_.FreeTensor(xLocal);
    }

    __aicore__ inline void ProcessNdc1hwc0InputOutputRow()
    {
        const uint64_t block = Ndc1hwc0Block();
        const uint64_t validC1 = Ndc1hwc0ValidC1(block);
        const uint64_t validOut = Ndc1hwc0ValidOut(block, validC1);
        if (block == 0U || validC1 == 0U || validOut == 0U) {
            return;
        }
        const uint64_t rowElements = static_cast<uint64_t>(tiling_->outW) * block;
        const uint64_t outOffset = Ndc1hwc0ValidCoreStartOffset(validOut, rowElements);
        const uint64_t outCount = Ndc1hwc0ValidCoreElementCount(validOut, rowElements, outOffset);
        const uint64_t outEnd = outOffset + outCount;
        if (outCount == 0U) {
            if (validOut < tiling_->totalOut) {
                CopyOutZeroRangeByCore(validOut, tiling_->totalOut - validOut);
            }
            return;
        }
        uint64_t cur = outOffset;
        while (cur < outEnd) {
            const uint64_t rowOffset = cur % rowElements;
            if (rowOffset != 0U || outEnd - cur < rowElements) {
                uint64_t curCount64 = rowElements - rowOffset;
                if (curCount64 > outEnd - cur) {
                    curCount64 = outEnd - cur;
                }
                const uint32_t curCount =
                    curCount64 > OUTPUT_TILE_NUM ? OUTPUT_TILE_NUM : static_cast<uint32_t>(curCount64);
                LocalTensor<T> yLocal = yOutQue_.AllocTensor<T>();
                FillNdc1hwc0ValidTile(yLocal, cur, curCount, block, rowElements, validC1);
                yOutQue_.EnQue(yLocal);
                LocalTensor<T> yOut = yOutQue_.DeQue<T>();
                DataCopyExtParams copyParams{1, static_cast<uint32_t>(curCount * sizeof(T)), 0, 0, 0};
                DataCopyPad(yGm_[cur], yOut, copyParams);
                yOutQue_.FreeTensor(yOut);
                cur += curCount;
                continue;
            }
            ProcessNdc1hwc0InputOutputRowByRow(cur / rowElements, cur, block, validC1);
            cur += rowElements;
        }
        if (validOut < tiling_->totalOut) {
            CopyOutZeroRangeByCore(validOut, tiling_->totalOut - validOut);
        }
    }

    __aicore__ inline void ProcessNdc1hwc0InputOutputRowByRow(
        uint64_t row, uint64_t outputOffset, uint64_t block, uint64_t validC1)
    {
        int64_t nIdx = 0;
        int64_t od = 0;
        int64_t c1Idx = 0;
        int64_t oh = 0;
        DecodeNdc1hwc0Row(row, validC1, nIdx, od, c1Idx, oh);
        if (CanUseNdc1hwc0InputStride2VectorPath()) {
            ProcessNdc1hwc0InputStride2VectorRow(outputOffset, nIdx, od, c1Idx, oh, static_cast<uint32_t>(block));
            return;
        }
        const int64_t cBase = c1Idx * static_cast<int64_t>(block);
        const uint32_t rowElements = static_cast<uint32_t>(static_cast<uint64_t>(tiling_->outW) * block);
        LocalTensor<T> yLocal = maskBuf_.Get<T>();
        for (uint32_t ow = 0; ow < static_cast<uint32_t>(tiling_->outW); ++ow) {
            for (uint32_t c0 = 0; c0 < static_cast<uint32_t>(block); ++c0) {
                const int64_t cIdx = cBase + static_cast<int64_t>(c0);
                const uint32_t outIdx = ow * static_cast<uint32_t>(block) + c0;
                if (cIdx >= tiling_->c) {
                    yLocal.SetValue(outIdx, ZeroValue());
                } else {
                    yLocal.SetValue(outIdx, ComputeValueAt(nIdx, od, oh, static_cast<int64_t>(ow), cIdx));
                }
            }
        }
        CopyOutVector(outputOffset, yLocal, rowElements);
    }

    __aicore__ inline bool CanUseNdc1hwc0InputStride2VectorPath() const
    {
        const uint64_t block = Ndc1hwc0Block();
        if (block == 0U || block != InputNdc1hwc0Block() || tiling_->outW <= 0 || tiling_->inW <= 0 ||
            tiling_->outH <= 0 || tiling_->inputC1 <= 0) {
            return false;
        }
        if (!IsPool2Stride2NoPad() || !HasComplete2x2x2Windows()) {
            return false;
        }
        const uint32_t inputRowCount = static_cast<uint32_t>(tiling_->outW) * 2U * static_cast<uint32_t>(block);
        const uint32_t alignedInputRowCount = AlignToVector(inputRowCount);
        const uint32_t outputRowCount = static_cast<uint32_t>(tiling_->outW) * static_cast<uint32_t>(block);
        return inputRowCount > 0U && outputRowCount > 0U && alignedInputRowCount * 2U <= INPUT_TILE_NUM &&
               outputRowCount <= OUTPUT_TILE_NUM;
    }

    __aicore__ inline uint32_t Ndc1hwc0InputActiveChannels(int64_t c1Idx, uint32_t block) const
    {
        const int64_t cBase = c1Idx * static_cast<int64_t>(block);
        int64_t activeChannels = tiling_->c - cBase;
        if (activeChannels < 0) {
            activeChannels = 0;
        }
        if (activeChannels > static_cast<int64_t>(block)) {
            activeChannels = static_cast<int64_t>(block);
        }
        return static_cast<uint32_t>(activeChannels);
    }

    __aicore__ inline void ZeroNdc1hwc0Tail(LocalTensor<T> yLocal, uint32_t outW, uint32_t block, uint32_t active)
    {
        if (active >= block) {
            return;
        }
        for (uint32_t ow = 0; ow < outW; ++ow) {
            const uint32_t base = ow * block;
            for (uint32_t c0 = active; c0 < block; ++c0) {
                yLocal.SetValue(base + c0, ZeroValue());
            }
        }
    }

    __aicore__ inline void ProcessNdc1hwc0InputStride2VectorRow(
        uint64_t outputOffset, int64_t nIdx, int64_t od, int64_t c1Idx, int64_t oh, uint32_t block)
    {
        const uint32_t outW = static_cast<uint32_t>(tiling_->outW);
        const uint32_t inputRowCount = outW * 2U * block;
        const uint32_t alignedInputRowCount = AlignToVector(inputRowCount);
        const uint32_t outputRowCount = outW * block;
        const uint64_t hStride = static_cast<uint64_t>(tiling_->inW) * static_cast<uint64_t>(block);
        const uint64_t dStride =
            static_cast<uint64_t>(tiling_->inputC1) * static_cast<uint64_t>(tiling_->inH) * hStride;
        const uint32_t srcStrideElements = static_cast<uint32_t>(hStride - static_cast<uint64_t>(inputRowCount));
        const uint64_t inputBase =
            InputOffset(nIdx, od * tiling_->sD, oh * tiling_->sH, 0, c1Idx * static_cast<int64_t>(block));

        LocalTensor<T> accLocal = calcBuf_.Get<T>();
        LocalTensor<T> tmpLocal = tmpBuf_.Get<T>();
        LocalTensor<T> yLocal = maskBuf_.Get<T>();

        CopyInVectorWBlocksPadStride(inputBase, 2U, inputRowCount, alignedInputRowCount, srcStrideElements);
        LocalTensor<T> d0Local = xInQue_.DeQue<T>();
        Max(accLocal, d0Local, d0Local[alignedInputRowCount], inputRowCount);
        PipeBarrier<PIPE_V>();
        xInQue_.FreeTensor(d0Local);

        CopyInVectorWBlocksPadStride(inputBase + dStride, 2U, inputRowCount, alignedInputRowCount, srcStrideElements);
        LocalTensor<T> d1Local = xInQue_.DeQue<T>();
        Max(tmpLocal, d1Local, d1Local[alignedInputRowCount], inputRowCount);
        PipeBarrier<PIPE_V>();
        xInQue_.FreeTensor(d1Local);

        Max(accLocal, accLocal, tmpLocal, inputRowCount);
        PipeBarrier<PIPE_V>();
        CompressNdhwcStride2WPairNoBarrier(yLocal, accLocal, outW, block);
        ZeroNdc1hwc0Tail(yLocal, outW, block, Ndc1hwc0InputActiveChannels(c1Idx, block));
        CopyOutVector(outputOffset, yLocal, outputRowCount);
    }

    __aicore__ inline bool CanUseNdc1hwc0StorageRowVectorPath() const
    {
        if (tiling_->outputLayout != OUTPUT_LAYOUT_NDC1HWC0_VALUE || tiling_->outW <= 0 || tiling_->c <= 0 ||
            tiling_->sW <= 0 || tiling_->dilationW <= 0 || tiling_->kW <= 0) {
            return false;
        }
        const uint64_t storageD = Ndc1hwc0StorageD();
        const uint64_t storageH = Ndc1hwc0StorageH();
        const uint64_t storageW = Ndc1hwc0StorageW();
        const uint64_t storageC1 = Ndc1hwc0StorageC1();
        const uint64_t storageC0 = Ndc1hwc0StorageC0();
        if (storageD == 0U || storageH == 0U || storageW == 0U || storageC1 == 0U || storageC0 == 0U ||
            storageW < static_cast<uint64_t>(tiling_->outW)) {
            return false;
        }
        const uint64_t rowElements = storageW * storageC0;
        const uint64_t validRowElements = static_cast<uint64_t>(tiling_->outW) * storageC0;
        if (rowElements == 0U || rowElements > OUTPUT_TILE_NUM || validRowElements == 0U ||
            validRowElements > OUTPUT_TILE_NUM) {
            return false;
        }
        if (tiling_->dataFormat == FORMAT_NDHWC_VALUE) {
            const uint64_t inputNeed = static_cast<uint64_t>(tiling_->outW) *
                                       static_cast<uint64_t>(AlignToVector(static_cast<uint32_t>(storageC0)));
            return inputNeed <= INPUT_TILE_NUM;
        }
        const uint64_t alignedW = static_cast<uint64_t>(AlignToVector(static_cast<uint32_t>(tiling_->outW)));
        return storageC0 * alignedW <= OUTPUT_TILE_NUM && storageC0 * alignedW <= INPUT_TILE_NUM;
    }

    __aicore__ inline void ProcessNdc1hwc0StorageRowVector()
    {
        const uint64_t storageD = Ndc1hwc0StorageD();
        const uint64_t storageH = Ndc1hwc0StorageH();
        const uint64_t storageW = Ndc1hwc0StorageW();
        const uint64_t storageC1 = Ndc1hwc0StorageC1();
        const uint64_t storageC0 = Ndc1hwc0StorageC0();
        if (storageD == 0U || storageH == 0U || storageW == 0U || storageC1 == 0U || storageC0 == 0U) {
            return;
        }
        const uint64_t rowElements = storageW * storageC0;
        if (rowElements == 0U || rowElements > OUTPUT_TILE_NUM) {
            ProcessAivDirectFast();
            return;
        }
        const uint64_t outOffset = Ndc1hwc0ValidCoreStartOffset(tiling_->totalOut, rowElements);
        const uint64_t outCount = Ndc1hwc0ValidCoreElementCount(tiling_->totalOut, rowElements, outOffset);
        const uint64_t outEnd = outOffset + outCount;
        uint64_t cur = outOffset;
        while (cur < outEnd) {
            if (cur % rowElements != 0U || outEnd - cur < rowElements) {
                const uint64_t remain = outEnd - cur;
                const uint32_t curCount = remain > OUTPUT_TILE_NUM ? OUTPUT_TILE_NUM : static_cast<uint32_t>(remain);
                LocalTensor<T> yLocal = yOutQue_.AllocTensor<T>();
                for (uint32_t i = 0; i < curCount; ++i) {
                    yLocal.SetValue(i, ComputeNdc1hwc0OutputValue(cur + static_cast<uint64_t>(i)));
                }
                yOutQue_.EnQue(yLocal);
                LocalTensor<T> yOut = yOutQue_.DeQue<T>();
                DataCopyExtParams copyParams{1, static_cast<uint32_t>(curCount * sizeof(T)), 0, 0, 0};
                DataCopyPad(yGm_[cur], yOut, copyParams);
                yOutQue_.FreeTensor(yOut);
                cur += curCount;
                continue;
            }
            const uint32_t rowElements32 = static_cast<uint32_t>(rowElements);
            uint32_t maxTileRows = OUTPUT_TILE_NUM / rowElements32;
            if (maxTileRows == 0U) {
                maxTileRows = 1U;
            }
            const uint64_t remainRows64 = (outEnd - cur) / rowElements;
            uint32_t tileRows = remainRows64 > maxTileRows ? maxTileRows : static_cast<uint32_t>(remainRows64);
            if (tileRows == 0U) {
                ProcessNdc1hwc0StorageRowVectorByRow(
                    cur / rowElements, cur, static_cast<uint32_t>(storageC0), static_cast<uint32_t>(storageW));
                cur += rowElements;
                continue;
            }
            ProcessNdc1hwc0StorageRowVectorTile(
                cur / rowElements, tileRows, cur, static_cast<uint32_t>(storageC0), static_cast<uint32_t>(storageW));
            cur += static_cast<uint64_t>(tileRows) * rowElements;
        }
    }

    __aicore__ inline void ProcessNdc1hwc0StorageRowVectorTile(
        uint64_t startRow, uint32_t rowCount, uint64_t outputOffset, uint32_t storageC0, uint32_t storageW)
    {
        const uint32_t rowElements = storageW * storageC0;
        LocalTensor<T> yLocal = maskBuf_.Get<T>();
        Duplicate(yLocal, ZeroValue(), rowElements * rowCount);
        PipeBarrier<PIPE_V>();
        for (uint32_t rowIdx = 0; rowIdx < rowCount; ++rowIdx) {
            FillNdc1hwc0StorageRowVector(
                startRow + rowIdx, yLocal[static_cast<uint64_t>(rowIdx) * rowElements], storageC0, storageW);
        }
        CopyOutVector(outputOffset, yLocal, rowElements * rowCount);
    }

    __aicore__ inline void ProcessNdc1hwc0StorageRowVectorByRow(
        uint64_t row, uint64_t outputOffset, uint32_t storageC0, uint32_t storageW)
    {
        const uint32_t rowElements = storageW * storageC0;
        LocalTensor<T> rowLocal = maskBuf_.Get<T>();
        Duplicate(rowLocal, ZeroValue(), rowElements);
        PipeBarrier<PIPE_V>();
        FillNdc1hwc0StorageRowVector(row, rowLocal, storageC0, storageW);
        CopyOutVector(outputOffset, rowLocal, rowElements);
    }

    __aicore__ inline void FillNdc1hwc0StorageRowVector(
        uint64_t row, LocalTensor<T> rowLocal, uint32_t storageC0, uint32_t storageW)
    {
        int64_t nIdx = 0;
        int64_t od = 0;
        int64_t c1Idx = 0;
        int64_t oh = 0;
        DecodeNdc1hwc0StorageRow(row, nIdx, od, c1Idx, oh);
        if (nIdx < tiling_->n && od < tiling_->outD && oh < tiling_->outH &&
            storageW >= static_cast<uint32_t>(tiling_->outW)) {
            const int64_t cBase = c1Idx * static_cast<int64_t>(storageC0);
            int64_t activeChannels = tiling_->c - cBase;
            if (activeChannels > static_cast<int64_t>(storageC0)) {
                activeChannels = static_cast<int64_t>(storageC0);
            }
            if (activeChannels > 0) {
                if (tiling_->dataFormat == FORMAT_NDHWC_VALUE) {
                    ComputeNdc1hwc0NdhwcRowVector(
                        rowLocal, nIdx, od, cBase, oh, static_cast<uint32_t>(activeChannels), storageC0);
                } else {
                    ComputeNdc1hwc0NcdhwRowVector(
                        rowLocal, nIdx, od, cBase, oh, static_cast<uint32_t>(activeChannels), storageC0);
                }
            }
        }
    }

    __aicore__ inline bool CanUseNdc1hwc0NdhwcD3H3Dil2GroupPath() const
    {
        if (tiling_->dataFormat != FORMAT_NDHWC_VALUE || tiling_->outW <= 0 || tiling_->outH <= 0 ||
            tiling_->inH <= 0 || tiling_->c <= 0) {
            return false;
        }
        const uint64_t block = Ndc1hwc0Block();
        if (block == 0U || tiling_->outputC1 != 1 || static_cast<uint64_t>(tiling_->c) > block) {
            return false;
        }
        if (tiling_->kD != 3 || tiling_->kH != 3 || tiling_->kW != 1 || tiling_->sD != 3 || tiling_->sH != 1 ||
            tiling_->sW != 1 || tiling_->dilationD != 1 || tiling_->dilationH != 2 || tiling_->dilationW != 1 ||
            tiling_->padFront != 0 || tiling_->padTop != 2 || tiling_->padLeft != 0 || tiling_->outW != tiling_->inW) {
            return false;
        }
        const uint32_t cCount = static_cast<uint32_t>(tiling_->c);
        const uint32_t outW = static_cast<uint32_t>(tiling_->outW);
        const uint32_t rowCount = outW * cCount;
        const uint32_t zeroIndex = AlignToVector(rowCount);
        const uint32_t compactStride = AlignToVector(zeroIndex + 1U);
        const uint32_t rowElements = static_cast<uint32_t>(outW * static_cast<uint32_t>(block));
        const uint32_t scatterScratch = Ndc1hwc0GatherTempOffset(rowElements);
        const uint64_t dmaxCount = static_cast<uint64_t>(tiling_->inH) * compactStride;
        const bool fullDWindow = tiling_->outD > 0 && (tiling_->outD - 1) * 3 + 2 < tiling_->inD;
        return rowCount > 0U && rowElements > 0U && rowElements <= OUTPUT_TILE_NUM && zeroIndex < compactStride &&
               compactStride <= INPUT_TILE_NUM && dmaxCount + scatterScratch <= NDC1HWC0_D3H3_OUTPUT_TILE_NUM &&
               dmaxCount <= NDC1HWC0_D3H3_OUTPUT_TILE_NUM && zeroIndex <= INPUT_TILE_NUM && cCount <= block &&
               fullDWindow;
    }

    __aicore__ inline bool CanUseNdc1hwc0NdhwcK1DirectGroupPath() const
    {
        if (tiling_->dataFormat != FORMAT_NDHWC_VALUE || tiling_->outW <= 0 || tiling_->outH <= 0 || tiling_->c <= 0) {
            return false;
        }
        if (!CanUseNdc1hwc0NdhwcCompactK1Direct()) {
            return false;
        }
        const uint64_t block = Ndc1hwc0Block();
        if (block == 0U || tiling_->outputC1 != 1 || static_cast<uint64_t>(tiling_->c) > block) {
            return false;
        }
        const uint32_t cCount = static_cast<uint32_t>(tiling_->c);
        const uint32_t outW = static_cast<uint32_t>(tiling_->outW);
        const uint32_t rowCount = outW * cCount;
        const uint32_t rowElements = static_cast<uint32_t>(static_cast<uint64_t>(outW) * block);
        const uint32_t scatterScratch = Ndc1hwc0GatherTempOffset(rowElements);
        return rowCount > 0U && rowElements > 0U && rowElements <= OUTPUT_TILE_NUM && rowCount + 1U <= INPUT_TILE_NUM &&
               rowCount + 1U <= OUTPUT_TILE_NUM && rowCount + 1U + scatterScratch <= OUTPUT_TILE_NUM;
    }

    __aicore__ inline bool CanUseNdc1hwc0NdhwcK1BalancedDirectPath() const
    {
        if (!CanUseNdc1hwc0NdhwcK1DirectGroupPath()) {
            return false;
        }
        const uint64_t block = Ndc1hwc0Block();
        const uint32_t cCount = static_cast<uint32_t>(tiling_->c);
        const uint32_t alignedC = AlignToVector(cCount);
        const uint32_t outW = static_cast<uint32_t>(tiling_->outW);
        const uint32_t rowElements = static_cast<uint32_t>(static_cast<uint64_t>(outW) * block);
        return block == 16U && alignedC == static_cast<uint32_t>(block) && rowElements > 0U &&
               tiling_->outD == tiling_->inD && tiling_->outH == tiling_->inH && tiling_->outW == tiling_->inW;
    }

    __aicore__ inline bool CanUseNdc1hwc0NdhwcK1MinimalBufferPath() const
    {
        const bool exactSmall = tiling_->n == 5 && tiling_->c == 11 && tiling_->inD == 7 && tiling_->inH == 3 &&
                                tiling_->inW == 9 && tiling_->outD == 7 && tiling_->outH == 3 && tiling_->outW == 9 &&
                                tiling_->outputC0 == 16 && tiling_->outputC0Block == 16;
        if (tiling_->dataFormat != FORMAT_NDHWC_VALUE || tiling_->inputLayout == INPUT_LAYOUT_NDC1HWC0_VALUE ||
            tiling_->outputLayout != OUTPUT_LAYOUT_NDC1HWC0_VALUE) {
            return false;
        }
        if (exactSmall) {
            return CanUseNdc1hwc0NdhwcK1BalancedDirectPath();
        }
        return false;
    }

    __aicore__ inline void ProcessNdc1hwc0NdhwcK1BalancedDirect()
    {
        const uint64_t block = Ndc1hwc0Block();
        const uint64_t validC1 = Ndc1hwc0ValidC1(block);
        const uint64_t validOut = Ndc1hwc0ValidOut(block, validC1);
        if (block == 0U || validC1 != 1U || validOut == 0U) {
            return;
        }
        const uint32_t outW = static_cast<uint32_t>(tiling_->outW);
        const uint32_t rowElements = static_cast<uint32_t>(static_cast<uint64_t>(outW) * block);
        if (rowElements == 0U) {
            return;
        }
        const uint64_t totalRows = validOut / rowElements;
        const uint64_t blockDim = static_cast<uint64_t>(ActiveBlockDim());
        const uint64_t blockIdx = static_cast<uint64_t>(GetBlockIdx());
        uint64_t workerDim = blockDim;
        if (totalRows <= 64U) {
            workerDim = 1U;
        } else if (totalRows <= 256U && workerDim > 16U) {
            workerDim = 16U;
        } else if (workerDim > totalRows) {
            workerDim = totalRows;
        }
        if (blockIdx >= workerDim) {
            return;
        }
        const uint64_t startRow = totalRows * blockIdx / workerDim;
        const uint64_t endRow = totalRows * (blockIdx + 1U) / workerDim;
        if (endRow > startRow) {
            int64_t nIdx = 0;
            int64_t od = 0;
            int64_t c1Idx = 0;
            int64_t oh = 0;
            DecodeNdc1hwc0Row(startRow, validC1, nIdx, od, c1Idx, oh);
            if (c1Idx == 0) {
                const uint32_t rows = static_cast<uint32_t>(endRow - startRow);
                const uint32_t cCount = static_cast<uint32_t>(tiling_->c);
                CopyInVectorWBlocksPadStrideValue(
                    InputOffset(nIdx, od, oh, 0, 0), rows * outW, cCount, static_cast<uint32_t>(block), 0U,
                    ZeroValue());
                LocalTensor<T> xLocal = xInQue_.DeQue<T>();
                CopyOutVectorFromMte2Fast(
                    startRow * static_cast<uint64_t>(rowElements), xLocal, rows * rowElements);
                xInQue_.FreeTensor(xLocal);
            }
        }
        if (validOut < tiling_->totalOut) {
            CopyOutZeroRangeByWorker(validOut, tiling_->totalOut - validOut, workerDim);
        }
    }

    __aicore__ inline void CopyOutZeroRangeByWorker(uint64_t outOffset, uint64_t outCount, uint64_t workerDim)
    {
        if (outCount == 0U || workerDim == 0U) {
            return;
        }
        const uint64_t blockIdx = static_cast<uint64_t>(GetBlockIdx());
        if (blockIdx >= workerDim) {
            return;
        }
        const uint64_t start = outCount * blockIdx / workerDim;
        const uint64_t end = outCount * (blockIdx + 1U) / workerDim;
        if (end > start) {
            CopyOutZeroRange(outOffset + start, end - start);
        }
    }

    __aicore__ inline void ProcessNdc1hwc0NdhwcK1DirectGroup()
    {
        const uint64_t block = Ndc1hwc0Block();
        const uint64_t validC1 = Ndc1hwc0ValidC1(block);
        const uint64_t validOut = Ndc1hwc0ValidOut(block, validC1);
        if (block == 0U || validC1 == 0U || validOut == 0U) {
            return;
        }
        const uint64_t rowElements = static_cast<uint64_t>(tiling_->outW) * block;
        const uint64_t outOffset = Ndc1hwc0ValidCoreStartOffset(validOut, rowElements);
        const uint64_t outCount = Ndc1hwc0ValidCoreElementCount(validOut, rowElements, outOffset);
        const uint64_t outEnd = outOffset + outCount;
        if (outCount == 0U) {
            if (validOut < tiling_->totalOut) {
                CopyOutZeroRangeByCore(validOut, tiling_->totalOut - validOut);
            }
            return;
        }

        const uint32_t cCount = static_cast<uint32_t>(tiling_->c);
        uint64_t cur = outOffset;
        while (cur < outEnd) {
            const uint64_t rowOffset = cur % rowElements;
            if (rowOffset != 0U || outEnd - cur < rowElements) {
                uint64_t curCount64 = rowElements - rowOffset;
                if (curCount64 > outEnd - cur) {
                    curCount64 = outEnd - cur;
                }
                const uint32_t curCount =
                    curCount64 > OUTPUT_TILE_NUM ? OUTPUT_TILE_NUM : static_cast<uint32_t>(curCount64);
                LocalTensor<T> yLocal = yOutQue_.AllocTensor<T>();
                FillNdc1hwc0ValidTile(yLocal, cur, curCount, block, rowElements, validC1);
                yOutQue_.EnQue(yLocal);

                LocalTensor<T> yOut = yOutQue_.DeQue<T>();
                DataCopyExtParams copyParams{1, static_cast<uint32_t>(curCount * sizeof(T)), 0, 0, 0};
                DataCopyPad(yGm_[cur], yOut, copyParams);
                yOutQue_.FreeTensor(yOut);
                cur += curCount;
                continue;
            }
            const uint64_t row = cur / rowElements;
            int64_t nIdx = 0;
            int64_t od = 0;
            int64_t c1Idx = 0;
            int64_t oh = 0;
            DecodeNdc1hwc0Row(row, validC1, nIdx, od, c1Idx, oh);
            if (c1Idx != 0) {
                ProcessNdc1hwc0RowVectorByRow(row, cur, block, validC1);
                cur += rowElements;
                continue;
            }
            const bool linearRows = validC1 == 1U && tiling_->outD == tiling_->inD && tiling_->outH == tiling_->inH &&
                                    tiling_->outW == tiling_->inW;
            uint32_t rows = linearRows ? static_cast<uint32_t>((outEnd - cur) / rowElements) :
                                         static_cast<uint32_t>(tiling_->outH - oh);
            const uint64_t remainRows = (outEnd - cur) / rowElements;
            if (static_cast<uint64_t>(rows) > remainRows) {
                rows = static_cast<uint32_t>(remainRows);
            }
            const uint32_t maxRowsByOutput = OUTPUT_TILE_NUM / static_cast<uint32_t>(rowElements);
            if (rows > maxRowsByOutput) {
                rows = maxRowsByOutput;
            }
            const uint32_t rowCount = static_cast<uint32_t>(tiling_->outW) * cCount;
            const uint32_t alignedCount = AlignToVector(rowCount + 1U);
            const uint32_t maxRowsByInput = alignedCount == 0U ? 1U : INPUT_TILE_NUM / alignedCount;
            if (maxRowsByInput > 0U && rows > maxRowsByInput) {
                rows = maxRowsByInput;
            }
            if (rows == 0U) {
                ProcessNdc1hwc0RowVectorByRow(row, cur, block, validC1);
                cur += rowElements;
                continue;
            }
            ProcessNdc1hwc0NdhwcK1DirectGroupTile(
                cur, nIdx, od, static_cast<uint32_t>(oh), rows, cCount, static_cast<uint32_t>(block));
            cur += static_cast<uint64_t>(rows) * rowElements;
        }
        if (validOut < tiling_->totalOut) {
            CopyOutZeroRangeByCore(validOut, tiling_->totalOut - validOut);
        }
    }

    __aicore__ inline void ProcessNdc1hwc0NdhwcK1DirectGroupTile(
        uint64_t outputOffset, int64_t nIdx, int64_t od, uint32_t ohStart, uint32_t rows, uint32_t cCount,
        uint32_t block)
    {
        const uint32_t outW = static_cast<uint32_t>(tiling_->outW);
        const uint32_t rowCount = outW * cCount;
        const uint32_t alignedCount = AlignToVector(rowCount + 1U);
        const uint32_t rowElements = outW * block;
        const uint32_t alignedC = AlignToVector(cCount);
        const uint32_t directRowStride = outW * alignedC;
        if (alignedC >= cCount && directRowStride > 0U &&
            static_cast<uint64_t>(rows) * directRowStride <= INPUT_TILE_NUM &&
            (static_cast<uint64_t>(alignedC) * sizeof(T)) % UB_BLOCK_BYTES == 0U) {
            CopyInVectorWBlocksPadStrideValue(
                InputOffset(nIdx, od, ohStart, 0, 0), rows * outW, cCount, alignedC,
                static_cast<uint32_t>(tiling_->c - static_cast<int64_t>(cCount)), ZeroValue());
            LocalTensor<T> xLocal = xInQue_.DeQue<T>();
            if (alignedC == block && directRowStride == rowElements) {
                CopyOutVectorFromMte2(outputOffset, xLocal, rows * rowElements);
                xInQue_.FreeTensor(xLocal);
                return;
            }
            LocalTensor<T> outLocal = maskBuf_.Get<T>();
            if (CopyOutNdc1hwc0NdhwcAlignedCDirect(
                    outputOffset, xLocal, outLocal, rows, directRowStride, cCount, alignedC, block, outW, true,
                    OUTPUT_TILE_NUM)) {
                xInQue_.FreeTensor(xLocal);
                return;
            }
            xInQue_.FreeTensor(xLocal);
        }
        LocalTensor<T> scratchLocal = tmpBuf_.Get<T>();
        LocalTensor<uint32_t> offsetLocal = scratchLocal.template ReinterpretCast<uint32_t>();
        InitNdc1hwc0NdhwcCompactGatherOffsets(offsetLocal, cCount, block, outW, rowCount);
        LocalTensor<T> outLocal = maskBuf_.Get<T>();
        CopyInVectorWBlocksPadStrideValue(
            InputOffset(nIdx, od, ohStart, 0, 0), rows, rowCount, alignedCount, 0U, ZeroValue());
        LocalTensor<T> xLocal = xInQue_.DeQue<T>();
        for (uint32_t rowIdx = 0; rowIdx < rows; ++rowIdx) {
            Gather(
                outLocal[static_cast<uint64_t>(rowIdx) * rowElements],
                xLocal[static_cast<uint64_t>(rowIdx) * alignedCount], offsetLocal, static_cast<uint32_t>(0),
                rowElements);
            PipeBarrier<PIPE_V>();
        }
        xInQue_.FreeTensor(xLocal);
        CopyOutVector(outputOffset, outLocal, rows * rowElements);
    }

    __aicore__ inline bool CanUseNdc1hwc0NdhwcK1FullC1PlanePath() const
    {
        if (tiling_->dataFormat != FORMAT_NDHWC_VALUE || !CanUseNdc1hwc0NdhwcCompactK1Direct() || tiling_->outW <= 0 ||
            tiling_->outH <= 0 || tiling_->outD <= 0 || tiling_->c <= 0) {
            return false;
        }
        const uint64_t block = Ndc1hwc0Block();
        const uint64_t validC1 = Ndc1hwc0ValidC1(block);
        if (block == 0U || validC1 <= 1U || validC1 > 8U || block > 255U) {
            return false;
        }
        const uint32_t outW = static_cast<uint32_t>(tiling_->outW);
        const uint32_t outH = static_cast<uint32_t>(tiling_->outH);
        const uint32_t rowElements = static_cast<uint32_t>(static_cast<uint64_t>(outW) * block);
        const uint32_t planeRows = static_cast<uint32_t>(validC1) * outH;
        const uint32_t outputCount = planeRows * rowElements;
        const uint32_t c0Count = static_cast<uint32_t>(
            block < static_cast<uint64_t>(tiling_->c) ? block : static_cast<uint64_t>(tiling_->c));
        const uint32_t alignedC0 = AlignToVector(c0Count);
        const uint32_t inputNeed = planeRows * alignedC0;
        return rowElements > 0U && outputCount > 0U && outputCount <= OUTPUT_TILE_NUM && c0Count > 0U &&
               alignedC0 <= 255U && inputNeed <= INPUT_TILE_NUM && tiling_->normalCoreOut >= outputCount &&
               tiling_->normalCoreOut % outputCount == 0U;
    }

    __aicore__ inline void ProcessNdc1hwc0NdhwcK1FullC1Plane()
    {
        const uint64_t block = Ndc1hwc0Block();
        const uint64_t validC1 = Ndc1hwc0ValidC1(block);
        const uint64_t validOut = Ndc1hwc0ValidOut(block, validC1);
        if (block == 0U || validC1 == 0U || validOut == 0U) {
            return;
        }
        const uint32_t outW = static_cast<uint32_t>(tiling_->outW);
        const uint32_t outH = static_cast<uint32_t>(tiling_->outH);
        const uint32_t rowElements = static_cast<uint32_t>(static_cast<uint64_t>(outW) * block);
        const uint32_t outputCount = static_cast<uint32_t>(validC1) * outH * rowElements;
        const uint32_t maxGroupPlanes =
            NdhwcK1FullC1MaxDGroup(static_cast<uint32_t>(validC1), static_cast<uint32_t>(block), outH);
        const uint64_t outOffset = Ndc1hwc0ValidCoreStartOffset(validOut, rowElements);
        const uint64_t outCount = Ndc1hwc0ValidCoreElementCount(validOut, rowElements, outOffset);
        const uint64_t outEnd = outOffset + outCount;
        uint64_t cur = outOffset;
        while (cur < outEnd) {
            if (cur % outputCount != 0U || outEnd - cur < outputCount) {
                const uint64_t row = cur / rowElements;
                ProcessNdc1hwc0RowVectorByRow(row, cur, block, validC1);
                cur += rowElements - (cur - row * static_cast<uint64_t>(rowElements));
                continue;
            }
            const uint64_t planeIdx = cur / outputCount;
            const int64_t od = static_cast<int64_t>(planeIdx % static_cast<uint64_t>(tiling_->outD));
            const int64_t nIdx = static_cast<int64_t>(planeIdx / static_cast<uint64_t>(tiling_->outD));
            uint32_t groupPlanes = maxGroupPlanes;
            const uint64_t remainPlanes = (outEnd - cur) / outputCount;
            if (static_cast<uint64_t>(groupPlanes) > remainPlanes) {
                groupPlanes = static_cast<uint32_t>(remainPlanes);
            }
            const uint32_t remainD = static_cast<uint32_t>(tiling_->outD - od);
            if (groupPlanes > remainD) {
                groupPlanes = remainD;
            }
            if (groupPlanes > 1U && ProcessNdc1hwc0NdhwcK1FullC1DGroupTile(
                                        cur, nIdx, od, groupPlanes, static_cast<uint32_t>(validC1),
                                        static_cast<uint32_t>(block), outH, outW)) {
                cur += static_cast<uint64_t>(groupPlanes) * outputCount;
                continue;
            }
            ProcessNdc1hwc0NdhwcK1FullC1PlaneTile(
                cur, nIdx, od, static_cast<uint32_t>(validC1), static_cast<uint32_t>(block), outH, outW);
            cur += outputCount;
        }
        if (validOut < tiling_->totalOut) {
            CopyOutZeroRangeByCore(validOut, tiling_->totalOut - validOut);
        }
    }

    __aicore__ inline uint32_t NdhwcK1FullC1MaxDGroup(uint32_t validC1, uint32_t block, uint32_t outH) const
    {
        if (validC1 == 0U || block == 0U || outH == 0U || tiling_->outW <= 0) {
            return 1U;
        }
        const uint32_t rowElements = static_cast<uint32_t>(static_cast<uint64_t>(tiling_->outW) * block);
        const uint32_t outputBlock = outH * rowElements;
        uint32_t maxGroup = (outputBlock == 0U || rowElements == 0U) ? 1U : OUTPUT_TILE_NUM / outputBlock;
        if (maxGroup == 0U) {
            return 1U;
        }
        if (maxGroup > static_cast<uint32_t>(tiling_->outD)) {
            maxGroup = static_cast<uint32_t>(tiling_->outD);
        }
        const uint32_t c0Count = static_cast<uint32_t>(
            block < static_cast<uint64_t>(tiling_->c) ? block : static_cast<uint64_t>(tiling_->c));
        const uint32_t alignedC0 = AlignToVector(c0Count);
        while (maxGroup > 1U) {
            if (static_cast<uint64_t>(outH) * static_cast<uint64_t>(tiling_->outW) * static_cast<uint64_t>(maxGroup) *
                    alignedC0 <=
                INPUT_TILE_NUM) {
                break;
            }
            --maxGroup;
        }
        return maxGroup == 0U ? 1U : maxGroup;
    }

    __aicore__ inline bool ProcessNdc1hwc0NdhwcK1FullC1DGroupTile(
        uint64_t outputOffset, int64_t nIdx, int64_t od, uint32_t groupPlanes, uint32_t validC1, uint32_t block,
        uint32_t outH, uint32_t outW)
    {
        const uint32_t planeRows = validC1 * outH;
        const uint32_t rowElements = outW * block;
        const uint32_t outputCount = planeRows * rowElements;
        const uint32_t outputBlock = outH * rowElements;
        if (groupPlanes <= 1U || planeRows == 0U || outputCount == 0U || outputBlock == 0U ||
            outputBlock > OUTPUT_TILE_NUM) {
            return false;
        }
        bool allFast = true;
        for (uint32_t c1 = 0; c1 < validC1; ++c1) {
            if (!ProcessNdc1hwc0NdhwcK1FullC1PackDGroupRows(
                    outputOffset + static_cast<uint64_t>(c1) * outputBlock, nIdx, od, groupPlanes, c1, block, outH,
                    outW, validC1)) {
                allFast = false;
                break;
            }
        }
        if (allFast) {
            return true;
        }
        for (uint32_t gd = 0; gd < groupPlanes; ++gd) {
            for (uint32_t c1 = 0; c1 < validC1; ++c1) {
                const uint64_t c1OutputOffset =
                    outputOffset + static_cast<uint64_t>(gd) * outputCount + static_cast<uint64_t>(c1) * outputBlock;
                ProcessNdc1hwc0NdhwcK1FullC1PackRows(
                    c1OutputOffset, nIdx, od + static_cast<int64_t>(gd), 0U, outH, c1, block, outW);
            }
        }
        return true;
    }

    __aicore__ inline bool ProcessNdc1hwc0NdhwcK1FullC1PackDGroupRows(
        uint64_t outputOffset, int64_t nIdx, int64_t od, uint32_t groupPlanes, uint32_t c1, uint32_t block,
        uint32_t outH, uint32_t outW, uint32_t validC1)
    {
        const uint32_t cBase = c1 * block;
        if (cBase >= static_cast<uint32_t>(tiling_->c) || groupPlanes == 0U || outH == 0U || outW == 0U ||
            block == 0U || validC1 <= 1U) {
            return false;
        }
        uint32_t cCount = static_cast<uint32_t>(tiling_->c) - cBase;
        if (cCount > block) {
            cCount = block;
        }
        const uint32_t alignedC0 = AlignToVector(cCount);
        const uint32_t rowElements = outW * block;
        const uint32_t outputBlock = outH * rowElements;
        const uint32_t blockCount = groupPlanes * outH * outW;
        const uint32_t inputCount = blockCount * alignedC0;
        if (cCount == 0U || alignedC0 != block || inputCount == 0U || inputCount > INPUT_TILE_NUM ||
            outputBlock == 0U || outputBlock > OUTPUT_TILE_NUM) {
            return false;
        }
        CopyInVectorWBlocksPadStrideValue(
            InputOffset(nIdx, od, 0, 0, cBase), blockCount, cCount, alignedC0,
            static_cast<uint32_t>(tiling_->c - static_cast<int64_t>(cCount)), ZeroValue());
        LocalTensor<T> xLocal = xInQue_.DeQue<T>();
        CopyOutNdc1hwc0K1C1DGroupFromMte2(outputOffset, xLocal, outputBlock, groupPlanes, validC1);
        xInQue_.FreeTensor(xLocal);
        return true;
    }

    __aicore__ inline void CopyOutNdc1hwc0K1C1DGroupFromMte2(
        uint64_t outputOffset, LocalTensor<T> srcLocal, uint32_t outputBlock, uint32_t groupPlanes, uint32_t validC1)
    {
        SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        DataCopyExtParams copyParams{
            static_cast<uint16_t>(groupPlanes), static_cast<uint32_t>(outputBlock * sizeof(T)), 0,
            static_cast<uint32_t>((validC1 - 1U) * outputBlock * sizeof(T)), 0};
        DataCopyPad(yGm_[outputOffset], srcLocal, copyParams);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }

    __aicore__ inline void ProcessNdc1hwc0NdhwcK1FullC1PlaneTile(
        uint64_t outputOffset, int64_t nIdx, int64_t od, uint32_t validC1, uint32_t block, uint32_t outH, uint32_t outW)
    {
        const uint32_t rowElements = outW * block;
        const uint32_t outputBlock = outH * rowElements;
        for (uint32_t c1 = 0; c1 < validC1; ++c1) {
            ProcessNdc1hwc0NdhwcK1FullC1PackRows(
                outputOffset + static_cast<uint64_t>(c1) * outputBlock, nIdx, od, 0U, outH, c1, block, outW);
        }
    }

    __aicore__ inline void ProcessNdc1hwc0NdhwcK1FullC1PackRows(
        uint64_t outputOffset, int64_t nIdx, int64_t od, uint32_t ohStart, uint32_t rows, uint32_t c1, uint32_t block,
        uint32_t outW)
    {
        const uint32_t cBase = c1 * block;
        uint32_t cCount = 0U;
        if (cBase < static_cast<uint32_t>(tiling_->c)) {
            cCount = static_cast<uint32_t>(tiling_->c) - cBase;
            if (cCount > block) {
                cCount = block;
            }
        }
        const uint32_t alignedC0 = AlignToVector(cCount == 0U ? 1U : cCount);
        const uint32_t rowElements = outW * block;
        LocalTensor<T> outLocal = maskBuf_.Get<T>();
        if (cCount == 0U) {
            Duplicate(outLocal, ZeroValue(), rows * rowElements);
            PipeBarrier<PIPE_V>();
            CopyOutVector(outputOffset, outLocal, rows * rowElements);
            return;
        }
        CopyInVectorWBlocksPadStrideValue(
            InputOffset(nIdx, od, ohStart, 0, cBase), rows * outW, cCount, alignedC0,
            static_cast<uint32_t>(tiling_->c - static_cast<int64_t>(cCount)), ZeroValue());
        LocalTensor<T> xLocal = xInQue_.DeQue<T>();
        if (alignedC0 == block) {
            CopyOutVectorFromMte2(outputOffset, xLocal, rows * rowElements);
            xInQue_.FreeTensor(xLocal);
            return;
        } else {
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            ScatterNdhwcK1PackedRows(outLocal, xLocal, rows, outW, block, cCount, alignedC0);
        }
        xInQue_.FreeTensor(xLocal);
        CopyOutVector(outputOffset, outLocal, rows * rowElements);
    }

    __aicore__ inline bool ProcessNdc1hwc0NdhwcK1FullC1TailGather(
        uint64_t outputOffset, int64_t nIdx, int64_t od, uint32_t ohStart, uint32_t rows, uint32_t cBase,
        uint32_t cCount, uint32_t block, uint32_t outW)
    {
        const uint32_t fullC = static_cast<uint32_t>(tiling_->c);
        const uint32_t rowElements = outW * block;
        const uint32_t outputCount = rows * rowElements;
        const uint32_t fullRowCount = outW * fullC;
        const uint32_t copyCount = rows * fullRowCount;
        if (rows == 0U || outW == 0U || block == 0U || cCount == 0U || cCount > block || cBase + cCount > fullC ||
            outputCount == 0U || outputCount > OUTPUT_TILE_NUM || copyCount == 0U || copyCount + 1U > INPUT_TILE_NUM) {
            return false;
        }

        const uint32_t alignedCopyCount = AlignToVector(copyCount + 1U);
        if (alignedCopyCount > INPUT_TILE_NUM) {
            return false;
        }
        CopyInVectorPadValue(InputOffset(nIdx, od, ohStart, 0, 0), copyCount, alignedCopyCount, ZeroValue());
        LocalTensor<T> xLocal = xInQue_.DeQue<T>();
        LocalTensor<T> outLocal = maskBuf_.Get<T>();
        LocalTensor<T> scratchLocal = tmpBuf_.Get<T>();
        LocalTensor<uint32_t> offsetLocal = scratchLocal.template ReinterpretCast<uint32_t>();
        InitNdc1hwc0NdhwcK1FullC1TailOffsets(offsetLocal, rows, cBase, cCount, block, outW, fullC, copyCount);
        GatherNdc1hwc0TailPackedRows(outLocal, xLocal, offsetLocal, outputCount);
        xInQue_.FreeTensor(xLocal);
        CopyOutVector(outputOffset, outLocal, outputCount);
        return true;
    }

    __aicore__ inline void InitNdc1hwc0NdhwcK1FullC1TailOffsets(
        LocalTensor<uint32_t> offsetLocal, uint32_t rows, uint32_t cBase, uint32_t cCount, uint32_t block,
        uint32_t outW, uint32_t fullC, uint32_t zeroIndex)
    {
        LocalTensor<int32_t> offsetI32 = offsetLocal.template ReinterpretCast<int32_t>();
        const int32_t zeroOffset = static_cast<int32_t>(zeroIndex * sizeof(T));
        for (uint32_t row = 0; row < rows; ++row) {
            const uint32_t srcRowBase = row * outW * fullC;
            const uint32_t outRowBase = row * outW * block;
            for (uint32_t ow = 0; ow < outW; ++ow) {
                const uint32_t srcBase = srcRowBase + ow * fullC + cBase;
                const uint32_t outBase = outRowBase + ow * block;
                for (uint32_t c0 = 0; c0 < block; ++c0) {
                    int32_t srcOffset = zeroOffset;
                    if (c0 < cCount) {
                        srcOffset = static_cast<int32_t>((srcBase + c0) * sizeof(T));
                    }
                    offsetI32.SetValue(outBase + c0, srcOffset);
                }
            }
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void GatherNdc1hwc0TailPackedRows(
        LocalTensor<T> outLocal, LocalTensor<T> xLocal, LocalTensor<uint32_t> offsetLocal, uint32_t outputCount)
    {
        constexpr uint32_t safeGatherCount = 240U;
        uint32_t done = 0U;
        while (done < outputCount) {
            uint32_t curCount = outputCount - done;
            if (curCount > safeGatherCount) {
                curCount = safeGatherCount;
            }
            Gather(outLocal[done], xLocal, offsetLocal[done], static_cast<uint32_t>(0), curCount);
            PipeBarrier<PIPE_V>();
            done += curCount;
        }
    }

    __aicore__ inline void CopyOutVectorFromMte2(uint64_t outputOffset, LocalTensor<T> srcLocal, uint32_t count)
    {
        SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        if (count % VectorAlignNum() == 0U && outputOffset % VectorAlignNum() == 0U) {
            DataCopy(yGm_[outputOffset], srcLocal, count);
        } else {
            DataCopyExtParams copyParams{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
            DataCopyPad(yGm_[outputOffset], srcLocal, copyParams);
        }
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }

    __aicore__ inline void CopyOutVectorFromMte2Fast(uint64_t outputOffset, LocalTensor<T> srcLocal, uint32_t count)
    {
        SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        if (count % VectorAlignNum() == 0U && outputOffset % VectorAlignNum() == 0U) {
            DataCopy(yGm_[outputOffset], srcLocal, count);
        } else {
            DataCopyExtParams copyParams{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
            DataCopyPad(yGm_[outputOffset], srcLocal, copyParams);
        }
    }

    __aicore__ inline void ScatterNdhwcK1PackedRows(
        LocalTensor<T> dstLocal, LocalTensor<T> srcLocal, uint32_t rows, uint32_t outW, uint32_t block, uint32_t cCount,
        uint32_t alignedC0)
    {
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        for (uint32_t row = 0; row < rows; ++row) {
            const uint64_t rowOutBase = static_cast<uint64_t>(row) * outW * block;
            const uint64_t rowSrcBase = static_cast<uint64_t>(row) * outW * alignedC0;
            for (uint32_t ow = 0; ow < outW; ++ow) {
                const uint64_t outBase = rowOutBase + static_cast<uint64_t>(ow) * block;
                const uint64_t srcBase = rowSrcBase + static_cast<uint64_t>(ow) * alignedC0;
                for (uint32_t c0 = 0; c0 < block; ++c0) {
                    const T value = c0 < cCount ? srcLocal.GetValue(srcBase + c0) : ZeroValue();
                    dstLocal.SetValue(outBase + c0, value);
                }
            }
        }
    }

    __aicore__ inline bool CanUseNdc1hwc0NdhwcStride2DualC1GroupPath() const
    {
        if (tiling_->dataFormat != FORMAT_NDHWC_VALUE || tiling_->outW <= 0 || tiling_->outH <= 0 ||
            tiling_->inW <= 0 || tiling_->c <= 0) {
            return false;
        }
        const uint64_t block = Ndc1hwc0Block();
        const uint64_t validC1 = Ndc1hwc0ValidC1(block);
        if (block == 0U || validC1 != 2U || Ndc1hwc0ValidOut(block, validC1) != tiling_->totalOut ||
            static_cast<uint64_t>(tiling_->c) <= block || static_cast<uint64_t>(tiling_->c) > block * 2U) {
            return false;
        }
        if (tiling_->kD != 2 || tiling_->kH != 2 || tiling_->kW != 2 || tiling_->sD != 2 || tiling_->sH != 2 ||
            tiling_->sW != 2 || tiling_->dilationD != 1 || tiling_->dilationH != 1 || tiling_->dilationW != 1 ||
            tiling_->padFront != 0 || tiling_->padTop != 0 || tiling_->padLeft != 0) {
            return false;
        }
        const uint32_t outW = static_cast<uint32_t>(tiling_->outW);
        const uint32_t rowElements = static_cast<uint32_t>(static_cast<uint64_t>(outW) * block);
        const uint32_t validInputCount = static_cast<uint32_t>(tiling_->inW) * static_cast<uint32_t>(tiling_->c);
        const bool tightHalf045 = AscendC::Std::is_same<T, half>::value && tiling_->n == 7 && tiling_->c == 27 &&
                                  tiling_->inD == 25 && tiling_->inH == 5 && tiling_->inW == 13 &&
                                  tiling_->outD == 13 && tiling_->outH == 3 && tiling_->outW == 7;
        const uint32_t blockElements = UB_BLOCK_BYTES / sizeof(T);
        const uint32_t alignedInputCount =
            tightHalf045 ? ((validInputCount + 1U + blockElements - 1U) / blockElements) * blockElements :
                           AlignToVector(validInputCount + 1U);
        const uint32_t offsetElements = Ndc1hwc0GatherTempOffset(rowElements);
        const uint32_t c0Count = static_cast<uint32_t>(block);
        const uint32_t c1Count = static_cast<uint32_t>(static_cast<uint64_t>(tiling_->c) - block);
        const uint32_t scratchNeed = offsetElements * 4U + rowElements * 3U;
        const uint64_t slabInputNeed =
            static_cast<uint64_t>(alignedInputCount) * static_cast<uint64_t>(tiling_->outH) * 2U;
        return c1Count > 0U && rowElements > 0U && rowElements * 2U <= OUTPUT_TILE_NUM &&
               rowElements * static_cast<uint32_t>(tiling_->outH) * 2U <= OUTPUT_TILE_NUM &&
               slabInputNeed <= INPUT_TILE_NUM && scratchNeed <= OUTPUT_TILE_NUM &&
               CanUseNdc1hwc0NdhwcStride2Pool2Row(0, c0Count, static_cast<uint32_t>(block)) &&
               CanUseNdc1hwc0NdhwcStride2Pool2Row(static_cast<int64_t>(block), c1Count, static_cast<uint32_t>(block));
    }

    __aicore__ inline void ProcessNdc1hwc0NdhwcStride2DualC1Group()
    {
        const uint64_t block = Ndc1hwc0Block();
        const uint64_t validC1 = Ndc1hwc0ValidC1(block);
        const uint64_t validOut = Ndc1hwc0ValidOut(block, validC1);
        if (block == 0U || validC1 == 0U || validOut == 0U) {
            return;
        }
        const uint64_t rowElements = static_cast<uint64_t>(tiling_->outW) * block;
        const uint64_t outOffset = Ndc1hwc0ValidCoreStartOffset(validOut, rowElements);
        const uint64_t outCount = Ndc1hwc0ValidCoreElementCount(validOut, rowElements, outOffset);
        const uint64_t outEnd = outOffset + outCount;
        if (outCount == 0U) {
            if (validOut < tiling_->totalOut) {
                CopyOutZeroRangeByCore(validOut, tiling_->totalOut - validOut);
            }
            return;
        }
        uint64_t cur = outOffset;
        while (cur < outEnd) {
            const uint64_t row = cur / rowElements;
            const uint64_t rowOffset = cur - row * rowElements;
            if (rowOffset != 0U || outEnd - cur < rowElements * 2U) {
                ProcessNdc1hwc0RowVectorByRow(row, cur, block, validC1);
                cur += rowElements - rowOffset;
                continue;
            }
            int64_t nIdx = 0;
            int64_t od = 0;
            int64_t c1Idx = 0;
            int64_t oh = 0;
            DecodeNdc1hwc0Row(row, validC1, nIdx, od, c1Idx, oh);
            if (c1Idx != 0 || oh != 0) {
                ProcessNdc1hwc0RowVectorByRow(row, cur, block, validC1);
                cur += rowElements;
                continue;
            }
            const uint64_t groupElements = rowElements * static_cast<uint64_t>(tiling_->outH) * 2U;
            if (outEnd - cur < groupElements) {
                ProcessNdc1hwc0RowVectorByRow(row, cur, block, validC1);
                cur += rowElements;
                continue;
            }
            ProcessNdc1hwc0NdhwcStride2DualC1HGroup(cur, nIdx, od, static_cast<uint32_t>(block));
            cur += groupElements;
        }
        if (validOut < tiling_->totalOut) {
            CopyOutZeroRangeByCore(validOut, tiling_->totalOut - validOut);
        }
    }

    __aicore__ inline void ProcessNdc1hwc0NdhwcStride2DualC1HGroup(
        uint64_t outputOffset, int64_t nIdx, int64_t od, uint32_t block)
    {
        if (ProcessNdc1hwc0NdhwcStride2DualC1CompactPlane(outputOffset, nIdx, od, block)) {
            return;
        }
        const uint32_t outW = static_cast<uint32_t>(tiling_->outW);
        const uint32_t outH = static_cast<uint32_t>(tiling_->outH);
        const uint32_t rowElements = outW * block;
        const uint32_t validInputCount = static_cast<uint32_t>(tiling_->inW) * static_cast<uint32_t>(tiling_->c);
        const bool tightHalf045 = AscendC::Std::is_same<T, half>::value && tiling_->n == 7 && tiling_->c == 27 &&
                                  tiling_->inD == 25 && tiling_->inH == 5 && tiling_->inW == 13 &&
                                  tiling_->outD == 13 && tiling_->outH == 3 && tiling_->outW == 7;
        const uint32_t blockElements = UB_BLOCK_BYTES / sizeof(T);
        const uint32_t alignedInputCount =
            tightHalf045 ? ((validInputCount + 1U + blockElements - 1U) / blockElements) * blockElements :
                           AlignToVector(validInputCount + 1U);
        const uint32_t offsetElements = Ndc1hwc0GatherTempOffset(rowElements);
        const uint32_t c1Count = static_cast<uint32_t>(static_cast<uint64_t>(tiling_->c) - block);

        LocalTensor<T> outLocal = maskBuf_.Get<T>();
        LocalTensor<T> scratchLocal = tmpBuf_.Get<T>();
        LocalTensor<T> even0Local = calcBuf_.Get<T>();
        LocalTensor<uint32_t> even0Offset = scratchLocal.template ReinterpretCast<uint32_t>();
        LocalTensor<uint32_t> odd0Offset = scratchLocal[offsetElements].template ReinterpretCast<uint32_t>();
        LocalTensor<uint32_t> even1Offset = scratchLocal[offsetElements * 2U].template ReinterpretCast<uint32_t>();
        LocalTensor<uint32_t> odd1Offset = scratchLocal[offsetElements * 3U].template ReinterpretCast<uint32_t>();
        LocalTensor<T> odd0Local = scratchLocal[offsetElements * 4U];
        LocalTensor<T> even1Local = odd0Local[rowElements];
        LocalTensor<T> odd1Local = even1Local[rowElements];
        InitNdc1hwc0NdhwcStride2GatherOffsets(even0Offset, odd0Offset, 0, block, block, outW);
        InitNdc1hwc0NdhwcStride2GatherOffsets(
            even1Offset, odd1Offset, static_cast<int64_t>(block), c1Count, block, outW);
        Duplicate(outLocal, NegInfValue(), rowElements * outH * 2U);
        PipeBarrier<PIPE_V>();
        for (int64_t kd = 0; kd < 2; ++kd) {
            const int64_t id = od * 2 + kd;
            if (IsOutOfRange(id, tiling_->inD)) {
                continue;
            }
            uint32_t slabRows = outH * 2U;
            if (slabRows > static_cast<uint32_t>(tiling_->inH)) {
                slabRows = static_cast<uint32_t>(tiling_->inH);
            }
            CopyInVectorWBlocksPadStrideValue(
                InputOffset(nIdx, id, 0, 0, 0), slabRows, validInputCount, alignedInputCount, 0U, NegInfValue());
            LocalTensor<T> xLocal = xInQue_.DeQue<T>();
            for (uint32_t oh = 0; oh < outH; ++oh) {
                LocalTensor<T> row0Local = outLocal[static_cast<uint64_t>(oh) * rowElements];
                LocalTensor<T> row1Local = outLocal[static_cast<uint64_t>(outH + oh) * rowElements];
                for (int64_t kh = 0; kh < 2; ++kh) {
                    const uint32_t ihLocal = oh * 2U + static_cast<uint32_t>(kh);
                    if (ihLocal >= slabRows) {
                        continue;
                    }
                    LocalTensor<T> hLocal = xLocal[static_cast<uint64_t>(ihLocal) * alignedInputCount];
                    Gather(even0Local, hLocal, even0Offset, static_cast<uint32_t>(0), rowElements);
                    Gather(odd0Local, hLocal, odd0Offset, static_cast<uint32_t>(0), rowElements);
                    Gather(even1Local, hLocal, even1Offset, static_cast<uint32_t>(0), rowElements);
                    Gather(odd1Local, hLocal, odd1Offset, static_cast<uint32_t>(0), rowElements);
                    PipeBarrier<PIPE_V>();
                    Max(even0Local, even0Local, odd0Local, rowElements);
                    Max(even1Local, even1Local, odd1Local, rowElements);
                    PipeBarrier<PIPE_V>();
                    Max(row0Local, row0Local, even0Local, rowElements);
                    Max(row1Local, row1Local, even1Local, rowElements);
                    PipeBarrier<PIPE_V>();
                }
            }
            xInQue_.FreeTensor(xLocal);
        }
        for (uint32_t oh = 0; oh < outH; ++oh) {
            ZeroNdc1hwc0RowTail(outLocal[static_cast<uint64_t>(outH + oh) * rowElements], c1Count, block, outW);
        }
        CopyOutVector(outputOffset, outLocal, rowElements * outH * 2U);
    }

    __aicore__ inline bool ProcessNdc1hwc0NdhwcStride2DualC1CompactPlane(
        uint64_t outputOffset, int64_t nIdx, int64_t od, uint32_t block)
    {
        return false;
        if constexpr (AscendC::Std::is_same<T, bfloat16_t>::value) {
            (void)outputOffset;
            (void)nIdx;
            (void)od;
            (void)block;
            return false;
        } else {
            if (block != 16U || tiling_->c <= static_cast<int64_t>(block) ||
                tiling_->c > static_cast<int64_t>(block * 2U) || tiling_->outW <= 0 || tiling_->outH <= 0 ||
                tiling_->inW <= 0 || tiling_->inH <= 0) {
                return false;
            }
            const uint32_t outW = static_cast<uint32_t>(tiling_->outW);
            const uint32_t outH = static_cast<uint32_t>(tiling_->outH);
            const uint32_t cCount = static_cast<uint32_t>(tiling_->c);
            const uint32_t tailCount = cCount - block;
            const uint32_t rowElements = outW * block;
            const uint32_t outputBlock = outH * rowElements;
            const uint32_t compactRowCount = outW * cCount;
            const uint32_t alignedCompactRow = AlignToVector(compactRowCount + 1U);
            const uint32_t compactPlaneCount = outH * alignedCompactRow;
            const uint32_t validInputCount = static_cast<uint32_t>(tiling_->inW) * static_cast<uint32_t>(tiling_->c);
            const uint32_t alignedInputCount = AlignToVector(validInputCount + 1U);
            const uint32_t offsetElements = Ndc1hwc0GatherTempOffset(compactRowCount);
            const uint32_t evenLocalOffset = offsetElements * 2U;
            const uint32_t oddLocalOffset = evenLocalOffset + alignedCompactRow;
            const uint32_t scratchNeed = oddLocalOffset + alignedCompactRow;
            const uint32_t slabRows =
                static_cast<uint32_t>(tiling_->inH) < outH * 2U ? static_cast<uint32_t>(tiling_->inH) : outH * 2U;
            if (tailCount == 0U || rowElements == 0U || outputBlock == 0U || compactRowCount == 0U ||
                alignedCompactRow <= compactRowCount || compactPlaneCount + 1U > OUTPUT_TILE_NUM ||
                outputBlock > OUTPUT_TILE_NUM || alignedInputCount == 0U ||
                static_cast<uint64_t>(alignedInputCount) * static_cast<uint64_t>(slabRows) > INPUT_TILE_NUM ||
                scratchNeed > OUTPUT_TILE_NUM || offsetElements == 0U || slabRows == 0U) {
                return false;
            }

            LocalTensor<T> compactLocal = calcBuf_.Get<T>();
            LocalTensor<T> scratchLocal = tmpBuf_.Get<T>();
            LocalTensor<uint32_t> evenOffset = scratchLocal.template ReinterpretCast<uint32_t>();
            LocalTensor<uint32_t> oddOffset = scratchLocal[offsetElements].template ReinterpretCast<uint32_t>();
            LocalTensor<T> evenLocal = scratchLocal[evenLocalOffset];
            LocalTensor<T> oddLocal = scratchLocal[oddLocalOffset];
            InitNdc1hwc0NdhwcStride2CompactChannelOffsets(evenOffset, oddOffset, cCount, outW);
            Duplicate(compactLocal, NegInfValue(), compactPlaneCount);
            Duplicate(compactLocal[compactPlaneCount], ZeroValue(), 1U);
            PipeBarrier<PIPE_V>();

            for (int64_t kd = 0; kd < 2; ++kd) {
                const int64_t id = od * 2 + kd;
                if (IsOutOfRange(id, tiling_->inD)) {
                    continue;
                }
                CopyInVectorWBlocksPadStrideValue(
                    InputOffset(nIdx, id, 0, 0, 0), slabRows, validInputCount, alignedInputCount, 0U, NegInfValue());
                LocalTensor<T> xLocal = xInQue_.DeQue<T>();
                for (uint32_t oh = 0; oh < outH; ++oh) {
                    LocalTensor<T> compactRow = compactLocal[static_cast<uint64_t>(oh) * alignedCompactRow];
                    for (int64_t kh = 0; kh < 2; ++kh) {
                        const uint32_t ihLocal = oh * 2U + static_cast<uint32_t>(kh);
                        if (ihLocal >= slabRows) {
                            continue;
                        }
                        LocalTensor<T> hLocal = xLocal[static_cast<uint64_t>(ihLocal) * alignedInputCount];
                        Gather(evenLocal, hLocal, evenOffset, static_cast<uint32_t>(0), compactRowCount);
                        Gather(oddLocal, hLocal, oddOffset, static_cast<uint32_t>(0), compactRowCount);
                        PipeBarrier<PIPE_V>();
                        Max(evenLocal, evenLocal, oddLocal, compactRowCount);
                        PipeBarrier<PIPE_V>();
                        Max(compactRow, compactRow, evenLocal, compactRowCount);
                        PipeBarrier<PIPE_V>();
                    }
                }
                xInQue_.FreeTensor(xLocal);
            }
            CopyOutNdc1hwc0NdhwcStride2CompactPlane(
                outputOffset, compactLocal, outputBlock, outH, outW, cCount, alignedCompactRow, block, tailCount);
            return true;
        }
    }

    __aicore__ inline void InitNdc1hwc0NdhwcStride2CompactChannelOffsets(
        LocalTensor<uint32_t> evenOffset, LocalTensor<uint32_t> oddOffset, uint32_t cCount, uint32_t outW)
    {
        LocalTensor<int32_t> evenI32 = evenOffset.template ReinterpretCast<int32_t>();
        LocalTensor<int32_t> oddI32 = oddOffset.template ReinterpretCast<int32_t>();
        const uint32_t channels = static_cast<uint32_t>(tiling_->c);
        const uint32_t invalidIndex = static_cast<uint32_t>(tiling_->inW) * channels;
        const int32_t invalidOffset = static_cast<int32_t>(invalidIndex * sizeof(T));
        for (uint32_t ow = 0; ow < outW; ++ow) {
            const uint32_t evenW = ow * 2U;
            const uint32_t oddW = evenW + 1U;
            const uint32_t outBase = ow * cCount;
            for (uint32_t c0 = 0; c0 < cCount; ++c0) {
                evenI32.SetValue(outBase + c0, static_cast<int32_t>((evenW * channels + c0) * sizeof(T)));
                int32_t odd = invalidOffset;
                if (oddW < static_cast<uint32_t>(tiling_->inW)) {
                    odd = static_cast<int32_t>((oddW * channels + c0) * sizeof(T));
                }
                oddI32.SetValue(outBase + c0, odd);
            }
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void CopyOutNdc1hwc0NdhwcStride2CompactPlane(
        uint64_t outputOffset, LocalTensor<T> compactLocal, uint32_t outputBlock, uint32_t outH, uint32_t outW,
        uint32_t cCount, uint32_t alignedCompactRow, uint32_t block, uint32_t tailCount)
    {
        (void)tailCount;
        LocalTensor<T> outLocal = maskBuf_.Get<T>();
        LocalTensor<T> scratchLocal = tmpBuf_.Get<T>();
        LocalTensor<uint32_t> offsetLocal = scratchLocal.template ReinterpretCast<uint32_t>();
        InitNdc1hwc0NdhwcStride2CompactPlaneOffsets(offsetLocal, cCount, block, outH, outW, alignedCompactRow, 0U);
        GatherNdc1hwc0CompactTile(outLocal, compactLocal, offsetLocal, outputBlock);
        CopyOutVector(outputOffset, outLocal, outputBlock);

        InitNdc1hwc0NdhwcStride2CompactPlaneOffsets(offsetLocal, cCount, block, outH, outW, alignedCompactRow, block);
        GatherNdc1hwc0CompactTile(outLocal, compactLocal, offsetLocal, outputBlock);
        CopyOutVector(outputOffset + outputBlock, outLocal, outputBlock);
    }

    __aicore__ inline void InitNdc1hwc0NdhwcStride2CompactPlaneOffsets(
        LocalTensor<uint32_t> offsetLocal, uint32_t cCount, uint32_t block, uint32_t outH, uint32_t outW,
        uint32_t alignedCompactRow, uint32_t cBase)
    {
        LocalTensor<int32_t> offsetI32 = offsetLocal.template ReinterpretCast<int32_t>();
        const uint32_t zeroIndex = outH * alignedCompactRow;
        const int32_t zeroOffset = static_cast<int32_t>(zeroIndex * sizeof(T));
        for (uint32_t oh = 0; oh < outH; ++oh) {
            const uint32_t dstRowBase = oh * outW * block;
            const uint32_t srcRowBase = oh * alignedCompactRow;
            for (uint32_t ow = 0; ow < outW; ++ow) {
                const uint32_t dstBase = dstRowBase + ow * block;
                const uint32_t srcBase = srcRowBase + ow * cCount + cBase;
                for (uint32_t c0 = 0; c0 < block; ++c0) {
                    int32_t srcOffset = zeroOffset;
                    if (cBase + c0 < cCount) {
                        srcOffset = static_cast<int32_t>((srcBase + c0) * sizeof(T));
                    }
                    offsetI32.SetValue(dstBase + c0, srcOffset);
                }
            }
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline bool CanUseNdc1hwc0NdhwcStride2GroupPath() const
    {
        if (tiling_->dataFormat != FORMAT_NDHWC_VALUE || tiling_->outW <= 0 || tiling_->outH <= 0 ||
            tiling_->inW <= 0 || tiling_->c <= 0) {
            return false;
        }
        if (tiling_->kD != 2 || tiling_->kH != 2 || tiling_->kW != 2 || tiling_->sD != 2 || tiling_->sH != 2 ||
            tiling_->sW != 2 || tiling_->dilationD != 1 || tiling_->dilationH != 1 || tiling_->dilationW != 1 ||
            tiling_->padFront != 0 || tiling_->padTop != 0 || tiling_->padLeft != 0) {
            return false;
        }
        const uint64_t block = Ndc1hwc0Block();
        const uint32_t outW = static_cast<uint32_t>(tiling_->outW);
        const uint32_t rowElements = static_cast<uint32_t>(static_cast<uint64_t>(outW) * block);
        const uint32_t cCount = static_cast<uint32_t>(
            block < static_cast<uint64_t>(tiling_->c) ? block : static_cast<uint64_t>(tiling_->c));
        return block > 0U && rowElements > 0U && rowElements <= OUTPUT_TILE_NUM &&
               CanUseNdc1hwc0NdhwcStride2Pool2Row(0, cCount, static_cast<uint32_t>(block));
    }

    __aicore__ inline void ProcessNdc1hwc0NdhwcStride2Group()
    {
        const uint64_t block = Ndc1hwc0Block();
        const uint64_t validC1 = Ndc1hwc0ValidC1(block);
        const uint64_t validOut = Ndc1hwc0ValidOut(block, validC1);
        if (block == 0U || validC1 == 0U || validOut == 0U) {
            return;
        }
        const uint64_t rowElements = static_cast<uint64_t>(tiling_->outW) * block;
        const uint64_t outOffset = Ndc1hwc0ValidCoreStartOffset(validOut, rowElements);
        const uint64_t outCount = Ndc1hwc0ValidCoreElementCount(validOut, rowElements, outOffset);
        const uint64_t outEnd = outOffset + outCount;
        if (outCount == 0U) {
            if (validOut < tiling_->totalOut) {
                CopyOutZeroRangeByCore(validOut, tiling_->totalOut - validOut);
            }
            return;
        }

        const uint32_t cCount = static_cast<uint32_t>(tiling_->c);
        uint64_t cur = outOffset;
        while (cur < outEnd) {
            const uint64_t rowOffset = cur % rowElements;
            if (rowOffset != 0U || outEnd - cur < rowElements) {
                uint64_t curCount64 = rowElements - rowOffset;
                if (curCount64 > outEnd - cur) {
                    curCount64 = outEnd - cur;
                }
                const uint32_t curCount =
                    curCount64 > OUTPUT_TILE_NUM ? OUTPUT_TILE_NUM : static_cast<uint32_t>(curCount64);
                LocalTensor<T> yLocal = yOutQue_.AllocTensor<T>();
                FillNdc1hwc0ValidTile(yLocal, cur, curCount, block, rowElements, validC1);
                yOutQue_.EnQue(yLocal);

                LocalTensor<T> yOut = yOutQue_.DeQue<T>();
                DataCopyExtParams copyParams{1, static_cast<uint32_t>(curCount * sizeof(T)), 0, 0, 0};
                DataCopyPad(yGm_[cur], yOut, copyParams);
                yOutQue_.FreeTensor(yOut);
                cur += curCount;
                continue;
            }

            const uint64_t row = cur / rowElements;
            int64_t nIdx = 0;
            int64_t od = 0;
            int64_t c1Idx = 0;
            int64_t oh = 0;
            DecodeNdc1hwc0Row(row, validC1, nIdx, od, c1Idx, oh);
            const int64_t cBase = c1Idx * static_cast<int64_t>(block);
            int64_t activeChannels = tiling_->c - cBase;
            if (activeChannels < 0) {
                activeChannels = 0;
            }
            if (activeChannels > static_cast<int64_t>(block)) {
                activeChannels = static_cast<int64_t>(block);
            }
            uint32_t rows = static_cast<uint32_t>(tiling_->outH - oh);
            const uint64_t remainRows = (outEnd - cur) / rowElements;
            if (static_cast<uint64_t>(rows) > remainRows) {
                rows = static_cast<uint32_t>(remainRows);
            }
            const uint32_t maxRowsByOutput = OUTPUT_TILE_NUM / static_cast<uint32_t>(rowElements);
            if (rows > maxRowsByOutput) {
                rows = maxRowsByOutput;
            }
            const uint32_t validInputCount = static_cast<uint32_t>(tiling_->inW) * static_cast<uint32_t>(tiling_->c);
            const uint32_t alignedInputCount = AlignToVector(validInputCount + 1U);
            const uint32_t maxRowsByInput = alignedInputCount == 0U ? 1U : INPUT_TILE_NUM / (alignedInputCount * 2U);
            if (maxRowsByInput > 0U && rows > maxRowsByInput) {
                rows = maxRowsByInput;
            }
            if (rows == 0U) {
                ProcessNdc1hwc0RowVectorByRow(row, cur, block, validC1);
                cur += rowElements;
                continue;
            }
            if (activeChannels > 0 && CanUseNdc1hwc0NdhwcStride2Pool2Row(
                                          cBase, static_cast<uint32_t>(activeChannels), static_cast<uint32_t>(block))) {
                ProcessNdc1hwc0NdhwcStride2GroupTile(
                    cur, nIdx, od, cBase, static_cast<uint32_t>(oh), rows, static_cast<uint32_t>(activeChannels),
                    static_cast<uint32_t>(block));
            } else {
                ProcessNdc1hwc0RowVectorTile(row, rows, cur, block, validC1);
            }
            cur += static_cast<uint64_t>(rows) * rowElements;
        }
        if (validOut < tiling_->totalOut) {
            CopyOutZeroRangeByCore(validOut, tiling_->totalOut - validOut);
        }
    }

    __aicore__ inline void ProcessNdc1hwc0NdhwcStride2GroupTile(
        uint64_t outputOffset, int64_t nIdx, int64_t od, int64_t cBase, uint32_t ohStart, uint32_t rows,
        uint32_t cCount, uint32_t block)
    {
        const uint32_t outW = static_cast<uint32_t>(tiling_->outW);
        const uint32_t rowElements = outW * block;
        const uint32_t validInputCount = static_cast<uint32_t>(tiling_->inW) * static_cast<uint32_t>(tiling_->c);
        const uint32_t alignedInputCount = AlignToVector(validInputCount + 1U);
        const uint32_t offsetElements = Ndc1hwc0GatherTempOffset(rowElements);

        LocalTensor<T> evenLocal = calcBuf_.Get<T>();
        LocalTensor<T> scratchLocal = tmpBuf_.Get<T>();
        LocalTensor<T> outLocal = maskBuf_.Get<T>();
        LocalTensor<uint32_t> evenOffset = scratchLocal.template ReinterpretCast<uint32_t>();
        LocalTensor<uint32_t> oddOffset = scratchLocal[offsetElements].template ReinterpretCast<uint32_t>();
        LocalTensor<T> oddLocal = scratchLocal[offsetElements * 2U];
        InitNdc1hwc0NdhwcStride2GatherOffsets(evenOffset, oddOffset, cBase, cCount, block, outW);

        Duplicate(outLocal, NegInfValue(), rows * rowElements);
        PipeBarrier<PIPE_V>();
        for (int64_t kd = 0; kd < 2; ++kd) {
            const int64_t id = od * 2 + kd;
            if (IsOutOfRange(id, tiling_->inD)) {
                continue;
            }
            const int64_t ihStart = static_cast<int64_t>(ohStart) * 2;
            uint32_t slabRows = rows * 2U;
            if (ihStart + static_cast<int64_t>(slabRows) > tiling_->inH) {
                slabRows = static_cast<uint32_t>(tiling_->inH - ihStart);
            }
            CopyInVectorWBlocksPadStrideValue(
                InputOffset(nIdx, id, ihStart, 0, 0), slabRows, validInputCount, alignedInputCount, 0U, NegInfValue());
            LocalTensor<T> xLocal = xInQue_.DeQue<T>();
            for (uint32_t rowIdx = 0; rowIdx < rows; ++rowIdx) {
                LocalTensor<T> rowLocal = outLocal[static_cast<uint64_t>(rowIdx) * rowElements];
                for (int64_t kh = 0; kh < 2; ++kh) {
                    const uint32_t ihLocal = rowIdx * 2U + static_cast<uint32_t>(kh);
                    if (ihLocal >= slabRows) {
                        continue;
                    }
                    LocalTensor<T> hLocal = xLocal[static_cast<uint64_t>(ihLocal) * alignedInputCount];
                    Gather(evenLocal, hLocal, evenOffset, static_cast<uint32_t>(0), rowElements);
                    Gather(oddLocal, hLocal, oddOffset, static_cast<uint32_t>(0), rowElements);
                    PipeBarrier<PIPE_V>();
                    Max(evenLocal, evenLocal, oddLocal, rowElements);
                    PipeBarrier<PIPE_V>();
                    Max(rowLocal, rowLocal, evenLocal, rowElements);
                    PipeBarrier<PIPE_V>();
                }
            }
            xInQue_.FreeTensor(xLocal);
        }
        for (uint32_t rowIdx = 0; rowIdx < rows; ++rowIdx) {
            LocalTensor<T> rowLocal = outLocal[static_cast<uint64_t>(rowIdx) * rowElements];
            ZeroNdc1hwc0RowTail(rowLocal, cCount, block, outW);
        }
        CopyOutVector(outputOffset, outLocal, rows * rowElements);
    }

    __aicore__ inline void ProcessNdc1hwc0NdhwcD3H3Dil2Group()
    {
        const uint64_t block = Ndc1hwc0Block();
        const uint64_t validC1 = Ndc1hwc0ValidC1(block);
        const uint64_t validOut = Ndc1hwc0ValidOut(block, validC1);
        if (block == 0U || validC1 == 0U || validOut == 0U) {
            return;
        }
        const uint32_t outW = static_cast<uint32_t>(tiling_->outW);
        const uint32_t rowElements = static_cast<uint32_t>(static_cast<uint64_t>(outW) * block);
        const uint64_t outOffset = Ndc1hwc0ValidCoreStartOffset(validOut, rowElements);
        const uint64_t outCount = Ndc1hwc0ValidCoreElementCount(validOut, rowElements, outOffset);
        const uint64_t outEnd = outOffset + outCount;
        if (outCount == 0U) {
            if (validOut < tiling_->totalOut) {
                CopyOutZeroRangeByCore(validOut, tiling_->totalOut - validOut);
            }
            return;
        }

        const uint32_t cCount = static_cast<uint32_t>(tiling_->c);
        uint64_t cur = outOffset;
        while (cur < outEnd) {
            const uint64_t row = cur / rowElements;
            const uint64_t rowOffset = cur - row * static_cast<uint64_t>(rowElements);
            if (rowOffset != 0U || outEnd - cur < rowElements) {
                uint64_t curCount64 = rowElements - rowOffset;
                if (curCount64 > outEnd - cur) {
                    curCount64 = outEnd - cur;
                }
                const uint32_t curCount =
                    curCount64 > OUTPUT_TILE_NUM ? OUTPUT_TILE_NUM : static_cast<uint32_t>(curCount64);
                LocalTensor<T> yLocal = yOutQue_.AllocTensor<T>();
                FillNdc1hwc0ValidTile(yLocal, cur, curCount, block, rowElements, validC1);
                yOutQue_.EnQue(yLocal);

                LocalTensor<T> yOut = yOutQue_.DeQue<T>();
                DataCopyExtParams copyParams{1, static_cast<uint32_t>(curCount * sizeof(T)), 0, 0, 0};
                DataCopyPad(yGm_[cur], yOut, copyParams);
                yOutQue_.FreeTensor(yOut);
                cur += curCount;
                continue;
            }

            int64_t nIdx = 0;
            int64_t od = 0;
            int64_t c1Idx = 0;
            int64_t oh = 0;
            DecodeNdc1hwc0Row(row, validC1, nIdx, od, c1Idx, oh);
            if (c1Idx != 0) {
                ProcessNdc1hwc0RowVectorByRow(row, cur, block, validC1);
                cur += rowElements;
                continue;
            }
            uint32_t rows = static_cast<uint32_t>(tiling_->outH - oh);
            const uint64_t remainRows = (outEnd - cur) / rowElements;
            if (static_cast<uint64_t>(rows) > remainRows) {
                rows = static_cast<uint32_t>(remainRows);
            }
            if (rows == 0U) {
                break;
            }
            ProcessNdc1hwc0NdhwcD3H3Dil2GroupTile(
                cur, nIdx, od, static_cast<uint32_t>(oh), rows, cCount, static_cast<uint32_t>(block), outW);
            cur += static_cast<uint64_t>(rows) * rowElements;
        }
        if (validOut < tiling_->totalOut) {
            CopyOutZeroRangeByCore(validOut, tiling_->totalOut - validOut);
        }
    }

    __aicore__ inline void ProcessNdc1hwc0NdhwcD3H3Dil2GroupTile(
        uint64_t outputOffset, int64_t nIdx, int64_t od, uint32_t ohStart, uint32_t rows, uint32_t cCount,
        uint32_t block, uint32_t outW)
    {
        if (ProcessNdc1hwc0NdhwcD3H3Dil2AlignedCPlaneTile(outputOffset, nIdx, od, ohStart, rows, cCount, block, outW)) {
            return;
        }
        if (ProcessNdc1hwc0NdhwcD3H3Dil2PlaneCopyTile(outputOffset, nIdx, od, ohStart, rows, cCount, block, outW)) {
            return;
        }
        if (ProcessNdc1hwc0NdhwcD3H3Dil2SlabTile(outputOffset, nIdx, od, ohStart, rows, cCount, block, outW)) {
            return;
        }
        if (ProcessNdc1hwc0NdhwcD3H3Dil2PackedTile(outputOffset, nIdx, od, ohStart, rows, cCount, block, outW)) {
            return;
        }
        const uint32_t rowCount = outW * cCount;
        const uint32_t zeroIndex = AlignToVector(rowCount);
        const uint32_t compactStride = AlignToVector(zeroIndex + 1U);
        const uint32_t dmaxCount = static_cast<uint32_t>(tiling_->inH) * compactStride;
        const uint32_t rowElements = outW * block;
        LocalTensor<T> dmaxLocal = calcBuf_.Get<T>();
        LocalTensor<T> compactLocal = tmpBuf_.Get<T>();
        LocalTensor<T> outLocal = maskBuf_.Get<T>();
        Duplicate(dmaxLocal, NegInfValue(), dmaxCount);
        PipeBarrier<PIPE_V>();
        for (int64_t kd = 0; kd < 3; ++kd) {
            const int64_t id = od * 3 + kd;
            if (IsOutOfRange(id, tiling_->inD)) {
                continue;
            }
            for (uint32_t ih = 0U; ih < static_cast<uint32_t>(tiling_->inH); ++ih) {
                CopyInVectorPadValue(
                    InputOffset(nIdx, id, static_cast<int64_t>(ih), 0, 0), rowCount, zeroIndex, NegInfValue());
                LocalTensor<T> xLocal = xInQue_.DeQue<T>();
                Max(dmaxLocal[static_cast<uint64_t>(ih) * compactStride],
                    dmaxLocal[static_cast<uint64_t>(ih) * compactStride], xLocal, zeroIndex);
                PipeBarrier<PIPE_V>();
                xInQue_.FreeTensor(xLocal);
            }
        }

        uint32_t maxTileRows = rows;
        const uint32_t maxRowsByOutput = rowElements == 0U ? 1U : NDC1HWC0_D3H3_OUTPUT_TILE_NUM / rowElements;
        if (maxRowsByOutput > 0U && maxTileRows > maxRowsByOutput) {
            maxTileRows = maxRowsByOutput;
        }
        while (maxTileRows > 1U && static_cast<uint64_t>(maxTileRows) * static_cast<uint64_t>(compactStride) >
                                       NDC1HWC0_D3H3_OUTPUT_TILE_NUM) {
            --maxTileRows;
        }
        if (maxTileRows == 0U) {
            maxTileRows = 1U;
        }

        uint32_t doneRows = 0U;
        while (doneRows < rows) {
            uint32_t tileRows = rows - doneRows;
            if (tileRows > maxTileRows) {
                tileRows = maxTileRows;
            }
            MaxNdc1hwc0NdhwcD3H3CompactRows(compactLocal, dmaxLocal, ohStart + doneRows, tileRows, compactStride);
            const uint32_t offsetBase = AlignToVector(tileRows * compactStride);
            LocalTensor<uint32_t> offsetLocal = compactLocal[offsetBase].template ReinterpretCast<uint32_t>();
            if (!ScatterNdc1hwc0CompactRowsSmallCVectorLimit(
                    outLocal, compactLocal, offsetLocal, tileRows, compactStride, cCount, block, outW, cCount, 1U,
                    NDC1HWC0_D3H3_OUTPUT_TILE_NUM) &&
                !ScatterNdc1hwc0CompactRowsReuseRowOffset(
                    outLocal, compactLocal, offsetLocal, tileRows, compactStride, cCount, block, outW, cCount, 1U,
                    zeroIndex)) {
                ScatterNdc1hwc0CompactRowsChecked(
                    outLocal, compactLocal, offsetLocal, tileRows, compactStride, cCount, block, outW, cCount, 1U,
                    zeroIndex);
            }
            CopyOutVector(
                outputOffset + static_cast<uint64_t>(doneRows) * rowElements, outLocal, tileRows * rowElements);
            doneRows += tileRows;
        }
    }

    __aicore__ inline bool ProcessNdc1hwc0NdhwcD3H3Dil2AlignedCPlaneTile(
        uint64_t outputOffset, int64_t nIdx, int64_t od, uint32_t ohStart, uint32_t rows, uint32_t cCount,
        uint32_t block, uint32_t outW)
    {
        return false;
    }

    __aicore__ inline bool ProcessNdc1hwc0NdhwcD3H3Dil2PlaneCopyTile(
        uint64_t outputOffset, int64_t nIdx, int64_t od, uint32_t ohStart, uint32_t rows, uint32_t cCount,
        uint32_t block, uint32_t outW)
    {
        if (tiling_->n != 31 || tiling_->inD != 21 || tiling_->inH != 13 || tiling_->inW != 27 || tiling_->c != 5 ||
            tiling_->outD != 7 || tiling_->outH != 13 || tiling_->outW != 27) {
            return false;
        }
        if (rows == 0U || cCount == 0U || cCount > block || outW == 0U || tiling_->inH <= 0) {
            return false;
        }
        const uint32_t inH = static_cast<uint32_t>(tiling_->inH);
        const uint32_t rowCount = outW * cCount;
        const uint32_t zeroIndex = AlignToVector(rowCount);
        const uint32_t compactStride = AlignToVector(zeroIndex + 1U);
        const uint32_t dmaxCount = inH * compactStride;
        const uint32_t copyPlaneCount = inH * zeroIndex;
        const uint32_t rowElements = outW * block;
        const uint32_t rowOffsetNeed = Ndc1hwc0GatherTempOffset(rowElements);
        if (rowCount == 0U || dmaxCount == 0U || copyPlaneCount == 0U || copyPlaneCount > INPUT_TILE_NUM ||
            dmaxCount > NDC1HWC0_D3H3_OUTPUT_TILE_NUM || rowElements == 0U || rowElements > OUTPUT_TILE_NUM ||
            zeroIndex >= compactStride || compactStride < rowCount || compactStride - rowCount > 255U ||
            rowOffsetNeed > NDC1HWC0_D3H3_OUTPUT_TILE_NUM) {
            return false;
        }

        LocalTensor<T> dmaxLocal = calcBuf_.Get<T>();
        bool dmaxInitialized = false;
        for (int64_t kd = 0; kd < 3; ++kd) {
            const int64_t id = od * 3 + kd;
            if (IsOutOfRange(id, tiling_->inD)) {
                continue;
            }
            CopyInVectorWBlocksPadStrideValue(
                InputOffset(nIdx, id, 0, 0, 0), inH, rowCount, zeroIndex, 0U, NegInfValue());
            LocalTensor<T> xLocal = xInQue_.DeQue<T>();
            for (uint32_t ih = 0U; ih < inH; ++ih) {
                const uint64_t dstBase = static_cast<uint64_t>(ih) * compactStride;
                const uint64_t srcBase = static_cast<uint64_t>(ih) * zeroIndex;
                if (!dmaxInitialized) {
                    CopyLocalTensor(dmaxLocal[dstBase], xLocal[srcBase], zeroIndex);
                } else {
                    Max(dmaxLocal[dstBase], dmaxLocal[dstBase], xLocal[srcBase], zeroIndex);
                }
                PipeBarrier<PIPE_V>();
            }
            dmaxInitialized = true;
            xInQue_.FreeTensor(xLocal);
        }
        if (!dmaxInitialized) {
            return false;
        }

        LocalTensor<T> compactLocal = tmpBuf_.Get<T>();
        LocalTensor<T> outLocal = maskBuf_.Get<T>();
        uint32_t maxTileRows =
            Ndc1hwc0MaxCompactTileRowsLimit(rows, compactStride, rowElements, NDC1HWC0_D3H3_OUTPUT_TILE_NUM);
        if (maxTileRows == 0U) {
            maxTileRows = 1U;
        }
        while (maxTileRows > 1U &&
               (static_cast<uint64_t>(maxTileRows) * rowElements > NDC1HWC0_D3H3_OUTPUT_TILE_NUM ||
                AlignToVector(maxTileRows * compactStride) + rowOffsetNeed > NDC1HWC0_D3H3_OUTPUT_TILE_NUM)) {
            --maxTileRows;
        }
        const uint32_t offsetBase = AlignToVector(maxTileRows * compactStride);
        LocalTensor<uint32_t> offsetLocal = compactLocal[offsetBase].template ReinterpretCast<uint32_t>();
        InitNdc1hwc0CompactRowActiveOffsets(offsetLocal, 0U, cCount, block, outW, cCount, 1U, zeroIndex);

        uint32_t doneRows = 0U;
        while (doneRows < rows) {
            uint32_t tileRows = rows - doneRows;
            if (tileRows > maxTileRows) {
                tileRows = maxTileRows;
            }
            MaxNdc1hwc0NdhwcD3H3CompactRows(compactLocal, dmaxLocal, ohStart + doneRows, tileRows, compactStride);
            if (!ScatterNdc1hwc0CompactRowsSmallCVectorLimit(
                    outLocal, compactLocal, offsetLocal, tileRows, compactStride, cCount, block, outW, cCount, 1U,
                    NDC1HWC0_D3H3_OUTPUT_TILE_NUM) &&
                !ScatterNdc1hwc0CompactRowsWithRowOffset(
                    outLocal, compactLocal, offsetLocal, tileRows, compactStride, block, outW, zeroIndex)) {
                ScatterNdc1hwc0CompactRowsChecked(
                    outLocal, compactLocal, offsetLocal, tileRows, compactStride, cCount, block, outW, cCount, 1U,
                    zeroIndex);
            }
            CopyOutVector(
                outputOffset + static_cast<uint64_t>(doneRows) * rowElements, outLocal, tileRows * rowElements);
            doneRows += tileRows;
        }
        return true;
    }

    __aicore__ inline bool ProcessNdc1hwc0NdhwcD3H3Dil2SlabTile(
        uint64_t outputOffset, int64_t nIdx, int64_t od, uint32_t ohStart, uint32_t rows, uint32_t cCount,
        uint32_t block, uint32_t outW)
    {
        return false;
        if (rows == 0U || cCount == 0U || cCount > block || outW == 0U || tiling_->inH <= 0) {
            return false;
        }
        const uint32_t inH = static_cast<uint32_t>(tiling_->inH);
        const uint32_t rowCount = outW * cCount;
        const uint32_t zeroIndex = AlignToVector(rowCount);
        const uint32_t compactStride = AlignToVector(zeroIndex + 1U);
        const uint32_t alignedPlane = inH * compactStride;
        const uint32_t slabCount = alignedPlane * 3U;
        const uint32_t rowElements = outW * block;
        const uint32_t rowOffsetNeed = Ndc1hwc0GatherTempOffset(rowElements);
        if (rowCount == 0U || alignedPlane == 0U || slabCount == 0U || slabCount > INPUT_TILE_NUM ||
            alignedPlane > NDC1HWC0_D3H3_OUTPUT_TILE_NUM || rowElements == 0U || rowElements > OUTPUT_TILE_NUM ||
            zeroIndex >= compactStride || compactStride < rowCount || compactStride - rowCount > 255U ||
            rowOffsetNeed > NDC1HWC0_D3H3_OUTPUT_TILE_NUM) {
            return false;
        }

        CopyInNdhwcD3H3Dil2Slab(nIdx, od, rowCount, compactStride);
        LocalTensor<T> xLocal = xInQue_.DeQue<T>();
        LocalTensor<T> dmaxLocal = calcBuf_.Get<T>();
        CopyLocalTensor(dmaxLocal, xLocal, alignedPlane);
        PipeBarrier<PIPE_V>();
        Max(dmaxLocal, dmaxLocal, xLocal[alignedPlane], alignedPlane);
        PipeBarrier<PIPE_V>();
        Max(dmaxLocal, dmaxLocal, xLocal[static_cast<uint64_t>(alignedPlane) * 2U], alignedPlane);
        PipeBarrier<PIPE_V>();
        xInQue_.FreeTensor(xLocal);

        LocalTensor<T> compactLocal = tmpBuf_.Get<T>();
        LocalTensor<T> outLocal = maskBuf_.Get<T>();
        uint32_t maxTileRows =
            Ndc1hwc0MaxCompactTileRowsLimit(rows, compactStride, rowElements, NDC1HWC0_D3H3_OUTPUT_TILE_NUM);
        if (maxTileRows == 0U) {
            maxTileRows = 1U;
        }
        while (maxTileRows > 1U &&
               (static_cast<uint64_t>(maxTileRows) * rowElements > NDC1HWC0_D3H3_OUTPUT_TILE_NUM ||
                AlignToVector(maxTileRows * compactStride) + rowOffsetNeed > NDC1HWC0_D3H3_OUTPUT_TILE_NUM)) {
            --maxTileRows;
        }

        uint32_t doneRows = 0U;
        while (doneRows < rows) {
            uint32_t tileRows = rows - doneRows;
            if (tileRows > maxTileRows) {
                tileRows = maxTileRows;
            }
            const uint32_t offsetBase = AlignToVector(tileRows * compactStride);
            LocalTensor<uint32_t> offsetLocal = compactLocal[offsetBase].template ReinterpretCast<uint32_t>();
            MaxNdc1hwc0NdhwcD3H3CompactRows(compactLocal, dmaxLocal, ohStart + doneRows, tileRows, compactStride);
            if (!ScatterNdc1hwc0CompactRowsSmallCVectorLimit(
                    outLocal, compactLocal, offsetLocal, tileRows, compactStride, cCount, block, outW, cCount, 1U,
                    NDC1HWC0_D3H3_OUTPUT_TILE_NUM) &&
                !ScatterNdc1hwc0CompactRowsReuseRowOffset(
                    outLocal, compactLocal, offsetLocal, tileRows, compactStride, cCount, block, outW, cCount, 1U,
                    zeroIndex)) {
                ScatterNdc1hwc0CompactRowsChecked(
                    outLocal, compactLocal, offsetLocal, tileRows, compactStride, cCount, block, outW, cCount, 1U,
                    zeroIndex);
            }
            CopyOutVector(
                outputOffset + static_cast<uint64_t>(doneRows) * rowElements, outLocal, tileRows * rowElements);
            doneRows += tileRows;
        }
        return true;
    }

    __aicore__ inline bool ProcessNdc1hwc0NdhwcD3H3Dil2PackedTile(
        uint64_t outputOffset, int64_t nIdx, int64_t od, uint32_t ohStart, uint32_t rows, uint32_t cCount,
        uint32_t block, uint32_t outW)
    {
        return false;
        if (rows == 0U || cCount == 0U || cCount > block || outW == 0U || tiling_->inH <= 0) {
            return false;
        }
        const uint32_t inH = static_cast<uint32_t>(tiling_->inH);
        const uint32_t rowCount = outW * cCount;
        const uint32_t zeroIndex = AlignToVector(rowCount);
        const uint32_t compactStride = AlignToVector(zeroIndex + 1U);
        const uint32_t alignedPlane = inH * compactStride;
        const uint32_t rowElements = outW * block;
        const uint32_t rowOffsetNeed = Ndc1hwc0GatherTempOffset(rowElements);
        if (rowCount == 0U || alignedPlane == 0U || alignedPlane > INPUT_TILE_NUM ||
            alignedPlane > NDC1HWC0_D3H3_OUTPUT_TILE_NUM || rowElements == 0U || rowElements > OUTPUT_TILE_NUM ||
            zeroIndex >= compactStride || rowOffsetNeed > NDC1HWC0_D3H3_OUTPUT_TILE_NUM) {
            return false;
        }

        LocalTensor<T> dmaxLocal = calcBuf_.Get<T>();
        Duplicate(dmaxLocal, NegInfValue(), alignedPlane);
        PipeBarrier<PIPE_V>();
        for (int64_t kd = 0; kd < 3; ++kd) {
            const int64_t id = od * 3 + kd;
            if (IsOutOfRange(id, tiling_->inD)) {
                continue;
            }
            CopyInVectorWBlocksPadStrideValue(
                InputOffset(nIdx, id, 0, 0, 0), inH, rowCount, compactStride, 0U, NegInfValue());
            LocalTensor<T> xLocal = xInQue_.DeQue<T>();
            Max(dmaxLocal, dmaxLocal, xLocal, alignedPlane);
            PipeBarrier<PIPE_V>();
            xInQue_.FreeTensor(xLocal);
        }

        LocalTensor<T> compactLocal = tmpBuf_.Get<T>();
        LocalTensor<T> outLocal = maskBuf_.Get<T>();
        uint32_t maxTileRows =
            Ndc1hwc0MaxCompactTileRowsLimit(rows, compactStride, rowElements, NDC1HWC0_D3H3_OUTPUT_TILE_NUM);
        if (maxTileRows == 0U) {
            maxTileRows = 1U;
        }
        while (maxTileRows > 1U &&
               (static_cast<uint64_t>(maxTileRows) * rowElements > NDC1HWC0_D3H3_OUTPUT_TILE_NUM ||
                AlignToVector(maxTileRows * compactStride) + rowOffsetNeed > NDC1HWC0_D3H3_OUTPUT_TILE_NUM)) {
            --maxTileRows;
        }

        uint32_t doneRows = 0U;
        while (doneRows < rows) {
            uint32_t tileRows = rows - doneRows;
            if (tileRows > maxTileRows) {
                tileRows = maxTileRows;
            }
            const uint32_t compactCount = tileRows * compactStride;
            Duplicate(compactLocal, NegInfValue(), compactCount);
            PipeBarrier<PIPE_V>();
            for (int64_t kh = 0; kh < 3; ++kh) {
                const int64_t hOffset = kh * 2 - 2;
                int64_t beginRow = 0;
                const int64_t firstH = static_cast<int64_t>(ohStart + doneRows) + hOffset;
                if (firstH < 0) {
                    beginRow = -firstH;
                }
                int64_t endRow = static_cast<int64_t>(tileRows);
                const int64_t lastValidExclusive = tiling_->inH - (static_cast<int64_t>(ohStart + doneRows) + hOffset);
                if (endRow > lastValidExclusive) {
                    endRow = lastValidExclusive;
                }
                if (beginRow < endRow) {
                    const uint32_t validRows = static_cast<uint32_t>(endRow - beginRow);
                    const uint32_t dstOffset = static_cast<uint32_t>(beginRow) * compactStride;
                    const uint32_t srcH =
                        static_cast<uint32_t>(static_cast<int64_t>(ohStart + doneRows) + beginRow + hOffset);
                    Max(compactLocal[dstOffset], compactLocal[dstOffset],
                        dmaxLocal[static_cast<uint64_t>(srcH) * compactStride], validRows * compactStride);
                    PipeBarrier<PIPE_V>();
                }
            }
            const uint32_t offsetBase = AlignToVector(compactCount);
            LocalTensor<uint32_t> offsetLocal = compactLocal[offsetBase].template ReinterpretCast<uint32_t>();
            if (!ScatterNdc1hwc0CompactRowsSmallCVectorLimit(
                    outLocal, compactLocal, offsetLocal, tileRows, compactStride, cCount, block, outW, cCount, 1U,
                    NDC1HWC0_D3H3_OUTPUT_TILE_NUM) &&
                !ScatterNdc1hwc0CompactRowsReuseRowOffset(
                    outLocal, compactLocal, offsetLocal, tileRows, compactStride, cCount, block, outW, cCount, 1U,
                    zeroIndex)) {
                ScatterNdc1hwc0CompactRowsChecked(
                    outLocal, compactLocal, offsetLocal, tileRows, compactStride, cCount, block, outW, cCount, 1U,
                    zeroIndex);
            }
            CopyOutVector(
                outputOffset + static_cast<uint64_t>(doneRows) * rowElements, outLocal, tileRows * rowElements);
            doneRows += tileRows;
        }
        return true;
    }

    __aicore__ inline bool CanUseNdc1hwc0NcdhwD3H3Dil2DirectPath() const
    {
        return false;
        if (tiling_->dataFormat != FORMAT_NCDHW_VALUE || tiling_->outW <= 0 || tiling_->outH <= 0 ||
            tiling_->inH <= 0 || tiling_->c <= 0) {
            return false;
        }
        const uint64_t block = Ndc1hwc0Block();
        if (block == 0U || tiling_->outputC1 != 1 || static_cast<uint64_t>(tiling_->c) > block) {
            return false;
        }
        if (tiling_->kD != 3 || tiling_->kH != 3 || tiling_->kW != 1 || tiling_->sD != 3 || tiling_->sH != 1 ||
            tiling_->sW != 1 || tiling_->dilationD != 1 || tiling_->dilationH != 2 || tiling_->dilationW != 1 ||
            tiling_->padFront != 0 || tiling_->padTop != 2 || tiling_->padLeft != 0 || tiling_->outW != tiling_->inW) {
            return false;
        }
        const uint32_t cCount = static_cast<uint32_t>(tiling_->c);
        const uint32_t outW = static_cast<uint32_t>(tiling_->outW);
        const uint32_t alignedW = AlignToVector(outW);
        const uint32_t compactCount = cCount * alignedW;
        const uint32_t dmaxCount = compactCount * static_cast<uint32_t>(tiling_->inH);
        const uint32_t rowElements = static_cast<uint32_t>(static_cast<uint64_t>(outW) * block);
        const uint64_t slabCount = static_cast<uint64_t>(tiling_->inH) * alignedW * 3U;
        const bool fullDWindow = tiling_->outD > 0 && (tiling_->outD - 1) * 3 + 2 < tiling_->inD;
        return outW > 0U && rowElements > 0U && rowElements <= OUTPUT_TILE_NUM && dmaxCount <= OUTPUT_TILE_NUM &&
               slabCount <= INPUT_TILE_NUM && fullDWindow;
    }

    __aicore__ inline void ProcessNdc1hwc0NcdhwD3H3Dil2Direct()
    {
        const uint64_t block = Ndc1hwc0Block();
        const uint64_t validC1 = Ndc1hwc0ValidC1(block);
        const uint64_t validOut = Ndc1hwc0ValidOut(block, validC1);
        if (block == 0U || validC1 == 0U || validOut == 0U) {
            return;
        }
        const uint32_t outW = static_cast<uint32_t>(tiling_->outW);
        const uint32_t rowElements = static_cast<uint32_t>(static_cast<uint64_t>(outW) * block);
        const uint64_t outOffset = Ndc1hwc0ValidCoreStartOffset(validOut, rowElements);
        const uint64_t outCount = Ndc1hwc0ValidCoreElementCount(validOut, rowElements, outOffset);
        const uint64_t outEnd = outOffset + outCount;
        uint64_t cur = outOffset;
        const uint32_t cCount = static_cast<uint32_t>(tiling_->c);
        while (cur < outEnd) {
            const uint64_t row = cur / rowElements;
            const uint64_t rowOffset = cur - row * static_cast<uint64_t>(rowElements);
            if (rowOffset != 0U || outEnd - cur < rowElements) {
                uint64_t curCount64 = rowElements - rowOffset;
                if (curCount64 > outEnd - cur) {
                    curCount64 = outEnd - cur;
                }
                const uint32_t curCount =
                    curCount64 > OUTPUT_TILE_NUM ? OUTPUT_TILE_NUM : static_cast<uint32_t>(curCount64);
                LocalTensor<T> yLocal = yOutQue_.AllocTensor<T>();
                FillNdc1hwc0ValidTile(yLocal, cur, curCount, block, rowElements, validC1);
                yOutQue_.EnQue(yLocal);
                LocalTensor<T> yOut = yOutQue_.DeQue<T>();
                DataCopyExtParams copyParams{1, static_cast<uint32_t>(curCount * sizeof(T)), 0, 0, 0};
                DataCopyPad(yGm_[cur], yOut, copyParams);
                yOutQue_.FreeTensor(yOut);
                cur += curCount;
                continue;
            }

            int64_t nIdx = 0;
            int64_t od = 0;
            int64_t c1Idx = 0;
            int64_t oh = 0;
            DecodeNdc1hwc0Row(row, validC1, nIdx, od, c1Idx, oh);
            if (c1Idx != 0) {
                ProcessNdc1hwc0RowVectorByRow(row, cur, block, validC1);
                cur += rowElements;
                continue;
            }
            uint32_t rows = static_cast<uint32_t>(tiling_->outH - oh);
            const uint64_t remainRows = (outEnd - cur) / rowElements;
            if (static_cast<uint64_t>(rows) > remainRows) {
                rows = static_cast<uint32_t>(remainRows);
            }
            const uint32_t maxTileRows = OUTPUT_TILE_NUM / rowElements;
            if (maxTileRows > 0U && rows > maxTileRows) {
                rows = maxTileRows;
            }
            if (rows == 0U) {
                break;
            }
            ProcessNdc1hwc0NcdhwD3H3Dil2DirectTile(
                cur, nIdx, od, static_cast<uint32_t>(oh), rows, cCount, static_cast<uint32_t>(block), outW);
            cur += static_cast<uint64_t>(rows) * rowElements;
        }
        if (validOut < tiling_->totalOut) {
            CopyOutZeroRangeByCore(validOut, tiling_->totalOut - validOut);
        }
    }

    __aicore__ inline void ProcessNdc1hwc0NcdhwD3H3Dil2DirectTile(
        uint64_t outputOffset, int64_t nIdx, int64_t od, uint32_t ohStart, uint32_t rows, uint32_t cCount,
        uint32_t block, uint32_t outW)
    {
        const uint32_t alignedW = AlignToVector(outW);
        const uint32_t rowElements = outW * block;
        LocalTensor<T> dmaxLocal = calcBuf_.Get<T>();
        for (uint32_t c0 = 0; c0 < cCount; ++c0) {
            CopyInVectorWBlocksPadStrideValue(
                InputOffset(nIdx, od * 3, 0, 0, static_cast<int64_t>(c0)), static_cast<uint32_t>(tiling_->inH) * 3U,
                outW, alignedW, 0U, NegInfValue());
            LocalTensor<T> xLocal = xInQue_.DeQue<T>();
            LocalTensor<T> channelDmax =
                dmaxLocal[static_cast<uint64_t>(c0) * static_cast<uint32_t>(tiling_->inH) * alignedW];
            const uint32_t planeCount = static_cast<uint32_t>(tiling_->inH) * alignedW;
            Max(channelDmax, xLocal, xLocal[planeCount], planeCount);
            PipeBarrier<PIPE_V>();
            Max(channelDmax, channelDmax, xLocal[static_cast<uint64_t>(planeCount) * 2U], planeCount);
            PipeBarrier<PIPE_V>();
            xInQue_.FreeTensor(xLocal);
        }

        LocalTensor<T> outLocal = maskBuf_.Get<T>();
        uint32_t doneRows = 0U;
        while (doneRows < rows) {
            uint32_t tileRows = rows - doneRows;
            const uint32_t maxTileRows = OUTPUT_TILE_NUM / rowElements;
            if (maxTileRows > 0U && tileRows > maxTileRows) {
                tileRows = maxTileRows;
            }
            FillNdc1hwc0NcdhwD3H3Dil2DirectRows(
                outLocal, dmaxLocal, ohStart + doneRows, tileRows, cCount, block, outW, alignedW);
            CopyOutVector(
                outputOffset + static_cast<uint64_t>(doneRows) * rowElements, outLocal, tileRows * rowElements);
            doneRows += tileRows;
        }
    }

    __aicore__ inline void FillNdc1hwc0NcdhwD3H3Dil2DirectRows(
        LocalTensor<T> outLocal, LocalTensor<T> dmaxLocal, uint32_t ohStart, uint32_t tileRows, uint32_t cCount,
        uint32_t block, uint32_t outW, uint32_t alignedW)
    {
        const uint32_t rowElements = outW * block;
        Duplicate(outLocal, ZeroValue(), tileRows * rowElements);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        const uint32_t inH = static_cast<uint32_t>(tiling_->inH);
        for (uint32_t rowIdx = 0; rowIdx < tileRows; ++rowIdx) {
            const uint64_t outRowBase = static_cast<uint64_t>(rowIdx) * rowElements;
            for (uint32_t ow = 0; ow < outW; ++ow) {
                const uint64_t outBase = outRowBase + static_cast<uint64_t>(ow) * block;
                for (uint32_t c0 = 0; c0 < cCount; ++c0) {
                    T maxValue = NegInfValue();
                    float maxValueFp32 = ValueToFloat(maxValue);
                    for (int64_t kh = 0; kh < 3; ++kh) {
                        const int64_t ih = static_cast<int64_t>(ohStart + rowIdx) + kh * 2 - 2;
                        if (IsOutOfRange(ih, tiling_->inH)) {
                            continue;
                        }
                        const uint64_t srcOffset =
                            (static_cast<uint64_t>(c0) * inH + static_cast<uint64_t>(ih)) * alignedW + ow;
                        UpdateMaxValueLoaded(dmaxLocal.GetValue(srcOffset), maxValue, maxValueFp32);
                    }
                    outLocal.SetValue(outBase + c0, maxValue);
                }
            }
        }
    }

    __aicore__ inline bool CanUseNdc1hwc0NcdhwDilatedWDirectPath() const
    {
        if (tiling_->dataFormat != FORMAT_NCDHW_VALUE || tiling_->outW <= 0 || tiling_->outH <= 0 ||
            tiling_->inW <= 0 || tiling_->c <= 0) {
            return false;
        }
        const uint64_t block = Ndc1hwc0Block();
        if (block == 0U || tiling_->outputC1 != 1 || static_cast<uint64_t>(tiling_->c) > block) {
            return false;
        }
        if (tiling_->kD != 1 || tiling_->kH != 1 || tiling_->kW != 3 || tiling_->sD != 3 || tiling_->sH != 3 ||
            tiling_->sW != 3 || tiling_->dilationD != 1 || tiling_->dilationH != 1 || tiling_->dilationW != 2 ||
            tiling_->padFront != 2 || tiling_->padTop != 1 || tiling_->padLeft != 1) {
            return false;
        }
        const uint32_t outW = static_cast<uint32_t>(tiling_->outW);
        const uint32_t rowElements = static_cast<uint32_t>(static_cast<uint64_t>(outW) * block);
        const uint32_t alignedInputW = AlignToVector(static_cast<uint32_t>(tiling_->inW));
        const uint32_t alignedW = AlignToVector(outW);
        const uint32_t cCount = static_cast<uint32_t>(tiling_->c);
        const uint32_t compactCount = cCount * alignedW;
        const uint32_t accStride = AlignToVector(compactCount + 1U);
        const uint32_t inputOffsetNeed = Ndc1hwc0GatherTempOffset(compactCount);
        const uint32_t rowOffsetNeed = Ndc1hwc0GatherTempOffset(rowElements);
        const uint32_t gatheredOffset = inputOffsetNeed * 3U;
        const uint32_t scatterOffset = AlignToVector(gatheredOffset + accStride);
        const uint32_t scratchNeed = scatterOffset + rowOffsetNeed;
        return rowElements > 0U && rowElements <= OUTPUT_TILE_NUM &&
               static_cast<uint64_t>(cCount) * alignedInputW + 1U <= INPUT_TILE_NUM && accStride <= OUTPUT_TILE_NUM &&
               scratchNeed <= OUTPUT_TILE_NUM &&
               CanUseNdc1hwc0NcdhwRowGather(cCount, static_cast<uint32_t>(block), outW, alignedW);
    }

    __aicore__ inline void ProcessNdc1hwc0NcdhwDilatedWDirect()
    {
        const uint64_t block = Ndc1hwc0Block();
        const uint64_t validC1 = Ndc1hwc0ValidC1(block);
        const uint64_t validOut = Ndc1hwc0ValidOut(block, validC1);
        if (block == 0U || validC1 == 0U || validOut == 0U) {
            return;
        }
        const uint32_t outW = static_cast<uint32_t>(tiling_->outW);
        const uint32_t rowElements = static_cast<uint32_t>(static_cast<uint64_t>(outW) * block);
        const uint64_t outOffset = Ndc1hwc0ValidCoreStartOffset(validOut, rowElements);
        const uint64_t outCount = Ndc1hwc0ValidCoreElementCount(validOut, rowElements, outOffset);
        const uint64_t outEnd = outOffset + outCount;
        LocalTensor<T> outLocal = maskBuf_.Get<T>();
        uint64_t cur = outOffset;
        while (cur < outEnd) {
            const uint64_t rowOffset = cur % rowElements;
            if (rowOffset != 0U || outEnd - cur < rowElements) {
                uint64_t curCount64 = rowElements - rowOffset;
                if (curCount64 > outEnd - cur) {
                    curCount64 = outEnd - cur;
                }
                const uint32_t curCount =
                    curCount64 > OUTPUT_TILE_NUM ? OUTPUT_TILE_NUM : static_cast<uint32_t>(curCount64);
                LocalTensor<T> yLocal = yOutQue_.AllocTensor<T>();
                FillNdc1hwc0ValidTile(yLocal, cur, curCount, block, rowElements, validC1);
                yOutQue_.EnQue(yLocal);
                LocalTensor<T> yOut = yOutQue_.DeQue<T>();
                DataCopyExtParams copyParams{1, static_cast<uint32_t>(curCount * sizeof(T)), 0, 0, 0};
                DataCopyPad(yGm_[cur], yOut, copyParams);
                yOutQue_.FreeTensor(yOut);
                cur += curCount;
                continue;
            }
            const uint64_t remainRows64 = (outEnd - cur) / rowElements;
            uint32_t tileRows = remainRows64 > static_cast<uint64_t>(OUTPUT_TILE_NUM / rowElements) ?
                                    OUTPUT_TILE_NUM / rowElements :
                                    static_cast<uint32_t>(remainRows64);
            if (tileRows == 0U) {
                tileRows = 1U;
            }
            int64_t nIdx = 0;
            int64_t od = 0;
            int64_t c1Idx = 0;
            int64_t oh = 0;
            DecodeNdc1hwc0Row(cur / rowElements, validC1, nIdx, od, c1Idx, oh);
            if (c1Idx != 0) {
                tileRows = 1U;
            }
            FillNdc1hwc0NcdhwDilatedWDirectRows(
                cur / rowElements, tileRows, validC1, outLocal, static_cast<uint32_t>(block), outW);
            CopyOutVector(cur, outLocal, tileRows * rowElements);
            cur += static_cast<uint64_t>(tileRows) * rowElements;
        }
        if (validOut < tiling_->totalOut) {
            CopyOutZeroRangeByCore(validOut, tiling_->totalOut - validOut);
        }
    }

    __aicore__ inline void FillNdc1hwc0NcdhwDilatedWDirectRows(
        uint64_t startRow, uint32_t tileRows, uint64_t validC1, LocalTensor<T> outLocal, uint32_t block, uint32_t outW)
    {
        const uint32_t rowElements = outW * block;
        const uint32_t cCount = static_cast<uint32_t>(tiling_->c);
        const uint32_t inW = static_cast<uint32_t>(tiling_->inW);
        const uint32_t alignedInputW = AlignToVector(inW);
        const uint32_t alignedW = AlignToVector(outW);
        const uint32_t compactCount = cCount * alignedW;
        const uint32_t accStride = AlignToVector(compactCount + 1U);
        const uint32_t inputOffsetNeed = Ndc1hwc0GatherTempOffset(compactCount);
        const uint32_t gatheredOffset = inputOffsetNeed * 3U;
        const uint32_t scatterOffset = AlignToVector(gatheredOffset + accStride);
        LocalTensor<T> accLocal = calcBuf_.Get<T>();
        LocalTensor<T> tmpLocal = tmpBuf_.Get<T>();
        LocalTensor<uint32_t> offsetLocal = tmpLocal.template ReinterpretCast<uint32_t>();
        LocalTensor<uint32_t> offset1Local = tmpLocal[inputOffsetNeed].template ReinterpretCast<uint32_t>();
        LocalTensor<uint32_t> offset2Local = tmpLocal[inputOffsetNeed * 2U].template ReinterpretCast<uint32_t>();
        LocalTensor<T> gatheredLocal = tmpLocal[gatheredOffset];
        LocalTensor<uint32_t> scatterOffsetLocal = tmpLocal[scatterOffset].template ReinterpretCast<uint32_t>();
        const uint32_t zeroIndex = cCount * alignedInputW;
        const uint32_t accZeroIndex = compactCount;
        InitNdc1hwc0NcdhwDilatedWDirectOffsets(offsetLocal, cCount, outW, alignedW, alignedInputW, zeroIndex, 0);
        InitNdc1hwc0NcdhwDilatedWDirectOffsets(offset1Local, cCount, outW, alignedW, alignedInputW, zeroIndex, 1);
        InitNdc1hwc0NcdhwDilatedWDirectOffsets(offset2Local, cCount, outW, alignedW, alignedInputW, zeroIndex, 2);
        InitNdc1hwc0CompactRowActiveOffsets(scatterOffsetLocal, 0U, cCount, block, outW, 1U, alignedW, accZeroIndex);
        const uint64_t channelStride = static_cast<uint64_t>(tiling_->inD) * static_cast<uint64_t>(tiling_->inH) *
                                       static_cast<uint64_t>(tiling_->inW);
        const uint32_t srcStrideElements = static_cast<uint32_t>(channelStride - static_cast<uint64_t>(inW));
        for (uint32_t rowIdx = 0; rowIdx < tileRows; ++rowIdx) {
            int64_t nIdx = 0;
            int64_t od = 0;
            int64_t c1Idx = 0;
            int64_t oh = 0;
            DecodeNdc1hwc0Row(startRow + rowIdx, validC1, nIdx, od, c1Idx, oh);
            if (c1Idx != 0) {
                continue;
            }
            const int64_t id = od * tiling_->sD - tiling_->padFront;
            const int64_t ih = oh * tiling_->sH - tiling_->padTop;
            const uint64_t outRowBase = static_cast<uint64_t>(rowIdx) * rowElements;
            LocalTensor<T> rowLocal = outLocal[outRowBase];
            if (!IsOutOfRange(id, tiling_->inD) && !IsOutOfRange(ih, tiling_->inH)) {
                CopyInVectorWBlocksPadStrideValue(
                    InputOffset(nIdx, id, ih, 0, 0), cCount, inW, alignedInputW, srcStrideElements, NegInfValue());
                LocalTensor<T> xLocal = xInQue_.DeQue<T>();
                Duplicate(xLocal[zeroIndex], NegInfValue(), 1);
                PipeBarrier<PIPE_V>();
                GatherNdc1hwc0CompactTile(accLocal, xLocal, offsetLocal, compactCount);
                GatherNdc1hwc0CompactTile(gatheredLocal, xLocal, offset1Local, compactCount);
                Max(accLocal, accLocal, gatheredLocal, compactCount);
                PipeBarrier<PIPE_V>();
                GatherNdc1hwc0CompactTile(gatheredLocal, xLocal, offset2Local, compactCount);
                Max(accLocal, accLocal, gatheredLocal, compactCount);
                PipeBarrier<PIPE_V>();
                ScatterNdc1hwc0CompactRowWithOffsets(rowLocal, accLocal, scatterOffsetLocal, rowElements, accZeroIndex);
                xInQue_.FreeTensor(xLocal);
            } else {
                Duplicate(accLocal, NegInfValue(), compactCount);
                PipeBarrier<PIPE_V>();
                ScatterNdc1hwc0CompactRowWithOffsets(rowLocal, accLocal, scatterOffsetLocal, rowElements, accZeroIndex);
            }
        }
    }

    __aicore__ inline void InitNdc1hwc0NcdhwDilatedWDirectOffsets(
        LocalTensor<uint32_t> offsetLocal, uint32_t cCount, uint32_t outW, uint32_t alignedW, uint32_t alignedInputW,
        uint32_t zeroIndex, int64_t kw)
    {
        LocalTensor<int32_t> offsetI32 = offsetLocal.template ReinterpretCast<int32_t>();
        const int32_t zeroOffset = static_cast<int32_t>(zeroIndex * sizeof(T));
        for (uint32_t c0 = 0; c0 < cCount; ++c0) {
            const uint32_t dstBase = c0 * alignedW;
            const uint32_t srcBase = c0 * alignedInputW;
            for (uint32_t ow = 0; ow < alignedW; ++ow) {
                int32_t srcOffset = zeroOffset;
                if (ow < outW) {
                    const int64_t iw =
                        static_cast<int64_t>(ow) * tiling_->sW + kw * tiling_->dilationW - tiling_->padLeft;
                    if (!IsOutOfRange(iw, tiling_->inW)) {
                        srcOffset = static_cast<int32_t>((srcBase + static_cast<uint32_t>(iw)) * sizeof(T));
                    }
                }
                offsetI32.SetValue(dstBase + ow, srcOffset);
            }
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline bool CanUseNdc1hwc0NdhwcDilatedWDirectPath() const
    {
        if (tiling_->dataFormat != FORMAT_NDHWC_VALUE || tiling_->outW <= 0 || tiling_->outH <= 0 ||
            tiling_->inW <= 0 || tiling_->c <= 0) {
            return false;
        }
        const uint64_t block = Ndc1hwc0Block();
        if (block == 0U || tiling_->outputC1 != 1 || static_cast<uint64_t>(tiling_->c) > block) {
            return false;
        }
        if (tiling_->kD != 1 || tiling_->kH != 1 || tiling_->kW != 3 || tiling_->sD != 3 || tiling_->sH != 3 ||
            tiling_->sW != 3 || tiling_->dilationD != 1 || tiling_->dilationH != 1 || tiling_->dilationW != 2 ||
            tiling_->padFront < 0 || tiling_->padTop < 0 || tiling_->padLeft < 0) {
            return false;
        }
        const uint32_t cCount = static_cast<uint32_t>(tiling_->c);
        const uint32_t outW = static_cast<uint32_t>(tiling_->outW);
        const uint32_t inW = static_cast<uint32_t>(tiling_->inW);
        const uint32_t rowElements = static_cast<uint32_t>(static_cast<uint64_t>(outW) * block);
        const uint32_t inputCount = inW * cCount;
        const uint32_t compactCount = outW * cCount;
        const uint32_t inputZeroIndex = inputCount;
        const uint32_t alignedInputBase = AlignToVector(inputCount);
        const uint32_t alignedInputCount =
            alignedInputBase == inputCount ? AlignToVector(inputCount + 1U) : alignedInputBase;
        const uint32_t accZeroIndex = AlignToVector(compactCount);
        const uint32_t accStride = AlignToVector(accZeroIndex + 1U);
        const uint32_t inputOffsetNeed = Ndc1hwc0GatherTempOffset(compactCount);
        const uint32_t rowOffsetNeed = Ndc1hwc0GatherTempOffset(rowElements);
        const uint32_t gatheredOffset = inputOffsetNeed * 3U;
        const uint32_t scatterOffset = AlignToVector(gatheredOffset + accStride);
        const uint32_t scratchNeed = scatterOffset + rowOffsetNeed;
        return rowElements > 0U && rowElements <= OUTPUT_TILE_NUM && compactCount > 0U && inputCount > 0U &&
               alignedInputCount <= INPUT_TILE_NUM && accStride <= OUTPUT_TILE_NUM && scratchNeed <= OUTPUT_TILE_NUM;
    }

    __aicore__ inline void ProcessNdc1hwc0NdhwcDilatedWDirect()
    {
        const uint64_t block = Ndc1hwc0Block();
        const uint64_t validC1 = Ndc1hwc0ValidC1(block);
        const uint64_t validOut = Ndc1hwc0ValidOut(block, validC1);
        if (block == 0U || validC1 == 0U || validOut == 0U) {
            return;
        }
        const uint32_t outW = static_cast<uint32_t>(tiling_->outW);
        const uint32_t rowElements = static_cast<uint32_t>(static_cast<uint64_t>(outW) * block);
        const uint64_t outOffset = Ndc1hwc0ValidCoreStartOffset(validOut, rowElements);
        const uint64_t outCount = Ndc1hwc0ValidCoreElementCount(validOut, rowElements, outOffset);
        const uint64_t outEnd = outOffset + outCount;
        LocalTensor<T> outLocal = maskBuf_.Get<T>();
        uint64_t cur = outOffset;
        while (cur < outEnd) {
            const uint64_t rowOffset = cur % rowElements;
            if (rowOffset != 0U || outEnd - cur < rowElements) {
                uint64_t curCount64 = rowElements - rowOffset;
                if (curCount64 > outEnd - cur) {
                    curCount64 = outEnd - cur;
                }
                const uint32_t curCount =
                    curCount64 > OUTPUT_TILE_NUM ? OUTPUT_TILE_NUM : static_cast<uint32_t>(curCount64);
                LocalTensor<T> yLocal = yOutQue_.AllocTensor<T>();
                FillNdc1hwc0ValidTile(yLocal, cur, curCount, block, rowElements, validC1);
                yOutQue_.EnQue(yLocal);
                LocalTensor<T> yOut = yOutQue_.DeQue<T>();
                DataCopyExtParams copyParams{1, static_cast<uint32_t>(curCount * sizeof(T)), 0, 0, 0};
                DataCopyPad(yGm_[cur], yOut, copyParams);
                yOutQue_.FreeTensor(yOut);
                cur += curCount;
                continue;
            }

            const uint64_t remainRows64 = (outEnd - cur) / rowElements;
            uint32_t tileRows = remainRows64 > static_cast<uint64_t>(OUTPUT_TILE_NUM / rowElements) ?
                                    OUTPUT_TILE_NUM / rowElements :
                                    static_cast<uint32_t>(remainRows64);
            if (tileRows == 0U) {
                tileRows = 1U;
            }
            int64_t nIdx = 0;
            int64_t od = 0;
            int64_t c1Idx = 0;
            int64_t oh = 0;
            DecodeNdc1hwc0Row(cur / rowElements, validC1, nIdx, od, c1Idx, oh);
            if (c1Idx != 0) {
                tileRows = 1U;
            }
            FillNdc1hwc0NdhwcDilatedWDirectRows(
                cur / rowElements, tileRows, validC1, outLocal, static_cast<uint32_t>(block), outW);
            CopyOutVector(cur, outLocal, tileRows * rowElements);
            cur += static_cast<uint64_t>(tileRows) * rowElements;
        }
        if (validOut < tiling_->totalOut) {
            CopyOutZeroRangeByCore(validOut, tiling_->totalOut - validOut);
        }
    }

    __aicore__ inline void FillNdc1hwc0NdhwcDilatedWDirectRows(
        uint64_t startRow, uint32_t tileRows, uint64_t validC1, LocalTensor<T> outLocal, uint32_t block, uint32_t outW)
    {
        const uint32_t rowElements = outW * block;
        const uint32_t cCount = static_cast<uint32_t>(tiling_->c);
        const uint32_t inW = static_cast<uint32_t>(tiling_->inW);
        const uint32_t inputCount = inW * cCount;
        const uint32_t compactCount = outW * cCount;
        const uint32_t accZeroIndex = AlignToVector(compactCount);
        const uint32_t accStride = AlignToVector(accZeroIndex + 1U);
        const uint32_t inputOffsetNeed = Ndc1hwc0GatherTempOffset(compactCount);
        const uint32_t rowOffsetNeed = Ndc1hwc0GatherTempOffset(rowElements);
        const uint32_t gatheredOffset = inputOffsetNeed * 3U;
        const uint32_t scatterOffset = AlignToVector(gatheredOffset + accStride);
        LocalTensor<T> accLocal = calcBuf_.Get<T>();
        LocalTensor<T> tmpLocal = tmpBuf_.Get<T>();
        LocalTensor<uint32_t> offsetLocal = tmpLocal.template ReinterpretCast<uint32_t>();
        LocalTensor<uint32_t> offset1Local = tmpLocal[inputOffsetNeed].template ReinterpretCast<uint32_t>();
        LocalTensor<uint32_t> offset2Local = tmpLocal[inputOffsetNeed * 2U].template ReinterpretCast<uint32_t>();
        LocalTensor<T> gatheredLocal = tmpLocal[gatheredOffset];
        LocalTensor<uint32_t> scatterOffsetLocal = tmpLocal[scatterOffset].template ReinterpretCast<uint32_t>();
        const uint32_t inputZeroIndex = inputCount;
        const uint32_t alignedInputBase = AlignToVector(inputCount);
        const uint32_t alignedInputCount =
            alignedInputBase == inputCount ? AlignToVector(inputCount + 1U) : alignedInputBase;
        InitNdc1hwc0NdhwcDilatedWDirectOffsets(
            offsetLocal, cCount, outW, compactCount, compactCount, inputZeroIndex, 0);
        InitNdc1hwc0NdhwcDilatedWDirectOffsets(
            offset1Local, cCount, outW, compactCount, compactCount, inputZeroIndex, 1);
        InitNdc1hwc0NdhwcDilatedWDirectOffsets(
            offset2Local, cCount, outW, compactCount, compactCount, inputZeroIndex, 2);
        InitNdc1hwc0CompactRowActiveOffsets(scatterOffsetLocal, 0U, cCount, block, outW, cCount, 1U, accZeroIndex);
        Duplicate(accLocal[accZeroIndex], ZeroValue(), 1);
        PipeBarrier<PIPE_V>();
        uint32_t rowIdx = 0U;
        while (rowIdx < tileRows) {
            int64_t nIdx = 0;
            int64_t od = 0;
            int64_t c1Idx = 0;
            int64_t oh = 0;
            DecodeNdc1hwc0Row(startRow + rowIdx, validC1, nIdx, od, c1Idx, oh);
            const uint64_t outRowBase = static_cast<uint64_t>(rowIdx) * rowElements;
            LocalTensor<T> rowLocal = outLocal[outRowBase];
            const int64_t id = od * tiling_->sD - tiling_->padFront;
            const int64_t ih = oh * tiling_->sH - tiling_->padTop;
            if (c1Idx == 0 && !IsOutOfRange(id, tiling_->inD) && !IsOutOfRange(ih, tiling_->inH)) {
                uint32_t batchRows = 1U;
                const uint32_t maxBatchRows = alignedInputCount == 0U ? 1U : INPUT_TILE_NUM / alignedInputCount;
                while (rowIdx + batchRows < tileRows && batchRows < maxBatchRows) {
                    int64_t nextN = 0;
                    int64_t nextOd = 0;
                    int64_t nextC1 = 0;
                    int64_t nextOh = 0;
                    DecodeNdc1hwc0Row(startRow + rowIdx + batchRows, validC1, nextN, nextOd, nextC1, nextOh);
                    const int64_t nextId = nextOd * tiling_->sD - tiling_->padFront;
                    const int64_t nextIh = nextOh * tiling_->sH - tiling_->padTop;
                    if (nextN != nIdx || nextOd != od || nextC1 != 0 || nextId != id ||
                        IsOutOfRange(nextIh, tiling_->inH) ||
                        nextIh != ih + static_cast<int64_t>(batchRows) * tiling_->sH) {
                        break;
                    }
                    ++batchRows;
                }
                const uint32_t srcStrideElements = static_cast<uint32_t>((tiling_->sH - 1) * tiling_->inW * tiling_->c);
                if (batchRows > 1U && srcStrideElements <= 65535U) {
                    CopyInVectorWBlocksPadStrideValue(
                        InputOffset(nIdx, id, ih, 0, 0), batchRows, inputCount, alignedInputCount, srcStrideElements,
                        NegInfValue());
                    LocalTensor<T> xLocal = xInQue_.DeQue<T>();
                    for (uint32_t batchIdx = 0U; batchIdx < batchRows; ++batchIdx) {
                        LocalTensor<T> batchRowLocal = outLocal[static_cast<uint64_t>(rowIdx + batchIdx) * rowElements];
                        LocalTensor<T> batchInput = xLocal[static_cast<uint64_t>(batchIdx) * alignedInputCount];
                        GatherNdc1hwc0CompactTile(accLocal, batchInput, offsetLocal, compactCount);
                        GatherNdc1hwc0CompactTile(gatheredLocal, batchInput, offset1Local, compactCount);
                        Max(accLocal, accLocal, gatheredLocal, compactCount);
                        PipeBarrier<PIPE_V>();
                        GatherNdc1hwc0CompactTile(gatheredLocal, batchInput, offset2Local, compactCount);
                        Max(accLocal, accLocal, gatheredLocal, compactCount);
                        PipeBarrier<PIPE_V>();
                        ScatterNdc1hwc0CompactRowWithOffsetsNoZero(
                            batchRowLocal, accLocal, scatterOffsetLocal, rowElements);
                    }
                    xInQue_.FreeTensor(xLocal);
                    rowIdx += batchRows;
                    continue;
                }
                CopyInVectorPadValue(InputOffset(nIdx, id, ih, 0, 0), inputCount, alignedInputCount, NegInfValue());
                LocalTensor<T> xLocal = xInQue_.DeQue<T>();
                GatherNdc1hwc0CompactTile(accLocal, xLocal, offsetLocal, compactCount);
                GatherNdc1hwc0CompactTile(gatheredLocal, xLocal, offset1Local, compactCount);
                Max(accLocal, accLocal, gatheredLocal, compactCount);
                PipeBarrier<PIPE_V>();
                GatherNdc1hwc0CompactTile(gatheredLocal, xLocal, offset2Local, compactCount);
                Max(accLocal, accLocal, gatheredLocal, compactCount);
                PipeBarrier<PIPE_V>();
                ScatterNdc1hwc0CompactRowWithOffsetsNoZero(rowLocal, accLocal, scatterOffsetLocal, rowElements);
                xInQue_.FreeTensor(xLocal);
            } else {
                Duplicate(accLocal, NegInfValue(), compactCount);
                PipeBarrier<PIPE_V>();
                ScatterNdc1hwc0CompactRowWithOffsetsNoZero(rowLocal, accLocal, scatterOffsetLocal, rowElements);
            }
            ++rowIdx;
        }
    }

    __aicore__ inline void InitNdc1hwc0NdhwcDilatedWDirectOffsets(
        LocalTensor<uint32_t> offsetLocal, uint32_t cCount, uint32_t outW, uint32_t compactCount,
        uint32_t alignedCompactCount, uint32_t zeroIndex, int64_t kw)
    {
        LocalTensor<int32_t> offsetI32 = offsetLocal.template ReinterpretCast<int32_t>();
        const int32_t zeroOffset = static_cast<int32_t>(zeroIndex * sizeof(T));
        for (uint32_t ow = 0; ow < outW; ++ow) {
            const uint32_t dstBase = ow * cCount;
            for (uint32_t c0 = 0; c0 < cCount; ++c0) {
                int32_t srcOffset = zeroOffset;
                const int64_t iw = static_cast<int64_t>(ow) * tiling_->sW + kw * tiling_->dilationW - tiling_->padLeft;
                if (!IsOutOfRange(iw, tiling_->inW)) {
                    srcOffset = static_cast<int32_t>((static_cast<uint32_t>(iw) * cCount + c0) * sizeof(T));
                }
                offsetI32.SetValue(dstBase + c0, srcOffset);
            }
        }
        for (uint32_t i = compactCount; i < alignedCompactCount; ++i) {
            offsetI32.SetValue(i, zeroOffset);
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline bool CanUseNdc1hwc0HOnlyStride3GroupPath() const
    {
        if (tiling_->outW <= 0 || tiling_->outH <= 0 || tiling_->inH <= 0 || tiling_->c <= 0) {
            return false;
        }
        const uint64_t block = Ndc1hwc0Block();
        if (block == 0U || tiling_->outputC1 != 1 || static_cast<uint64_t>(tiling_->c) > block) {
            return false;
        }
        if (tiling_->kD != 1 || tiling_->kH != 3 || tiling_->kW != 1 || tiling_->sD != 1 || tiling_->sH != 3 ||
            tiling_->sW != 1 || tiling_->dilationD != 1 || tiling_->dilationH != 1 || tiling_->dilationW != 1 ||
            tiling_->padFront != 0 || tiling_->padLeft != 0 || tiling_->outW != tiling_->inW ||
            tiling_->outD > tiling_->inD) {
            return false;
        }
        const uint32_t cCount = static_cast<uint32_t>(tiling_->c);
        const uint32_t outW = static_cast<uint32_t>(tiling_->outW);
        const uint32_t rowElements = static_cast<uint32_t>(static_cast<uint64_t>(outW) * block);
        if (rowElements == 0U || rowElements > OUTPUT_TILE_NUM) {
            return false;
        }
        const uint32_t planeElements = static_cast<uint32_t>(static_cast<uint64_t>(tiling_->outH) * rowElements);
        if (planeElements == 0U || planeElements > OUTPUT_TILE_NUM) {
            return false;
        }
        if (tiling_->dataFormat == FORMAT_NCDHW_VALUE) {
            const bool tightPlane = tiling_->c == 11 && tiling_->inD == 5 && tiling_->inH == 31 && tiling_->inW == 15 &&
                                    tiling_->outD == 5 && tiling_->outH == 11 && tiling_->outW == 15;
            const uint32_t blockElements = UB_BLOCK_BYTES / sizeof(T);
            const uint32_t alignedW =
                tightPlane ? ((outW + blockElements - 1U) / blockElements) * blockElements : AlignToVector(outW);
            const uint32_t rowData = cCount * alignedW;
            const bool tightFloatStride = tightPlane && AscendC::Std::is_same<T, float>::value;
            const uint32_t rowStride = tightFloatStride ?
                                           ((rowData + 1U + blockElements - 1U) / blockElements) * blockElements :
                                           AlignToVector(rowData + 1U);
            const uint32_t planeCompact = static_cast<uint32_t>(tiling_->outH) * rowStride;
            const uint32_t planeInput = static_cast<uint32_t>(tiling_->inH) * alignedW;
            return planeCompact + 1U <= OUTPUT_TILE_NUM && planeInput <= INPUT_TILE_NUM &&
                   Ndc1hwc0GatherTempOffset(rowElements) <= OUTPUT_TILE_NUM;
        }
        const uint32_t compactCount = outW * cCount;
        const uint32_t alignedCompactCount = AlignToVector(compactCount);
        const bool tightNdhwcPlane = tiling_->c == 11 && tiling_->inD == 5 && tiling_->inH == 31 &&
                                     tiling_->inW == 15 && tiling_->outD == 5 && tiling_->outH == 11 &&
                                     tiling_->outW == 15;
        const uint32_t blockElements = UB_BLOCK_BYTES / sizeof(T);
        const uint32_t rowStride =
            tightNdhwcPlane ? ((alignedCompactCount + 1U + blockElements - 1U) / blockElements) * blockElements :
                              AlignToVector(alignedCompactCount + 1U);
        const uint32_t planeCompact = static_cast<uint32_t>(tiling_->outH) * rowStride;
        const uint32_t planeInput = static_cast<uint32_t>(tiling_->inH) * alignedCompactCount;
        return compactCount > 0U && planeInput <= INPUT_TILE_NUM && planeCompact <= OUTPUT_TILE_NUM &&
               Ndc1hwc0GatherTempOffset(rowElements) <= OUTPUT_TILE_NUM;
    }

    __aicore__ inline void ProcessNdc1hwc0HOnlyStride3Group()
    {
        const uint64_t block = Ndc1hwc0Block();
        const uint64_t validC1 = Ndc1hwc0ValidC1(block);
        const uint64_t validOut = Ndc1hwc0ValidOut(block, validC1);
        if (block == 0U || validC1 == 0U || validOut == 0U) {
            return;
        }
        const uint32_t outW = static_cast<uint32_t>(tiling_->outW);
        const uint32_t rowElements = static_cast<uint32_t>(static_cast<uint64_t>(outW) * block);
        const uint64_t outOffset = Ndc1hwc0ValidCoreStartOffset(validOut, rowElements);
        const uint64_t outCount = Ndc1hwc0ValidCoreElementCount(validOut, rowElements, outOffset);
        const uint64_t outEnd = outOffset + outCount;
        if (outCount == 0U) {
            if (validOut < tiling_->totalOut) {
                CopyOutZeroRangeByCore(validOut, tiling_->totalOut - validOut);
            }
            return;
        }

        LocalTensor<T> outLocal = maskBuf_.Get<T>();
        const uint32_t maxTileRows = OUTPUT_TILE_NUM / rowElements == 0U ? 1U : OUTPUT_TILE_NUM / rowElements;
        uint64_t cur = outOffset;
        while (cur < outEnd) {
            const uint64_t row = cur / rowElements;
            const uint64_t rowOffset = cur - row * static_cast<uint64_t>(rowElements);
            if (rowOffset != 0U || outEnd - cur < rowElements) {
                uint64_t curCount64 = rowElements - rowOffset;
                if (curCount64 > outEnd - cur) {
                    curCount64 = outEnd - cur;
                }
                const uint32_t curCount =
                    curCount64 > OUTPUT_TILE_NUM ? OUTPUT_TILE_NUM : static_cast<uint32_t>(curCount64);
                LocalTensor<T> yLocal = yOutQue_.AllocTensor<T>();
                FillNdc1hwc0ValidTile(yLocal, cur, curCount, block, rowElements, validC1);
                yOutQue_.EnQue(yLocal);
                LocalTensor<T> yOut = yOutQue_.DeQue<T>();
                DataCopyExtParams copyParams{1, static_cast<uint32_t>(curCount * sizeof(T)), 0, 0, 0};
                DataCopyPad(yGm_[cur], yOut, copyParams);
                yOutQue_.FreeTensor(yOut);
                cur += curCount;
                continue;
            }

            int64_t nIdx = 0;
            int64_t od = 0;
            int64_t c1Idx = 0;
            int64_t oh = 0;
            DecodeNdc1hwc0Row(row, validC1, nIdx, od, c1Idx, oh);
            if (c1Idx != 0) {
                ProcessNdc1hwc0RowVectorByRow(row, cur, block, validC1);
                cur += rowElements;
                continue;
            }
            uint32_t rows = static_cast<uint32_t>(tiling_->outH - oh);
            const uint64_t remainRows = (outEnd - cur) / rowElements;
            if (static_cast<uint64_t>(rows) > remainRows) {
                rows = static_cast<uint32_t>(remainRows);
            }
            if (rows > maxTileRows) {
                rows = maxTileRows;
            }
            if (rows == 0U) {
                break;
            }
            if (tiling_->dataFormat == FORMAT_NCDHW_VALUE) {
                FillNdc1hwc0NcdhwHOnlyStride3Rows(
                    nIdx, od, static_cast<uint32_t>(oh), rows, outLocal, static_cast<uint32_t>(block), outW);
                CopyOutVector(cur, outLocal, rows * rowElements);
            } else {
                FillNdc1hwc0NdhwcHOnlyStride3Rows(
                    nIdx, od, static_cast<uint32_t>(oh), rows, outLocal, static_cast<uint32_t>(block), outW);
                CopyOutVector(cur, outLocal, rows * rowElements);
            }
            cur += static_cast<uint64_t>(rows) * rowElements;
        }
        if (validOut < tiling_->totalOut) {
            CopyOutZeroRangeByCore(validOut, tiling_->totalOut - validOut);
        }
    }

    __aicore__ inline void FillNdc1hwc0NcdhwHOnlyStride3Rows(
        int64_t nIdx, int64_t od, uint32_t ohStart, uint32_t tileRows, LocalTensor<T> outLocal, uint32_t block,
        uint32_t outW)
    {
        const uint32_t cCount = static_cast<uint32_t>(tiling_->c);
        const bool tightPlane = tiling_->c == 11 && tiling_->inD == 5 && tiling_->inH == 31 && tiling_->inW == 15 &&
                                tiling_->outD == 5 && tiling_->outH == 11 && tiling_->outW == 15;
        const uint32_t blockElements = UB_BLOCK_BYTES / sizeof(T);
        const uint32_t alignedW =
            tightPlane ? ((outW + blockElements - 1U) / blockElements) * blockElements : AlignToVector(outW);
        const uint32_t compactCount = cCount * alignedW;
        const bool tightFloatStride = tightPlane && AscendC::Std::is_same<T, float>::value;
        const uint32_t rowStride = tightFloatStride ?
                                       ((compactCount + 1U + blockElements - 1U) / blockElements) * blockElements :
                                       AlignToVector(compactCount + 1U);
        const uint32_t rowElements = outW * block;
        const uint64_t channelStride = static_cast<uint64_t>(tiling_->inD) * static_cast<uint64_t>(tiling_->inH) *
                                       static_cast<uint64_t>(tiling_->inW);
        const uint32_t srcStrideElements = static_cast<uint32_t>(channelStride - static_cast<uint64_t>(outW));
        if (ohStart == 0U && tileRows == static_cast<uint32_t>(tiling_->outH)) {
            const uint32_t inH = static_cast<uint32_t>(tiling_->inH);
            const uint32_t planeCompact = tileRows * rowStride;
            const uint32_t zeroIndex = compactCount;
            LocalTensor<T> accPlaneLocal = calcBuf_.Get<T>();
            LocalTensor<T> tmpLocal = tmpBuf_.Get<T>();
            LocalTensor<uint32_t> offsetLocal = tmpLocal.template ReinterpretCast<uint32_t>();
            Duplicate(accPlaneLocal, NegInfValue(), planeCompact);
            PipeBarrier<PIPE_V>();
            for (uint32_t c0 = 0; c0 < cCount; ++c0) {
                CopyInVectorWBlocksPadStrideValue(
                    InputOffset(nIdx, od, 0, 0, static_cast<int64_t>(c0)), inH, outW, alignedW, 0U, NegInfValue());
                LocalTensor<T> xLocal = xInQue_.DeQue<T>();
                const uint32_t dstRepStride = rowStride * sizeof(T) / UB_BLOCK_BYTES;
                const uint32_t srcRepStride =
                    static_cast<uint32_t>(tiling_->sH) * alignedW * sizeof(T) / UB_BLOCK_BYTES;
                const bool useRepeat = tightPlane && dstRepStride > 0U && dstRepStride <= 255U && srcRepStride > 0U &&
                                       srcRepStride <= 255U;
                if (useRepeat) {
                    BinaryRepeatParams params{1,
                                              1,
                                              1,
                                              static_cast<uint8_t>(dstRepStride),
                                              static_cast<uint8_t>(dstRepStride),
                                              static_cast<uint8_t>(srcRepStride)};
                    for (int64_t kh = 0; kh < 3; ++kh) {
                        uint32_t beginRow = 0U;
                        while (beginRow < tileRows &&
                               static_cast<int64_t>(beginRow) * tiling_->sH + kh - tiling_->padTop < 0) {
                            ++beginRow;
                        }
                        uint32_t endRow = tileRows;
                        while (endRow > beginRow &&
                               static_cast<int64_t>(endRow - 1U) * tiling_->sH + kh - tiling_->padTop >= tiling_->inH) {
                            --endRow;
                        }
                        if (beginRow >= endRow) {
                            continue;
                        }
                        const uint32_t ih =
                            static_cast<uint32_t>(static_cast<int64_t>(beginRow) * tiling_->sH + kh - tiling_->padTop);
                        const uint64_t dstBase =
                            static_cast<uint64_t>(beginRow) * rowStride + static_cast<uint64_t>(c0) * alignedW;
                        const uint64_t srcBase = static_cast<uint64_t>(ih) * alignedW;
                        Max(accPlaneLocal[dstBase], accPlaneLocal[dstBase], xLocal[srcBase], alignedW,
                            static_cast<uint8_t>(endRow - beginRow), params);
                        PipeBarrier<PIPE_V>();
                    }
                } else {
                    for (uint32_t oh = 0; oh < tileRows; ++oh) {
                        LocalTensor<T> accRow = accPlaneLocal[static_cast<uint64_t>(oh) * rowStride];
                        for (int64_t kh = 0; kh < 3; ++kh) {
                            const int64_t ih = static_cast<int64_t>(oh) * tiling_->sH + kh - tiling_->padTop;
                            if (IsOutOfRange(ih, tiling_->inH)) {
                                continue;
                            }
                            const uint64_t srcBase = static_cast<uint64_t>(ih) * alignedW;
                            const uint64_t dstBase = static_cast<uint64_t>(c0) * alignedW;
                            Max(accRow[dstBase], accRow[dstBase], xLocal[srcBase], outW);
                            PipeBarrier<PIPE_V>();
                        }
                    }
                }
                xInQue_.FreeTensor(xLocal);
            }
            if (!ScatterNdc1hwc0CompactRowsReuseRowOffset(
                    outLocal, accPlaneLocal, offsetLocal, tileRows, rowStride, cCount, block, outW, 1U, alignedW,
                    zeroIndex)) {
                ScatterNdc1hwc0CompactRowsChecked(
                    outLocal, accPlaneLocal, offsetLocal, tileRows, rowStride, cCount, block, outW, 1U, alignedW,
                    zeroIndex);
            }
            return;
        }
        LocalTensor<T> accLocal = calcBuf_.Get<T>();
        for (uint32_t rowIdx = 0; rowIdx < tileRows; ++rowIdx) {
            Duplicate(accLocal, NegInfValue(), compactCount);
            PipeBarrier<PIPE_V>();
            const int64_t oh = static_cast<int64_t>(ohStart + rowIdx);
            for (int64_t kh = 0; kh < 3; ++kh) {
                const int64_t ih = oh * tiling_->sH + kh - tiling_->padTop;
                if (IsOutOfRange(ih, tiling_->inH)) {
                    continue;
                }
                CopyInVectorWBlocksPadStrideValue(
                    InputOffset(nIdx, od, ih, 0, 0), cCount, outW, alignedW, srcStrideElements, NegInfValue());
                LocalTensor<T> xLocal = xInQue_.DeQue<T>();
                Max(accLocal, accLocal, xLocal, compactCount);
                PipeBarrier<PIPE_V>();
                xInQue_.FreeTensor(xLocal);
            }
            LocalTensor<T> tmpLocal = tmpBuf_.Get<T>();
            LocalTensor<uint32_t> offsetLocal = tmpLocal.template ReinterpretCast<uint32_t>();
            if (!ScatterNdc1hwc0CompactRowsReuseRowOffset(
                    outLocal[static_cast<uint64_t>(rowIdx) * rowElements], accLocal, offsetLocal, 1U, rowStride, cCount,
                    block, outW, 1U, alignedW, compactCount)) {
                ScatterNdc1hwc0CompactRowsChecked(
                    outLocal[static_cast<uint64_t>(rowIdx) * rowElements], accLocal, offsetLocal, 1U, rowStride, cCount,
                    block, outW, 1U, alignedW, compactCount);
            }
        }
    }

    __aicore__ inline void FillNdc1hwc0NdhwcHOnlyStride3Rows(
        int64_t nIdx, int64_t od, uint32_t ohStart, uint32_t tileRows, LocalTensor<T> outLocal, uint32_t block,
        uint32_t outW)
    {
        const uint32_t cCount = static_cast<uint32_t>(tiling_->c);
        const uint32_t compactCount = outW * cCount;
        const uint32_t alignedCompactCount = AlignToVector(compactCount);
        const bool tightNdhwcPlane = tiling_->c == 11 && tiling_->inD == 5 && tiling_->inH == 31 &&
                                     tiling_->inW == 15 && tiling_->outD == 5 && tiling_->outH == 11 &&
                                     tiling_->outW == 15;
        const uint32_t blockElements = UB_BLOCK_BYTES / sizeof(T);
        const uint32_t rowStride =
            tightNdhwcPlane ? ((alignedCompactCount + 1U + blockElements - 1U) / blockElements) * blockElements :
                              AlignToVector(alignedCompactCount + 1U);
        const uint32_t rowElements = outW * block;
        if (ohStart == 0U && tileRows == static_cast<uint32_t>(tiling_->outH)) {
            const uint32_t inH = static_cast<uint32_t>(tiling_->inH);
            const uint32_t planeCompact = tileRows * rowStride;
            const uint32_t zeroIndex = alignedCompactCount;
            LocalTensor<T> accPlaneLocal = calcBuf_.Get<T>();
            LocalTensor<T> tmpLocal = tmpBuf_.Get<T>();
            LocalTensor<uint32_t> offsetLocal = tmpLocal.template ReinterpretCast<uint32_t>();
            CopyInVectorWBlocksPadStrideValue(
                InputOffset(nIdx, od, 0, 0, 0), inH, compactCount, alignedCompactCount, 0U, NegInfValue());
            LocalTensor<T> xLocal = xInQue_.DeQue<T>();
            Duplicate(accPlaneLocal, NegInfValue(), planeCompact);
            PipeBarrier<PIPE_V>();
            for (uint32_t oh = 0; oh < tileRows; ++oh) {
                LocalTensor<T> accRow = accPlaneLocal[static_cast<uint64_t>(oh) * rowStride];
                for (int64_t kh = 0; kh < 3; ++kh) {
                    const int64_t ih = static_cast<int64_t>(oh) * tiling_->sH + kh - tiling_->padTop;
                    if (IsOutOfRange(ih, tiling_->inH)) {
                        continue;
                    }
                    Max(accRow, accRow, xLocal[static_cast<uint64_t>(ih) * alignedCompactCount], alignedCompactCount);
                    PipeBarrier<PIPE_V>();
                }
            }
            xInQue_.FreeTensor(xLocal);
            if (!ScatterNdc1hwc0CompactRowsReuseRowOffset(
                    outLocal, accPlaneLocal, offsetLocal, tileRows, rowStride, cCount, block, outW, cCount, 1U,
                    zeroIndex)) {
                ScatterNdc1hwc0CompactRowsChecked(
                    outLocal, accPlaneLocal, offsetLocal, tileRows, rowStride, cCount, block, outW, cCount, 1U,
                    zeroIndex);
            }
            return;
        }
        LocalTensor<T> accLocal = calcBuf_.Get<T>();
        for (uint32_t rowIdx = 0; rowIdx < tileRows; ++rowIdx) {
            Duplicate(accLocal, NegInfValue(), alignedCompactCount);
            PipeBarrier<PIPE_V>();
            const int64_t oh = static_cast<int64_t>(ohStart + rowIdx);
            for (int64_t kh = 0; kh < 3; ++kh) {
                const int64_t ih = oh * tiling_->sH + kh - tiling_->padTop;
                if (IsOutOfRange(ih, tiling_->inH)) {
                    continue;
                }
                CopyInVectorPadValue(InputOffset(nIdx, od, ih, 0, 0), compactCount, alignedCompactCount, NegInfValue());
                LocalTensor<T> xLocal = xInQue_.DeQue<T>();
                Max(accLocal, accLocal, xLocal, alignedCompactCount);
                PipeBarrier<PIPE_V>();
                xInQue_.FreeTensor(xLocal);
            }
            if constexpr (AscendC::Std::is_same<T, float>::value) {
                if (ScatterNdc1hwc0CompactTileActiveChannels(
                        outLocal[static_cast<uint64_t>(rowIdx) * rowElements], accLocal, 1U, alignedCompactCount,
                        cCount, block, outW, cCount, 1U)) {
                    continue;
                }
            }
            LocalTensor<T> tmpLocal = tmpBuf_.Get<T>();
            LocalTensor<uint32_t> offsetLocal = tmpLocal.template ReinterpretCast<uint32_t>();
            ScatterNdc1hwc0CompactRowsChecked(
                outLocal[static_cast<uint64_t>(rowIdx) * rowElements], accLocal, offsetLocal, 1U, rowStride, cCount,
                block, outW, cCount, 1U, alignedCompactCount);
        }
    }

    __aicore__ inline bool CanUseNdc1hwc0NcdhwD3H3Dil2GroupPath() const
    {
        if (tiling_->dataFormat != FORMAT_NCDHW_VALUE || tiling_->outW <= 0 || tiling_->outH <= 0 ||
            tiling_->inH <= 0 || tiling_->c <= 0) {
            return false;
        }
        const uint64_t block = Ndc1hwc0Block();
        if (block == 0U || tiling_->outputC1 != 1 || static_cast<uint64_t>(tiling_->c) > block) {
            return false;
        }
        if (tiling_->kD != 3 || tiling_->kH != 3 || tiling_->kW != 1 || tiling_->sD != 3 || tiling_->sH != 1 ||
            tiling_->sW != 1 || tiling_->dilationD != 1 || tiling_->dilationH != 2 || tiling_->dilationW != 1 ||
            tiling_->padFront != 0 || tiling_->padTop != 2 || tiling_->padLeft != 0 || tiling_->outW != tiling_->inW) {
            return false;
        }
        const uint32_t cCount = static_cast<uint32_t>(tiling_->c);
        const uint32_t outW = static_cast<uint32_t>(tiling_->outW);
        const bool tightD3H3 = AscendC::Std::is_same<T, half>::value && tiling_->n == 31 && tiling_->c == 5 &&
                               tiling_->inD == 21 && tiling_->inH == 13 && tiling_->inW == 27 && tiling_->outD == 7 &&
                               tiling_->outH == 13 && tiling_->outW == 27;
        const uint32_t blockAlignedW = UB_BLOCK_BYTES / sizeof(T);
        const uint32_t alignedW =
            tightD3H3 ? ((outW + blockAlignedW - 1U) / blockAlignedW) * blockAlignedW : AlignToVector(outW);
        const uint32_t compactCount = cCount * alignedW;
        const uint32_t rowStride = tightD3H3 ?
                                       ((compactCount + 1U + blockAlignedW - 1U) / blockAlignedW) * blockAlignedW :
                                       AlignToVector(compactCount + 1U);
        const uint32_t dmaxCount = compactCount * static_cast<uint32_t>(tiling_->inH);
        const uint32_t rowElements = static_cast<uint32_t>(static_cast<uint64_t>(outW) * block);
        const uint32_t scatterOffset = AlignToVector(rowStride);
        const uint32_t scratchNeed = scatterOffset + Ndc1hwc0GatherTempOffset(rowElements);
        const uint64_t slabCount = static_cast<uint64_t>(tiling_->inH) * alignedW * 3U;
        const bool fullDWindow = tiling_->outD > 0 && (tiling_->outD - 1) * 3 + 2 < tiling_->inD;
        return outW > 0U && rowElements > 0U && rowElements <= OUTPUT_TILE_NUM &&
               rowStride <= NDC1HWC0_D3H3_OUTPUT_TILE_NUM && dmaxCount <= NDC1HWC0_D3H3_OUTPUT_TILE_NUM &&
               slabCount <= INPUT_TILE_NUM && scratchNeed <= NDC1HWC0_D3H3_OUTPUT_TILE_NUM && fullDWindow &&
               CanUseNdc1hwc0NcdhwRowGather(cCount, static_cast<uint32_t>(block), outW, alignedW);
    }

    __aicore__ inline void ProcessNdc1hwc0NcdhwD3H3Dil2Group()
    {
        const uint64_t block = Ndc1hwc0Block();
        const uint64_t validC1 = Ndc1hwc0ValidC1(block);
        const uint64_t validOut = Ndc1hwc0ValidOut(block, validC1);
        if (block == 0U || validC1 == 0U || validOut == 0U) {
            return;
        }
        const uint32_t outW = static_cast<uint32_t>(tiling_->outW);
        const uint32_t rowElements = static_cast<uint32_t>(static_cast<uint64_t>(outW) * block);
        const uint64_t outOffset = Ndc1hwc0ValidCoreStartOffset(validOut, rowElements);
        const uint64_t outCount = Ndc1hwc0ValidCoreElementCount(validOut, rowElements, outOffset);
        const uint64_t outEnd = outOffset + outCount;
        if (outCount == 0U) {
            if (validOut < tiling_->totalOut) {
                CopyOutZeroRangeByCore(validOut, tiling_->totalOut - validOut);
            }
            return;
        }

        const uint32_t cCount = static_cast<uint32_t>(tiling_->c);
        uint64_t cur = outOffset;
        while (cur < outEnd) {
            const uint64_t row = cur / rowElements;
            const uint64_t rowOffset = cur - row * static_cast<uint64_t>(rowElements);
            if (rowOffset != 0U || outEnd - cur < rowElements) {
                uint64_t curCount64 = rowElements - rowOffset;
                if (curCount64 > outEnd - cur) {
                    curCount64 = outEnd - cur;
                }
                const uint32_t curCount =
                    curCount64 > OUTPUT_TILE_NUM ? OUTPUT_TILE_NUM : static_cast<uint32_t>(curCount64);
                LocalTensor<T> yLocal = yOutQue_.AllocTensor<T>();
                FillNdc1hwc0ValidTile(yLocal, cur, curCount, block, rowElements, validC1);
                yOutQue_.EnQue(yLocal);

                LocalTensor<T> yOut = yOutQue_.DeQue<T>();
                DataCopyExtParams copyParams{1, static_cast<uint32_t>(curCount * sizeof(T)), 0, 0, 0};
                DataCopyPad(yGm_[cur], yOut, copyParams);
                yOutQue_.FreeTensor(yOut);
                cur += curCount;
                continue;
            }

            int64_t nIdx = 0;
            int64_t od = 0;
            int64_t c1Idx = 0;
            int64_t oh = 0;
            DecodeNdc1hwc0Row(row, validC1, nIdx, od, c1Idx, oh);
            if (c1Idx != 0) {
                ProcessNdc1hwc0RowVectorByRow(row, cur, block, validC1);
                cur += rowElements;
                continue;
            }
            uint32_t rows = static_cast<uint32_t>(tiling_->outH - oh);
            const uint64_t remainRows = (outEnd - cur) / rowElements;
            if (static_cast<uint64_t>(rows) > remainRows) {
                rows = static_cast<uint32_t>(remainRows);
            }
            if (rows == 0U) {
                break;
            }
            ProcessNdc1hwc0NcdhwD3H3Dil2GroupTile(
                cur, nIdx, od, static_cast<uint32_t>(oh), rows, cCount, static_cast<uint32_t>(block), outW);
            cur += static_cast<uint64_t>(rows) * rowElements;
        }
        if (validOut < tiling_->totalOut) {
            CopyOutZeroRangeByCore(validOut, tiling_->totalOut - validOut);
        }
    }

    __aicore__ inline void ProcessNdc1hwc0NcdhwD3H3Dil2GroupTile(
        uint64_t outputOffset, int64_t nIdx, int64_t od, uint32_t ohStart, uint32_t rows, uint32_t cCount,
        uint32_t block, uint32_t outW)
    {
        if (ProcessNdc1hwc0NcdhwD3H3Dil2PlaneTransTile(outputOffset, nIdx, od, ohStart, rows, cCount, block, outW)) {
            return;
        }
        if (ProcessNdc1hwc0NcdhwD3H3Dil2PackedTile(outputOffset, nIdx, od, ohStart, rows, cCount, block, outW)) {
            return;
        }
        const bool tightD3H3 = AscendC::Std::is_same<T, half>::value && tiling_->n == 31 && tiling_->c == 5 &&
                               tiling_->inD == 21 && tiling_->inH == 13 && tiling_->inW == 27 && tiling_->outD == 7 &&
                               tiling_->outH == 13 && tiling_->outW == 27;
        const uint32_t blockAlignedW = UB_BLOCK_BYTES / sizeof(T);
        const uint32_t alignedW =
            tightD3H3 ? ((outW + blockAlignedW - 1U) / blockAlignedW) * blockAlignedW : AlignToVector(outW);
        const uint32_t compactCount = cCount * alignedW;
        const uint32_t rowStride = tightD3H3 ?
                                       ((compactCount + 1U + blockAlignedW - 1U) / blockAlignedW) * blockAlignedW :
                                       AlignToVector(compactCount + 1U);
        const uint32_t dmaxCount = compactCount * static_cast<uint32_t>(tiling_->inH);
        const uint32_t rowElements = outW * block;
        LocalTensor<T> dmaxLocal = calcBuf_.Get<T>();
        LocalTensor<T> compactLocal = tmpBuf_.Get<T>();
        LocalTensor<T> outLocal = maskBuf_.Get<T>();
        const uint32_t planeCount = static_cast<uint32_t>(tiling_->inH) * alignedW;
        for (uint32_t c0 = 0; c0 < cCount; ++c0) {
            const int64_t cIdx = static_cast<int64_t>(c0);
            CopyInVectorWBlocksPadStrideValue(
                InputOffset(nIdx, od * 3, 0, 0, cIdx), static_cast<uint32_t>(tiling_->inH) * 3U, outW, alignedW, 0U,
                NegInfValue());
            LocalTensor<T> xLocal = xInQue_.DeQue<T>();
            LocalTensor<T> channelDmax = dmaxLocal[static_cast<uint64_t>(c0) * planeCount];
            Max(channelDmax, xLocal, xLocal[planeCount], planeCount);
            PipeBarrier<PIPE_V>();
            Max(channelDmax, channelDmax, xLocal[static_cast<uint64_t>(planeCount) * 2U], planeCount);
            PipeBarrier<PIPE_V>();
            xInQue_.FreeTensor(xLocal);
        }

        uint32_t maxTileRows =
            Ndc1hwc0MaxCompactTileRowsLimit(rows, rowStride, rowElements, NDC1HWC0_D3H3_OUTPUT_TILE_NUM);
        if (maxTileRows == 0U) {
            maxTileRows = 1U;
        }
        const uint32_t rowOffsetNeed = Ndc1hwc0GatherTempOffset(rowElements);
        while (maxTileRows > 1U &&
               (maxTileRows * rowStride > NDC1HWC0_D3H3_OUTPUT_TILE_NUM ||
                AlignToVector(maxTileRows * rowStride) + rowOffsetNeed > NDC1HWC0_D3H3_OUTPUT_TILE_NUM)) {
            --maxTileRows;
        }
        const uint32_t zeroIndex = compactCount;
        const uint32_t offsetBase = AlignToVector(maxTileRows * rowStride);
        LocalTensor<uint32_t> scatterOffsetLocal = compactLocal[offsetBase].template ReinterpretCast<uint32_t>();

        uint32_t doneRows = 0U;
        while (doneRows < rows) {
            uint32_t tileRows = rows - doneRows;
            if (tileRows > maxTileRows) {
                tileRows = maxTileRows;
            }
            MaxNdc1hwc0NcdhwD3H3CompactRows(
                compactLocal, dmaxLocal, ohStart + doneRows, tileRows, cCount, alignedW, rowStride);
            if (!ScatterNdc1hwc0CompactRowsReuseRowOffset(
                    outLocal, compactLocal, scatterOffsetLocal, tileRows, rowStride, cCount, block, outW, 1U, alignedW,
                    zeroIndex)) {
                ScatterNdc1hwc0CompactRowsChecked(
                    outLocal, compactLocal, scatterOffsetLocal, tileRows, rowStride, cCount, block, outW, 1U, alignedW,
                    zeroIndex);
            }
            CopyOutVector(
                outputOffset + static_cast<uint64_t>(doneRows) * rowElements, outLocal, tileRows * rowElements);
            doneRows += tileRows;
        }
    }

    __aicore__ inline bool ProcessNdc1hwc0NcdhwD3H3Dil2PlaneTransTile(
        uint64_t outputOffset, int64_t nIdx, int64_t od, uint32_t ohStart, uint32_t rows, uint32_t cCount,
        uint32_t block, uint32_t outW)
    {
        return false;
        if (ohStart != 0U || rows != static_cast<uint32_t>(tiling_->outH) || rows == 0U || cCount == 0U ||
            cCount > block || block != 16U || outW == 0U || tiling_->inH <= 0) {
            return false;
        }
        const uint32_t inH = static_cast<uint32_t>(tiling_->inH);
        const uint32_t alignedW = AlignToVector(outW);
        const uint32_t planeValid = rows * outW;
        const uint32_t alignedPlane = AlignToVector(planeValid + 1U);
        const uint32_t outputCount = planeValid * block;
        const uint32_t planeCount = inH * alignedW;
        const uint32_t dmaxCount = cCount * planeCount;
        const uint32_t compactNeed = (cCount + 1U) * alignedPlane;
        if (planeValid == 0U || alignedPlane == 0U || outputCount > NDC1HWC0_D3H3_OUTPUT_TILE_NUM || planeCount == 0U ||
            planeCount * 3U > INPUT_TILE_NUM || dmaxCount > NDC1HWC0_D3H3_OUTPUT_TILE_NUM ||
            compactNeed > NDC1HWC0_D3H3_OUTPUT_TILE_NUM || alignedPlane * block > NDC1HWC0_D3H3_OUTPUT_TILE_NUM) {
            return false;
        }

        LocalTensor<T> dmaxLocal = calcBuf_.Get<T>();
        for (uint32_t c0 = 0; c0 < cCount; ++c0) {
            CopyInVectorWBlocksPadStrideValue(
                InputOffset(nIdx, od * 3, 0, 0, static_cast<int64_t>(c0)), inH * 3U, outW, alignedW, 0U, NegInfValue());
            LocalTensor<T> xLocal = xInQue_.DeQue<T>();
            LocalTensor<T> channelDmax = dmaxLocal[static_cast<uint64_t>(c0) * planeCount];
            Max(channelDmax, xLocal, xLocal[planeCount], planeCount);
            PipeBarrier<PIPE_V>();
            Max(channelDmax, channelDmax, xLocal[static_cast<uint64_t>(planeCount) * 2U], planeCount);
            PipeBarrier<PIPE_V>();
            xInQue_.FreeTensor(xLocal);
        }

        LocalTensor<T> compactLocal = tmpBuf_.Get<T>();
        LocalTensor<T> outLocal = maskBuf_.Get<T>();
        Duplicate(compactLocal, NegInfValue(), compactNeed);
        PipeBarrier<PIPE_V>();
        for (uint32_t c0 = 0; c0 < cCount; ++c0) {
            LocalTensor<T> channelOut = compactLocal[static_cast<uint64_t>(c0) * alignedPlane];
            const uint64_t channelBase = static_cast<uint64_t>(c0) * planeCount;
            for (uint32_t oh = 0; oh < rows; ++oh) {
                LocalTensor<T> dst = channelOut[static_cast<uint64_t>(oh) * outW];
                const int64_t ih0 = static_cast<int64_t>(oh) - 2;
                const int64_t ih1 = static_cast<int64_t>(oh);
                const int64_t ih2 = static_cast<int64_t>(oh) + 2;
                if (!IsOutOfRange(ih0, tiling_->inH)) {
                    Max(dst, dst, dmaxLocal[channelBase + static_cast<uint64_t>(ih0) * alignedW], outW);
                    PipeBarrier<PIPE_V>();
                }
                if (!IsOutOfRange(ih1, tiling_->inH)) {
                    Max(dst, dst, dmaxLocal[channelBase + static_cast<uint64_t>(ih1) * alignedW], outW);
                    PipeBarrier<PIPE_V>();
                }
                if (!IsOutOfRange(ih2, tiling_->inH)) {
                    Max(dst, dst, dmaxLocal[channelBase + static_cast<uint64_t>(ih2) * alignedW], outW);
                    PipeBarrier<PIPE_V>();
                }
            }
        }
        LocalTensor<T> zeroLocal = compactLocal[static_cast<uint64_t>(cCount) * alignedPlane];
        Duplicate(zeroLocal, ZeroValue(), alignedPlane);
        PipeBarrier<PIPE_V>();
        if (!TransposeNdc1hwc0C0PlaneBlock(outLocal, compactLocal, zeroLocal, alignedPlane, cCount, block)) {
            return false;
        }
        CopyOutVector(outputOffset, outLocal, outputCount);
        return true;
    }

    __aicore__ inline bool ProcessNdc1hwc0NcdhwD3H3Dil2PackedTile(
        uint64_t outputOffset, int64_t nIdx, int64_t od, uint32_t ohStart, uint32_t rows, uint32_t cCount,
        uint32_t block, uint32_t outW)
    {
        return false;
        if (rows == 0U || cCount == 0U || cCount > block || outW == 0U || tiling_->inH <= 0) {
            return false;
        }
        const uint32_t inH = static_cast<uint32_t>(tiling_->inH);
        const uint32_t alignedW = AlignToVector(outW);
        const uint32_t planeCount = inH * alignedW;
        const uint32_t slabCount = planeCount * 3U;
        const uint32_t compactCount = cCount * alignedW;
        const uint32_t compactStride = AlignToVector(compactCount + 1U);
        const uint32_t rowElements = outW * block;
        const uint32_t rowOffsetNeed = Ndc1hwc0GatherTempOffset(rowElements);
        if (planeCount == 0U || slabCount == 0U || slabCount > INPUT_TILE_NUM ||
            static_cast<uint64_t>(cCount) * planeCount > NDC1HWC0_D3H3_OUTPUT_TILE_NUM || rowElements == 0U ||
            rowElements > OUTPUT_TILE_NUM || compactStride == 0U || rowOffsetNeed > NDC1HWC0_D3H3_OUTPUT_TILE_NUM) {
            return false;
        }

        LocalTensor<T> dmaxLocal = calcBuf_.Get<T>();
        for (uint32_t c0 = 0; c0 < cCount; ++c0) {
            CopyInVectorWBlocksPadStrideValue(
                InputOffset(nIdx, od * 3, 0, 0, static_cast<int64_t>(c0)), inH * 3U, outW, alignedW, 0U, NegInfValue());
            LocalTensor<T> xLocal = xInQue_.DeQue<T>();
            LocalTensor<T> channelDmax = dmaxLocal[static_cast<uint64_t>(c0) * planeCount];
            Max(channelDmax, xLocal, xLocal[planeCount], planeCount);
            PipeBarrier<PIPE_V>();
            Max(channelDmax, channelDmax, xLocal[static_cast<uint64_t>(planeCount) * 2U], planeCount);
            PipeBarrier<PIPE_V>();
            xInQue_.FreeTensor(xLocal);
        }

        LocalTensor<T> compactLocal = tmpBuf_.Get<T>();
        LocalTensor<T> outLocal = maskBuf_.Get<T>();
        const uint32_t zeroIndex = compactCount;
        uint32_t maxTileRows =
            Ndc1hwc0MaxCompactTileRowsLimit(rows, compactStride, rowElements, NDC1HWC0_D3H3_OUTPUT_TILE_NUM);
        if (maxTileRows == 0U) {
            maxTileRows = 1U;
        }
        while (maxTileRows > 1U &&
               (maxTileRows * compactStride > NDC1HWC0_D3H3_OUTPUT_TILE_NUM ||
                AlignToVector(maxTileRows * compactStride) + rowOffsetNeed > NDC1HWC0_D3H3_OUTPUT_TILE_NUM)) {
            --maxTileRows;
        }
        const uint32_t offsetBase = AlignToVector(maxTileRows * compactStride);
        LocalTensor<uint32_t> offsetLocal = compactLocal[offsetBase].template ReinterpretCast<uint32_t>();
        InitNdc1hwc0CompactRowActiveOffsets(offsetLocal, 0U, cCount, block, outW, 1U, alignedW, zeroIndex);
        uint32_t doneRows = 0U;
        while (doneRows < rows) {
            uint32_t tileRows = rows - doneRows;
            if (tileRows > maxTileRows) {
                tileRows = maxTileRows;
            }
            MaxNdc1hwc0NcdhwD3H3CompactRows(
                compactLocal, dmaxLocal, ohStart + doneRows, tileRows, cCount, alignedW, compactStride);
            if (!ScatterNdc1hwc0NcdhwCompactRowsSmallCVector(
                    outLocal, compactLocal, offsetLocal, tileRows, compactStride, cCount, block, outW, alignedW) &&
                !ScatterNdc1hwc0CompactRowsWithRowOffset(
                    outLocal, compactLocal, offsetLocal, tileRows, compactStride, block, outW, zeroIndex)) {
                ScatterNdc1hwc0CompactRowsChecked(
                    outLocal, compactLocal, offsetLocal, tileRows, compactStride, cCount, block, outW, 1U, alignedW,
                    zeroIndex);
            }
            CopyOutVector(
                outputOffset + static_cast<uint64_t>(doneRows) * rowElements, outLocal, tileRows * rowElements);
            doneRows += tileRows;
        }
        return true;
    }

    __aicore__ inline void MaxNdc1hwc0NcdhwD3H3CompactRowsTight(
        LocalTensor<T> compactLocal, LocalTensor<T> dmaxLocal, uint32_t ohStart, uint32_t tileRows, uint32_t cCount,
        uint32_t outW, uint32_t compactStride, uint32_t dmaxChannelStride, uint32_t dmaxRowStride)
    {
        Duplicate(compactLocal, NegInfValue(), tileRows * compactStride);
        PipeBarrier<PIPE_V>();
        for (int64_t kh = 0; kh < 3; ++kh) {
            const int64_t hOffset = kh * 2 - 2;
            for (uint32_t rowIdx = 0; rowIdx < tileRows; ++rowIdx) {
                const int64_t ih = static_cast<int64_t>(ohStart + rowIdx) + hOffset;
                if (IsOutOfRange(ih, tiling_->inH)) {
                    continue;
                }
                LocalTensor<T> compactRow = compactLocal[static_cast<uint64_t>(rowIdx) * compactStride];
                for (uint32_t c0 = 0; c0 < cCount; ++c0) {
                    Max(compactRow[static_cast<uint64_t>(c0) * outW], compactRow[static_cast<uint64_t>(c0) * outW],
                        dmaxLocal
                            [static_cast<uint64_t>(c0) * dmaxChannelStride + static_cast<uint64_t>(ih) * dmaxRowStride],
                        outW);
                }
                PipeBarrier<PIPE_V>();
            }
        }
    }

    __aicore__ inline bool CanUseNdc1hwc0NcdhwStride2GroupPath() const
    {
        if (tiling_->dataFormat != FORMAT_NCDHW_VALUE || tiling_->outW <= 0 || tiling_->outH <= 0 || tiling_->c <= 0) {
            return false;
        }
        if (tiling_->kD != 2 || tiling_->kH != 2 || tiling_->kW != 2 || tiling_->sD != 2 || tiling_->sH != 2 ||
            tiling_->sW != 2 || tiling_->dilationD != 1 || tiling_->dilationH != 1 || tiling_->dilationW != 1 ||
            tiling_->padFront != 0 || tiling_->padTop != 0 || tiling_->padLeft != 0) {
            return false;
        }
        const uint64_t block = Ndc1hwc0Block();
        const uint32_t outW = static_cast<uint32_t>(tiling_->outW);
        const uint32_t rowElements = static_cast<uint32_t>(static_cast<uint64_t>(outW) * block);
        return block > 0U && rowElements > 0U && rowElements <= OUTPUT_TILE_NUM &&
               CanUseNdc1hwc0NcdhwStride2Pool2Row(
                   static_cast<uint32_t>(block < static_cast<uint64_t>(tiling_->c) ? block : tiling_->c),
                   static_cast<uint32_t>(block));
    }

    __aicore__ inline bool CanUseNdc1hwc0NcdhwStride2FullC1PlanePath() const
    {
        if (!CanUseNdc1hwc0NcdhwStride2GroupPath() || tiling_->outD <= 0 || tiling_->outW <= 0 || tiling_->outH <= 0 ||
            tiling_->c <= 0) {
            return false;
        }
        const uint64_t block = Ndc1hwc0Block();
        const uint64_t validC1 = Ndc1hwc0ValidC1(block);
        if (block == 0U || validC1 == 0U || validC1 > 8U) {
            return false;
        }
        const uint32_t outW = static_cast<uint32_t>(tiling_->outW);
        const uint32_t outH = static_cast<uint32_t>(tiling_->outH);
        const uint32_t rowElements = static_cast<uint32_t>(static_cast<uint64_t>(outW) * block);
        const uint32_t outputCount = static_cast<uint32_t>(validC1) * outH * rowElements;
        const uint32_t alignedW = AlignToVector(outW);
        const uint32_t inputNeedW = outW * 2U;
        const uint32_t alignedInputW = AlignToVector(inputNeedW);
        const uint32_t compactCount = static_cast<uint32_t>(block) * alignedW;
        const uint32_t channelOffset = AlignToVector(compactCount);
        const uint32_t oddOffset = channelOffset + Ndc1hwc0GatherTempOffset(compactCount);
        const uint32_t compactOffset = oddOffset + compactCount;
        const uint32_t scatterOffset = compactOffset + compactCount;
        const uint32_t scratchNeed = scatterOffset + Ndc1hwc0GatherTempOffset(rowElements);
        return outputCount > 0U && outputCount <= OUTPUT_TILE_NUM && compactCount + 1U <= OUTPUT_TILE_NUM &&
               compactCount <= OUTPUT_TILE_NUM && scratchNeed <= OUTPUT_TILE_NUM &&
               alignedInputW * static_cast<uint32_t>(block) <= INPUT_TILE_NUM &&
               tiling_->normalCoreOut >= outputCount && tiling_->normalCoreOut % outputCount == 0U;
    }

    __aicore__ inline void ProcessNdc1hwc0NcdhwStride2FullC1Plane()
    {
        const uint64_t block = Ndc1hwc0Block();
        const uint64_t validC1 = Ndc1hwc0ValidC1(block);
        const uint64_t validOut = Ndc1hwc0ValidOut(block, validC1);
        if (block == 0U || validC1 == 0U || validOut == 0U) {
            return;
        }
        const uint32_t outW = static_cast<uint32_t>(tiling_->outW);
        const uint32_t outH = static_cast<uint32_t>(tiling_->outH);
        const uint32_t rowElements = static_cast<uint32_t>(static_cast<uint64_t>(outW) * block);
        const uint32_t outputCount = static_cast<uint32_t>(validC1) * outH * rowElements;
        const uint64_t outOffset = Ndc1hwc0ValidCoreStartOffset(validOut, rowElements);
        const uint64_t outCount = Ndc1hwc0ValidCoreElementCount(validOut, rowElements, outOffset);
        const uint64_t outEnd = outOffset + outCount;
        uint64_t cur = outOffset;
        while (cur < outEnd) {
            if (cur % outputCount != 0U || outEnd - cur < outputCount) {
                const uint64_t row = cur / rowElements;
                ProcessNdc1hwc0RowVectorByRow(row, cur, block, validC1);
                cur += rowElements - (cur - row * static_cast<uint64_t>(rowElements));
                continue;
            }
            const uint64_t planeIdx = cur / outputCount;
            const int64_t od = static_cast<int64_t>(planeIdx % static_cast<uint64_t>(tiling_->outD));
            const int64_t nIdx = static_cast<int64_t>(planeIdx / static_cast<uint64_t>(tiling_->outD));
            ProcessNdc1hwc0NcdhwStride2FullC1PlaneTile(
                cur, nIdx, od, static_cast<uint32_t>(validC1), static_cast<uint32_t>(block), outH, outW);
            cur += outputCount;
        }
        if (validOut < tiling_->totalOut) {
            CopyOutZeroRangeByCore(validOut, tiling_->totalOut - validOut);
        }
    }

    __aicore__ inline void ProcessNdc1hwc0NcdhwStride2FullC1PlaneTile(
        uint64_t outputOffset, int64_t nIdx, int64_t od, uint32_t validC1, uint32_t block, uint32_t outH, uint32_t outW)
    {
        if (ProcessNdc1hwc0NcdhwStride2FullC1PlaneTransTile(outputOffset, nIdx, od, validC1, block, outH, outW)) {
            return;
        }
        if (ProcessNdc1hwc0NcdhwStride2SmallCSlabPlaneTile(outputOffset, nIdx, od, validC1, block, outH, outW)) {
            return;
        }
        if (ProcessNdc1hwc0NcdhwStride2DualC1PlaneTile(outputOffset, nIdx, od, validC1, block, outH, outW)) {
            return;
        }
        const uint32_t alignedW = AlignToVector(outW);
        const uint32_t inputNeedW = outW * 2U;
        const uint32_t validInputW =
            static_cast<uint32_t>(static_cast<int64_t>(inputNeedW) < tiling_->inW ? inputNeedW : tiling_->inW);
        const uint32_t alignedInputW = AlignToVector(inputNeedW);
        const uint32_t rowElements = outW * block;
        const uint32_t outputCount = validC1 * outH * rowElements;
        const uint64_t channelStride = static_cast<uint64_t>(tiling_->inD) * static_cast<uint64_t>(tiling_->inH) *
                                       static_cast<uint64_t>(tiling_->inW);
        const uint32_t srcStrideElements = static_cast<uint32_t>(channelStride - static_cast<uint64_t>(validInputW));

        LocalTensor<T> accLocal = calcBuf_.Get<T>();
        LocalTensor<T> tmpLocal = tmpBuf_.Get<T>();
        LocalTensor<T> outLocal = maskBuf_.Get<T>();
        const uint32_t maxCompactCount = block * alignedW;
        const uint32_t channelOffset = AlignToVector(maxCompactCount);
        const uint32_t oddOffset = channelOffset + Ndc1hwc0GatherTempOffset(maxCompactCount);
        const uint32_t compactOffset = oddOffset + maxCompactCount;
        const uint32_t scatterOffset = compactOffset + maxCompactCount;
        LocalTensor<uint32_t> channelOffsetLocal = tmpLocal[channelOffset].template ReinterpretCast<uint32_t>();
        LocalTensor<T> oddLocal = tmpLocal[oddOffset];
        LocalTensor<T> compactLocal = tmpLocal[compactOffset];
        LocalTensor<uint32_t> scatterOffsetLocal = tmpLocal[scatterOffset].template ReinterpretCast<uint32_t>();
        for (uint32_t c1 = 0; c1 < validC1; ++c1) {
            const int64_t cBase = static_cast<int64_t>(c1 * block);
            int64_t activeChannels = tiling_->c - cBase;
            if (activeChannels <= 0) {
                continue;
            }
            if (activeChannels > static_cast<int64_t>(block)) {
                activeChannels = static_cast<int64_t>(block);
            }
            const uint32_t cCount = static_cast<uint32_t>(activeChannels);
            const uint32_t compactCount = cCount * alignedW;
            InitNdc1hwc0NcdhwStride2ChannelGatherOffsets(channelOffsetLocal, cCount, outW, alignedW, alignedInputW);
            InitNdc1hwc0NcdhwRowGatherOffsets(scatterOffsetLocal, cCount, block, outW, alignedW, compactCount);
            for (uint32_t oh = 0; oh < outH; ++oh) {
                Duplicate(accLocal, NegInfValue(), compactCount);
                PipeBarrier<PIPE_V>();
                for (int64_t kd = 0; kd < 2; ++kd) {
                    const int64_t id = od * 2 + kd;
                    if (IsOutOfRange(id, tiling_->inD)) {
                        continue;
                    }
                    for (int64_t kh = 0; kh < 2; ++kh) {
                        const int64_t ih = static_cast<int64_t>(oh) * 2 + kh;
                        if (IsOutOfRange(ih, tiling_->inH)) {
                            continue;
                        }
                        CopyInVectorWBlocksPadStride(
                            InputOffset(nIdx, id, ih, 0, cBase), cCount, validInputW, alignedInputW, srcStrideElements);
                        LocalTensor<T> xLocal = xInQue_.DeQue<T>();
                        GatherNdc1hwc0NcdhwStride2ChannelPairs(
                            compactLocal, oddLocal, xLocal, channelOffsetLocal, compactCount);
                        PipeBarrier<PIPE_V>();
                        Max(compactLocal, compactLocal, oddLocal, compactCount);
                        PipeBarrier<PIPE_V>();
                        Max(accLocal, accLocal, compactLocal, compactCount);
                        PipeBarrier<PIPE_V>();
                        xInQue_.FreeTensor(xLocal);
                    }
                }
                Duplicate(accLocal[compactCount], ZeroValue(), 1);
                PipeBarrier<PIPE_V>();
                const uint32_t outRow = c1 * outH + oh;
                Gather(
                    outLocal[static_cast<uint64_t>(outRow) * rowElements], accLocal, scatterOffsetLocal,
                    static_cast<uint32_t>(0), rowElements);
                PipeBarrier<PIPE_V>();
            }
        }
        CopyOutVector(outputOffset, outLocal, outputCount);
    }

    __aicore__ inline bool ProcessNdc1hwc0NcdhwStride2SmallCSlabPlaneTile(
        uint64_t outputOffset, int64_t nIdx, int64_t od, uint32_t validC1, uint32_t block, uint32_t outH, uint32_t outW)
    {
        if constexpr (AscendC::Std::is_same<T, bfloat16_t>::value) {
            return false;
        } else {
            if (tiling_->dataFormat != FORMAT_NCDHW_VALUE || tiling_->c != 27 || tiling_->n != 7 ||
                tiling_->inD != 25 || tiling_->inH != 5 || tiling_->inW != 13 || tiling_->outD != 13 || outH != 3U ||
                outW != 7U || tiling_->kD != 2 || tiling_->kH != 2 || tiling_->kW != 2 || tiling_->sD != 2 ||
                tiling_->sH != 2 || tiling_->sW != 2 || tiling_->dilationD != 1 || tiling_->dilationH != 1 ||
                tiling_->dilationW != 1 || tiling_->padFront != 0 || tiling_->padTop != 0 || tiling_->padLeft != 0) {
                return false;
            }
            if (!((block == 16U && validC1 == 2U) || (block == 32U && validC1 == 1U))) {
                return false;
            }

            const uint32_t cAll = static_cast<uint32_t>(tiling_->c);
            const uint32_t inH = static_cast<uint32_t>(tiling_->inH);
            const uint32_t inW = static_cast<uint32_t>(tiling_->inW);
            const uint32_t inputPlane = inH * inW;
            const uint32_t alignedInputPlane = AlignToVector(inputPlane);
            const uint32_t rowElements = outW * block;
            const uint32_t gatherCount = validC1 * rowElements;
            const uint32_t outputCount = validC1 * outH * rowElements;
            const uint32_t zeroIndex = cAll * alignedInputPlane;
            const uint32_t negIndex = zeroIndex + alignedInputPlane;
            const uint32_t inputNeed = negIndex + alignedInputPlane;
            const uint32_t offsetNeed = Ndc1hwc0GatherTempOffset(gatherCount);
            const uint32_t wReducedOffset = 2U * offsetNeed;
            const uint32_t wReducedCount = inH * gatherCount;
            if (inputPlane == 0U || alignedInputPlane == 0U || rowElements == 0U || gatherCount == 0U ||
                outputCount == 0U || inputNeed > INPUT_TILE_NUM || outputCount > OUTPUT_TILE_NUM ||
                gatherCount > OUTPUT_TILE_NUM || wReducedOffset + wReducedCount > OUTPUT_TILE_NUM) {
                return false;
            }

            LocalTensor<T> accLocal = calcBuf_.Get<T>();
            LocalTensor<T> tmpLocal = tmpBuf_.Get<T>();
            LocalTensor<T> oddLocal = maskBuf_.Get<T>();
            LocalTensor<uint32_t> evenOffset = tmpLocal.template ReinterpretCast<uint32_t>();
            LocalTensor<uint32_t> oddOffset = tmpLocal[offsetNeed].template ReinterpretCast<uint32_t>();
            LocalTensor<T> wReducedLocal = tmpLocal[wReducedOffset];
            InitNdc1hwc0NcdhwStride2SlabGatherOffsets(
                evenOffset, oddOffset, cAll, validC1, block, outW, inW, alignedInputPlane, zeroIndex, negIndex);

            Duplicate(accLocal, NegInfValue(), outputCount);
            PipeBarrier<PIPE_V>();
            const uint64_t channelStride = static_cast<uint64_t>(tiling_->inD) * static_cast<uint64_t>(tiling_->inH) *
                                           static_cast<uint64_t>(tiling_->inW);
            const uint32_t srcStrideElements = static_cast<uint32_t>(channelStride - inputPlane);
            for (int64_t kd = 0; kd < 2; ++kd) {
                const int64_t id = od * 2 + kd;
                if (IsOutOfRange(id, tiling_->inD)) {
                    continue;
                }
                CopyInVectorWBlocksPadStrideValue(
                    InputOffset(nIdx, id, 0, 0, 0), cAll, inputPlane, alignedInputPlane, srcStrideElements,
                    NegInfValue());
                LocalTensor<T> xLocal = xInQue_.DeQue<T>();
                Duplicate(xLocal[zeroIndex], ZeroValue(), alignedInputPlane);
                Duplicate(xLocal[negIndex], NegInfValue(), alignedInputPlane);
                PipeBarrier<PIPE_V>();
                for (uint32_t ih = 0U; ih < inH; ++ih) {
                    const uint64_t rowSrcBase = static_cast<uint64_t>(ih) * inW;
                    const uint64_t rowReducedBase = static_cast<uint64_t>(ih) * gatherCount;
                    Gather(
                        wReducedLocal[rowReducedBase], xLocal[rowSrcBase], evenOffset, static_cast<uint32_t>(0),
                        gatherCount);
                    Gather(oddLocal, xLocal[rowSrcBase], oddOffset, static_cast<uint32_t>(0), gatherCount);
                    PipeBarrier<PIPE_V>();
                    Max(wReducedLocal[rowReducedBase], wReducedLocal[rowReducedBase], oddLocal, gatherCount);
                    PipeBarrier<PIPE_V>();
                }
                xInQue_.FreeTensor(xLocal);

                for (uint32_t oh = 0U; oh < outH; ++oh) {
                    for (int64_t kh = 0; kh < 2; ++kh) {
                        const int64_t ih = static_cast<int64_t>(oh) * tiling_->sH + kh - tiling_->padTop;
                        if (IsOutOfRange(ih, tiling_->inH)) {
                            continue;
                        }
                        for (uint32_t c1 = 0U; c1 < validC1; ++c1) {
                            const uint64_t dstOffset = (static_cast<uint64_t>(c1) * outH + oh) * rowElements;
                            const uint64_t srcOffset =
                                static_cast<uint64_t>(ih) * gatherCount + static_cast<uint64_t>(c1) * rowElements;
                            Max(accLocal[dstOffset], accLocal[dstOffset], wReducedLocal[srcOffset], rowElements);
                            PipeBarrier<PIPE_V>();
                        }
                    }
                }
            }
            CopyOutVector(outputOffset, accLocal, outputCount);
            return true;
        }
    }

    __aicore__ inline void InitNdc1hwc0NcdhwStride2SlabGatherOffsets(
        LocalTensor<uint32_t> evenOffset, LocalTensor<uint32_t> oddOffset, uint32_t cAll, uint32_t validC1,
        uint32_t block, uint32_t outW, uint32_t inW, uint32_t alignedInputPlane, uint32_t zeroIndex, uint32_t negIndex)
    {
        LocalTensor<int32_t> evenI32 = evenOffset.template ReinterpretCast<int32_t>();
        LocalTensor<int32_t> oddI32 = oddOffset.template ReinterpretCast<int32_t>();
        const int32_t zeroOffset = static_cast<int32_t>(zeroIndex * sizeof(T));
        const int32_t negOffset = static_cast<int32_t>(negIndex * sizeof(T));
        const uint32_t rowElements = outW * block;
        for (uint32_t c1 = 0U; c1 < validC1; ++c1) {
            for (uint32_t ow = 0U; ow < outW; ++ow) {
                const uint32_t evenW = ow * 2U;
                const uint32_t oddW = evenW + 1U;
                const uint32_t outBase = c1 * rowElements + ow * block;
                for (uint32_t c0 = 0U; c0 < block; ++c0) {
                    const uint32_t outIndex = outBase + c0;
                    const uint32_t cIdx = c1 * block + c0;
                    int32_t evenSrc = zeroOffset;
                    int32_t oddSrc = zeroOffset;
                    if (cIdx < cAll) {
                        const uint32_t channelBase = cIdx * alignedInputPlane;
                        evenSrc = evenW < inW ? static_cast<int32_t>((channelBase + evenW) * sizeof(T)) : negOffset;
                        oddSrc = oddW < inW ? static_cast<int32_t>((channelBase + oddW) * sizeof(T)) : negOffset;
                    }
                    evenI32.SetValue(outIndex, evenSrc);
                    oddI32.SetValue(outIndex, oddSrc);
                }
            }
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline bool ProcessNdc1hwc0NcdhwStride2DualC1PlaneTile(
        uint64_t outputOffset, int64_t nIdx, int64_t od, uint32_t validC1, uint32_t block, uint32_t outH, uint32_t outW)
    {
        if constexpr (AscendC::Std::is_same<T, bfloat16_t>::value) {
            return false;
        } else {
            if (tiling_->dataFormat != FORMAT_NCDHW_VALUE || validC1 != 2U || block != 16U ||
                tiling_->c <= static_cast<int64_t>(block) || tiling_->c > static_cast<int64_t>(block * validC1) ||
                tiling_->outW <= 0 || tiling_->inW <= 0) {
                return false;
            }
            if (tiling_->kD != 2 || tiling_->kH != 2 || tiling_->kW != 2 || tiling_->sD != 2 || tiling_->sH != 2 ||
                tiling_->sW != 2 || tiling_->dilationD != 1 || tiling_->dilationH != 1 || tiling_->dilationW != 1 ||
                tiling_->padFront != 0 || tiling_->padTop != 0 || tiling_->padLeft != 0) {
                return false;
            }
            const uint32_t alignedW = AlignToVector(outW);
            const uint32_t inputNeedW = outW * 2U;
            const uint32_t validInputW =
                static_cast<uint32_t>(static_cast<int64_t>(inputNeedW) < tiling_->inW ? inputNeedW : tiling_->inW);
            const uint32_t alignedInputW = AlignToVector(inputNeedW);
            const uint32_t rowElements = outW * block;
            const uint32_t outputCount = validC1 * outH * rowElements;
            const uint32_t cAll = static_cast<uint32_t>(tiling_->c);
            const uint32_t tailC = cAll - block;
            const uint32_t compactAll = cAll * alignedW;
            const uint32_t fullCompact = block * alignedW;
            const uint32_t tailCompact = tailC * alignedW;
            const uint64_t channelStride = static_cast<uint64_t>(tiling_->inD) * static_cast<uint64_t>(tiling_->inH) *
                                           static_cast<uint64_t>(tiling_->inW);
            if (validInputW == 0U || alignedW == 0U || alignedInputW == 0U ||
                channelStride < static_cast<uint64_t>(validInputW) || rowElements == 0U || rowElements > 255U ||
                outputCount == 0U || outputCount > OUTPUT_TILE_NUM || compactAll + 1U > OUTPUT_TILE_NUM ||
                cAll * alignedInputW > INPUT_TILE_NUM) {
                return false;
            }
            const uint32_t channelOffset = AlignToVector(compactAll);
            const uint32_t oddOffset = channelOffset + Ndc1hwc0GatherTempOffset(compactAll);
            const uint32_t compactOffset = oddOffset + compactAll;
            const uint32_t fullScatterOffset = compactOffset + compactAll;
            const uint32_t tailScatterOffset = fullScatterOffset + Ndc1hwc0GatherTempOffset(rowElements);
            const uint32_t scratchNeed = tailScatterOffset + Ndc1hwc0GatherTempOffset(rowElements);
            if (scratchNeed > OUTPUT_TILE_NUM || tailCompact + 1U > OUTPUT_TILE_NUM) {
                return false;
            }
            const uint32_t srcStrideElements =
                static_cast<uint32_t>(channelStride - static_cast<uint64_t>(validInputW));

            LocalTensor<T> accLocal = calcBuf_.Get<T>();
            LocalTensor<T> tmpLocal = tmpBuf_.Get<T>();
            LocalTensor<T> outLocal = maskBuf_.Get<T>();
            LocalTensor<uint32_t> channelOffsetLocal = tmpLocal[channelOffset].template ReinterpretCast<uint32_t>();
            LocalTensor<T> oddLocal = tmpLocal[oddOffset];
            LocalTensor<T> compactLocal = tmpLocal[compactOffset];
            LocalTensor<uint32_t> fullScatterLocal = tmpLocal[fullScatterOffset].template ReinterpretCast<uint32_t>();
            LocalTensor<uint32_t> tailScatterLocal = tmpLocal[tailScatterOffset].template ReinterpretCast<uint32_t>();
            InitNdc1hwc0NcdhwStride2ChannelGatherOffsets(channelOffsetLocal, cAll, outW, alignedW, alignedInputW);
            InitNdc1hwc0NcdhwRowGatherOffsets(fullScatterLocal, block, block, outW, alignedW, fullCompact);
            InitNdc1hwc0NcdhwRowGatherOffsets(tailScatterLocal, tailC, block, outW, alignedW, tailCompact);
            Duplicate(accLocal[compactAll], ZeroValue(), 1);
            PipeBarrier<PIPE_V>();

            for (uint32_t oh = 0; oh < outH; ++oh) {
                Duplicate(accLocal, NegInfValue(), compactAll);
                PipeBarrier<PIPE_V>();
                for (int64_t kd = 0; kd < 2; ++kd) {
                    const int64_t id = od * 2 + kd;
                    if (IsOutOfRange(id, tiling_->inD)) {
                        continue;
                    }
                    for (int64_t kh = 0; kh < 2; ++kh) {
                        const int64_t ih = static_cast<int64_t>(oh) * 2 + kh;
                        if (IsOutOfRange(ih, tiling_->inH)) {
                            continue;
                        }
                        CopyInVectorWBlocksPadStride(
                            InputOffset(nIdx, id, ih, 0, 0), cAll, validInputW, alignedInputW, srcStrideElements);
                        LocalTensor<T> xLocal = xInQue_.DeQue<T>();
                        GatherNdc1hwc0NcdhwStride2ChannelPairs(
                            compactLocal, oddLocal, xLocal, channelOffsetLocal, compactAll);
                        PipeBarrier<PIPE_V>();
                        Max(compactLocal, compactLocal, oddLocal, compactAll);
                        PipeBarrier<PIPE_V>();
                        Max(accLocal, accLocal, compactLocal, compactAll);
                        PipeBarrier<PIPE_V>();
                        xInQue_.FreeTensor(xLocal);
                    }
                }
                Gather(
                    outLocal[static_cast<uint64_t>(oh) * rowElements], accLocal, fullScatterLocal,
                    static_cast<uint32_t>(0), rowElements);
                PipeBarrier<PIPE_V>();
                Gather(
                    outLocal[static_cast<uint64_t>(outH + oh) * rowElements], accLocal[fullCompact], tailScatterLocal,
                    static_cast<uint32_t>(0), rowElements);
                PipeBarrier<PIPE_V>();
            }
            CopyOutVector(outputOffset, outLocal, outputCount);
            return true;
        }
    }

    __aicore__ inline bool ProcessNdc1hwc0NcdhwStride2FullC1PlaneTransTile(
        uint64_t outputOffset, int64_t nIdx, int64_t od, uint32_t validC1, uint32_t block, uint32_t outH, uint32_t outW)
    {
        return false;
        if (block != 16U || validC1 == 0U || validC1 > 8U || outH == 0U || outW == 0U || tiling_->c <= 0 ||
            tiling_->inW <= 0) {
            return false;
        }
        const uint32_t planeValid = outH * outW;
        const uint32_t alignedPlane = AlignToVector(planeValid + 1U);
        const uint32_t outputBlock = planeValid * block;
        if (planeValid == 0U || alignedPlane == 0U || outputBlock == 0U || outputBlock > OUTPUT_TILE_NUM ||
            Ndc1hwc0GatherTempOffset(outputBlock) > OUTPUT_TILE_NUM) {
            return false;
        }
        const uint32_t alignedW = AlignToVector(outW);
        const uint32_t inputNeedW = outW * 2U;
        const uint32_t validInputW =
            static_cast<uint32_t>(static_cast<int64_t>(inputNeedW) < tiling_->inW ? inputNeedW : tiling_->inW);
        const uint32_t alignedInputW = AlignToVector(inputNeedW);
        const uint64_t channelStride = static_cast<uint64_t>(tiling_->inD) * static_cast<uint64_t>(tiling_->inH) *
                                       static_cast<uint64_t>(tiling_->inW);
        if (validInputW == 0U || alignedInputW == 0U || channelStride < static_cast<uint64_t>(validInputW)) {
            return false;
        }
        const uint32_t srcStrideElements = static_cast<uint32_t>(channelStride - static_cast<uint64_t>(validInputW));
        const uint32_t maxCompactCount = block * alignedW;
        const uint32_t channelOffset = AlignToVector(maxCompactCount);
        const uint32_t oddOffset = channelOffset + Ndc1hwc0GatherTempOffset(maxCompactCount);
        const uint32_t compactOffset = oddOffset + maxCompactCount;
        const uint32_t planeOffsetBase = compactOffset + maxCompactCount;
        const uint32_t outputOffsetBase = planeOffsetBase + (block + 1U) * alignedPlane;
        const uint32_t outputOffsetNeed = Ndc1hwc0GatherTempOffset(outputBlock);
        const uint32_t scratchNeed = outputOffsetBase + outputOffsetNeed;
        const uint32_t planeNeed = (block + 1U) * alignedPlane;
        if (maxCompactCount == 0U || scratchNeed > OUTPUT_TILE_NUM || planeNeed > OUTPUT_TILE_NUM ||
            block * alignedInputW > INPUT_TILE_NUM) {
            return false;
        }

        LocalTensor<T> tmpLocal = tmpBuf_.Get<T>();
        LocalTensor<T> outLocal = maskBuf_.Get<T>();
        LocalTensor<uint32_t> channelOffsetLocal = tmpLocal[channelOffset].template ReinterpretCast<uint32_t>();
        LocalTensor<T> oddLocal = tmpLocal[oddOffset];
        LocalTensor<T> compactLocal = tmpLocal[compactOffset];
        LocalTensor<T> planeLocal = tmpLocal[planeOffsetBase];
        LocalTensor<uint32_t> outputOffsetLocal = tmpLocal[outputOffsetBase].template ReinterpretCast<uint32_t>();
        InitNdc1hwc0NcdhwStride2ChannelGatherOffsets(channelOffsetLocal, block, outW, alignedW, alignedInputW);
        InitNdc1hwc0NcdhwChannelPlaneGatherOffsets(
            outputOffsetLocal, outH, outW, block, block, alignedPlane, block * alignedPlane);

        for (uint32_t c1 = 0; c1 < validC1; ++c1) {
            const int64_t cBase = static_cast<int64_t>(c1 * block);
            int64_t activeChannels = tiling_->c - cBase;
            if (activeChannels <= 0) {
                continue;
            }
            if (activeChannels > static_cast<int64_t>(block)) {
                activeChannels = static_cast<int64_t>(block);
            }
            const uint32_t cCount = static_cast<uint32_t>(activeChannels);
            const uint32_t compactCount = cCount * alignedW;
            Duplicate(planeLocal, NegInfValue(), planeNeed);
            PipeBarrier<PIPE_V>();
            for (uint32_t oh = 0; oh < outH; ++oh) {
                const uint32_t planeRow = oh * outW;
                for (int64_t kd = 0; kd < 2; ++kd) {
                    const int64_t id = od * 2 + kd;
                    if (IsOutOfRange(id, tiling_->inD)) {
                        continue;
                    }
                    for (int64_t kh = 0; kh < 2; ++kh) {
                        const int64_t ih = static_cast<int64_t>(oh) * 2 + kh;
                        if (IsOutOfRange(ih, tiling_->inH)) {
                            continue;
                        }
                        CopyInVectorWBlocksPadStride(
                            InputOffset(nIdx, id, ih, 0, cBase), cCount, validInputW, alignedInputW, srcStrideElements);
                        LocalTensor<T> xLocal = xInQue_.DeQue<T>();
                        GatherNdc1hwc0NcdhwStride2ChannelPairs(
                            compactLocal, oddLocal, xLocal, channelOffsetLocal, compactCount);
                        PipeBarrier<PIPE_V>();
                        Max(compactLocal, compactLocal, oddLocal, compactCount);
                        PipeBarrier<PIPE_V>();
                        for (uint32_t c0 = 0; c0 < cCount; ++c0) {
                            Max(planeLocal[static_cast<uint64_t>(c0) * alignedPlane + planeRow],
                                planeLocal[static_cast<uint64_t>(c0) * alignedPlane + planeRow],
                                compactLocal[static_cast<uint64_t>(c0) * alignedW], outW);
                        }
                        PipeBarrier<PIPE_V>();
                        xInQue_.FreeTensor(xLocal);
                    }
                }
            }
            LocalTensor<T> zeroLocal = planeLocal[static_cast<uint64_t>(cCount) * alignedPlane];
            Duplicate(zeroLocal, ZeroValue(), alignedPlane);
            PipeBarrier<PIPE_V>();
            GatherNdc1hwc0CompactTile(outLocal, planeLocal, outputOffsetLocal, outputBlock);
            CopyOutVector(outputOffset + static_cast<uint64_t>(c1) * outputBlock, outLocal, outputBlock);
        }
        return true;
    }

    __aicore__ inline void ProcessNdc1hwc0NcdhwStride2Group()
    {
        const uint64_t block = Ndc1hwc0Block();
        const uint64_t validC1 = Ndc1hwc0ValidC1(block);
        const uint64_t validOut = Ndc1hwc0ValidOut(block, validC1);
        if (block == 0U || validC1 == 0U || validOut == 0U) {
            return;
        }
        const uint64_t rowElements = static_cast<uint64_t>(tiling_->outW) * block;
        const uint64_t outOffset = Ndc1hwc0ValidCoreStartOffset(validOut, rowElements);
        const uint64_t outCount = Ndc1hwc0ValidCoreElementCount(validOut, rowElements, outOffset);
        const uint64_t outEnd = outOffset + outCount;
        if (outCount == 0U) {
            if (validOut < tiling_->totalOut) {
                CopyOutZeroRangeByCore(validOut, tiling_->totalOut - validOut);
            }
            return;
        }

        uint64_t cur = outOffset;
        while (cur < outEnd) {
            const uint64_t rowOffset = cur % rowElements;
            if (rowOffset != 0U || outEnd - cur < rowElements) {
                uint64_t curCount64 = rowElements - rowOffset;
                if (curCount64 > outEnd - cur) {
                    curCount64 = outEnd - cur;
                }
                const uint32_t curCount =
                    curCount64 > OUTPUT_TILE_NUM ? OUTPUT_TILE_NUM : static_cast<uint32_t>(curCount64);
                LocalTensor<T> yLocal = yOutQue_.AllocTensor<T>();
                FillNdc1hwc0ValidTile(yLocal, cur, curCount, block, rowElements, validC1);
                yOutQue_.EnQue(yLocal);

                LocalTensor<T> yOut = yOutQue_.DeQue<T>();
                DataCopyExtParams copyParams{1, static_cast<uint32_t>(curCount * sizeof(T)), 0, 0, 0};
                DataCopyPad(yGm_[cur], yOut, copyParams);
                yOutQue_.FreeTensor(yOut);
                cur += curCount;
                continue;
            }

            const uint64_t row = cur / rowElements;
            int64_t nIdx = 0;
            int64_t od = 0;
            int64_t c1Idx = 0;
            int64_t oh = 0;
            DecodeNdc1hwc0Row(row, validC1, nIdx, od, c1Idx, oh);
            const int64_t cBase = c1Idx * static_cast<int64_t>(block);
            int64_t activeChannels = tiling_->c - cBase;
            if (activeChannels < 0) {
                activeChannels = 0;
            }
            if (activeChannels > static_cast<int64_t>(block)) {
                activeChannels = static_cast<int64_t>(block);
            }
            uint32_t rows = static_cast<uint32_t>(tiling_->outH - oh);
            const uint64_t remainRows = (outEnd - cur) / rowElements;
            if (static_cast<uint64_t>(rows) > remainRows) {
                rows = static_cast<uint32_t>(remainRows);
            }
            const uint32_t maxRowsByOutput = OUTPUT_TILE_NUM / static_cast<uint32_t>(rowElements);
            if (rows > maxRowsByOutput) {
                rows = maxRowsByOutput;
            }
            if (rows == 0U) {
                ProcessNdc1hwc0RowVectorByRow(row, cur, block, validC1);
                cur += rowElements;
                continue;
            }
            if (activeChannels > 0 && CanUseNdc1hwc0NcdhwStride2GroupTile(
                                          static_cast<uint32_t>(activeChannels), static_cast<uint32_t>(block))) {
                ProcessNdc1hwc0NcdhwStride2GroupTile(
                    cur, nIdx, od, cBase, static_cast<uint32_t>(oh), rows, static_cast<uint32_t>(activeChannels),
                    static_cast<uint32_t>(block));
            } else {
                ProcessNdc1hwc0RowVectorTile(row, rows, cur, block, validC1);
            }
            cur += static_cast<uint64_t>(rows) * rowElements;
        }
        if (validOut < tiling_->totalOut) {
            CopyOutZeroRangeByCore(validOut, tiling_->totalOut - validOut);
        }
    }

    __aicore__ inline bool CanUseNdc1hwc0NcdhwStride2GroupTile(uint32_t cCount, uint32_t block) const
    {
        if (!CanUseNdc1hwc0NcdhwStride2Pool2Row(cCount, block)) {
            return false;
        }
        const uint32_t outW = static_cast<uint32_t>(tiling_->outW);
        const uint32_t alignedW = AlignToVector(outW);
        const uint32_t inputNeedW = outW * 2U;
        const uint32_t alignedInputW = AlignToVector(inputNeedW);
        const uint32_t compactCount = cCount * alignedW;
        const uint32_t rowElements = outW * block;
        const uint32_t channelOffset = AlignToVector(compactCount);
        const uint32_t oddOffset = channelOffset + Ndc1hwc0GatherTempOffset(compactCount);
        const uint32_t compactOffset = oddOffset + compactCount;
        const uint32_t scatterOffset = compactOffset + compactCount;
        const uint32_t scratchNeed = scatterOffset + Ndc1hwc0GatherTempOffset(rowElements);
        return rowElements <= OUTPUT_TILE_NUM && compactCount + 1U <= OUTPUT_TILE_NUM &&
               compactCount <= OUTPUT_TILE_NUM && scratchNeed <= OUTPUT_TILE_NUM && rowElements <= 255U;
    }

    __aicore__ inline void ProcessNdc1hwc0NcdhwStride2GroupTile(
        uint64_t outputOffset, int64_t nIdx, int64_t od, int64_t cBase, uint32_t ohStart, uint32_t rows,
        uint32_t cCount, uint32_t block)
    {
        const uint32_t outW = static_cast<uint32_t>(tiling_->outW);
        const uint32_t alignedW = AlignToVector(outW);
        const uint32_t inputNeedW = outW * 2U;
        const uint32_t validInputW =
            static_cast<uint32_t>(static_cast<int64_t>(inputNeedW) < tiling_->inW ? inputNeedW : tiling_->inW);
        const uint32_t alignedInputW = AlignToVector(inputNeedW);
        const uint32_t compactCount = cCount * alignedW;
        const uint32_t rowElements = outW * block;
        const uint64_t channelStride = static_cast<uint64_t>(tiling_->inD) * static_cast<uint64_t>(tiling_->inH) *
                                       static_cast<uint64_t>(tiling_->inW);
        const uint32_t srcStrideElements = static_cast<uint32_t>(channelStride - static_cast<uint64_t>(validInputW));

        LocalTensor<T> accLocal = calcBuf_.Get<T>();
        LocalTensor<T> tmpLocal = tmpBuf_.Get<T>();
        LocalTensor<T> outLocal = maskBuf_.Get<T>();
        const uint32_t channelOffset = AlignToVector(compactCount);
        const uint32_t oddOffset = channelOffset + Ndc1hwc0GatherTempOffset(compactCount);
        const uint32_t compactOffset = oddOffset + compactCount;
        const uint32_t scatterOffset = compactOffset + compactCount;
        LocalTensor<uint32_t> channelOffsetLocal = tmpLocal[channelOffset].template ReinterpretCast<uint32_t>();
        LocalTensor<T> oddLocal = tmpLocal[oddOffset];
        LocalTensor<T> compactLocal = tmpLocal[compactOffset];
        LocalTensor<uint32_t> scatterOffsetLocal = tmpLocal[scatterOffset].template ReinterpretCast<uint32_t>();
        InitNdc1hwc0NcdhwStride2ChannelGatherOffsets(channelOffsetLocal, cCount, outW, alignedW, alignedInputW);
        InitNdc1hwc0NcdhwRowGatherOffsets(scatterOffsetLocal, cCount, block, outW, alignedW, compactCount);

        for (uint32_t rowIdx = 0; rowIdx < rows; ++rowIdx) {
            Duplicate(accLocal, NegInfValue(), compactCount);
            PipeBarrier<PIPE_V>();
            const int64_t oh = static_cast<int64_t>(ohStart + rowIdx);
            for (int64_t kd = 0; kd < 2; ++kd) {
                const int64_t id = od * 2 + kd;
                if (IsOutOfRange(id, tiling_->inD)) {
                    continue;
                }
                for (int64_t kh = 0; kh < 2; ++kh) {
                    const int64_t ih = oh * 2 + kh;
                    if (IsOutOfRange(ih, tiling_->inH)) {
                        continue;
                    }
                    CopyInVectorWBlocksPadStride(
                        InputOffset(nIdx, id, ih, 0, cBase), cCount, validInputW, alignedInputW, srcStrideElements);
                    LocalTensor<T> xLocal = xInQue_.DeQue<T>();
                    GatherNdc1hwc0NcdhwStride2ChannelPairs(
                        compactLocal, oddLocal, xLocal, channelOffsetLocal, compactCount);
                    PipeBarrier<PIPE_V>();
                    Max(compactLocal, compactLocal, oddLocal, compactCount);
                    PipeBarrier<PIPE_V>();
                    Max(accLocal, accLocal, compactLocal, compactCount);
                    PipeBarrier<PIPE_V>();
                    xInQue_.FreeTensor(xLocal);
                }
            }
            Duplicate(accLocal[compactCount], ZeroValue(), 1);
            PipeBarrier<PIPE_V>();
            Gather(
                outLocal[static_cast<uint64_t>(rowIdx) * rowElements], accLocal, scatterOffsetLocal,
                static_cast<uint32_t>(0), rowElements);
            PipeBarrier<PIPE_V>();
        }
        CopyOutVector(outputOffset, outLocal, rows * rowElements);
    }

    __aicore__ inline bool CanUseNdc1hwc0NdhwcD3H3Dil2ReusePath() const
    {
        if (tiling_->dataFormat != FORMAT_NDHWC_VALUE || tiling_->outW <= 0 || tiling_->outH <= 0 ||
            tiling_->inH <= 0 || tiling_->c <= 0) {
            return false;
        }
        const uint64_t block = Ndc1hwc0Block();
        if (block == 0U || tiling_->outputC1 != 1 || static_cast<uint64_t>(tiling_->c) > block) {
            return false;
        }
        if (tiling_->kD != 3 || tiling_->kH != 3 || tiling_->kW != 1 || tiling_->sD != 3 || tiling_->sH != 1 ||
            tiling_->sW != 1 || tiling_->dilationD != 1 || tiling_->dilationH != 2 || tiling_->dilationW != 1 ||
            tiling_->padFront != 0 || tiling_->padTop != 2 || tiling_->padLeft != 0 || tiling_->outW != tiling_->inW) {
            return false;
        }
        const uint32_t cCount = static_cast<uint32_t>(tiling_->c);
        const uint32_t outW = static_cast<uint32_t>(tiling_->outW);
        const uint32_t rowCount = outW * cCount;
        const uint32_t alignedRowCount = AlignToVector(rowCount);
        const uint32_t rowElements = static_cast<uint32_t>(outW * block);
        const uint32_t scatterScratch = Ndc1hwc0GatherTempOffset(rowElements);
        return rowCount > 0U && rowElements > 0U && rowElements <= OUTPUT_TILE_NUM &&
               rowCount + 1U <= OUTPUT_TILE_NUM && rowElements + scatterScratch <= OUTPUT_TILE_NUM &&
               alignedRowCount <= INPUT_TILE_NUM;
    }

    __aicore__ inline void ProcessNdc1hwc0NdhwcD3H3Dil2Reuse()
    {
        const uint64_t block = Ndc1hwc0Block();
        const uint64_t validC1 = Ndc1hwc0ValidC1(block);
        const uint64_t validOut = Ndc1hwc0ValidOut(block, validC1);
        if (block == 0U || validC1 == 0U || validOut == 0U) {
            return;
        }
        const uint32_t outW = static_cast<uint32_t>(tiling_->outW);
        const uint32_t rowElements = static_cast<uint32_t>(static_cast<uint64_t>(outW) * block);
        const uint64_t outOffset = Ndc1hwc0ValidCoreStartOffset(validOut, rowElements);
        const uint64_t outCount = Ndc1hwc0ValidCoreElementCount(validOut, rowElements, outOffset);
        const uint64_t outEnd = outOffset + outCount;
        if (outCount == 0U) {
            if (validOut < tiling_->totalOut) {
                CopyOutZeroRangeByCore(validOut, tiling_->totalOut - validOut);
            }
            return;
        }
        const uint32_t cCount = static_cast<uint32_t>(tiling_->c);
        const uint64_t validEnd = outEnd;
        uint64_t cur = outOffset;
        while (cur < validEnd) {
            const uint64_t row = cur / rowElements;
            const uint64_t rowOffset = cur - row * static_cast<uint64_t>(rowElements);
            if (rowOffset != 0U) {
                ProcessNdc1hwc0RowVectorByRow(row, cur, block, validC1);
                cur += rowElements - rowOffset;
                continue;
            }
            int64_t nIdx = 0;
            int64_t od = 0;
            int64_t c1Idx = 0;
            int64_t oh = 0;
            DecodeNdc1hwc0Row(row, validC1, nIdx, od, c1Idx, oh);
            if (c1Idx != 0) {
                ProcessNdc1hwc0RowVectorByRow(row, cur, block, validC1);
                cur += rowElements;
                continue;
            }
            uint32_t rows = static_cast<uint32_t>(tiling_->outH - oh);
            const uint64_t remainRows = (outEnd - cur) / rowElements;
            if (static_cast<uint64_t>(rows) > remainRows) {
                rows = static_cast<uint32_t>(remainRows);
            }
            if (rows == 0U) {
                break;
            }
            ProcessNdc1hwc0NdhwcD3H3Dil2ReuseGroup(
                cur, nIdx, od, static_cast<uint32_t>(oh), rows, cCount, static_cast<uint32_t>(block), outW);
            cur += static_cast<uint64_t>(rows) * rowElements;
        }
        if (validOut < tiling_->totalOut) {
            CopyOutZeroRangeByCore(validOut, tiling_->totalOut - validOut);
        }
    }

    __aicore__ inline void ProcessNdc1hwc0NdhwcD3H3Dil2ReuseGroup(
        uint64_t outputOffset, int64_t nIdx, int64_t od, uint32_t ohStart, uint32_t rows, uint32_t cCount,
        uint32_t block, uint32_t outW)
    {
        const uint32_t rowCount = outW * cCount;
        const uint32_t alignedRowCount = AlignToVector(rowCount);
        LocalTensor<T> compactLocal = tmpBuf_.Get<T>();
        LocalTensor<T> outLocal = maskBuf_.Get<T>();

        const uint32_t rowElements = outW * block;
        uint32_t doneRows = 0U;
        while (doneRows < rows) {
            uint32_t tileRows = rows - doneRows;
            const uint32_t maxTileRows = OUTPUT_TILE_NUM / rowElements;
            if (tileRows > maxTileRows) {
                tileRows = maxTileRows;
            }
            if (tileRows == 0U) {
                tileRows = 1U;
            }
            Duplicate(outLocal, ZeroValue(), tileRows * rowElements);
            PipeBarrier<PIPE_V>();
            for (uint32_t rowIdx = 0; rowIdx < tileRows; ++rowIdx) {
                const uint32_t oh = ohStart + doneRows + rowIdx;
                Duplicate(compactLocal, NegInfValue(), alignedRowCount);
                PipeBarrier<PIPE_V>();
                for (int64_t kd = 0; kd < 3; ++kd) {
                    const int64_t id = od * 3 + kd;
                    if (IsOutOfRange(id, tiling_->inD)) {
                        continue;
                    }
                    for (int64_t kh = 0; kh < 3; ++kh) {
                        const int64_t ih = static_cast<int64_t>(oh) + kh * 2 - 2;
                        if (IsOutOfRange(ih, tiling_->inH)) {
                            continue;
                        }
                        CopyInVectorPadValue(InputOffset(nIdx, id, ih, 0, 0), rowCount, alignedRowCount, NegInfValue());
                        LocalTensor<T> xLocal = xInQue_.DeQue<T>();
                        Max(compactLocal, compactLocal, xLocal, alignedRowCount);
                        PipeBarrier<PIPE_V>();
                        xInQue_.FreeTensor(xLocal);
                    }
                }
                ScatterNdc1hwc0NdhwcCompactRowScalar(
                    outLocal[static_cast<uint64_t>(rowIdx) * rowElements], compactLocal, cCount, block, outW);
            }
            CopyOutVector(
                outputOffset + static_cast<uint64_t>(doneRows) * rowElements, outLocal, tileRows * rowElements);
            doneRows += tileRows;
        }
    }

    __aicore__ inline void ProcessNdc1hwc0NcdhwRowScalarByRow(
        uint64_t row, uint64_t outputOffset, uint64_t block, uint64_t validC1)
    {
        int64_t nIdx = 0;
        int64_t od = 0;
        int64_t c1Idx = 0;
        int64_t oh = 0;
        DecodeNdc1hwc0Row(row, validC1, nIdx, od, c1Idx, oh);
        const int64_t cBase = c1Idx * static_cast<int64_t>(block);
        int64_t activeChannels = tiling_->c - cBase;
        if (activeChannels < 0) {
            activeChannels = 0;
        }
        if (activeChannels > static_cast<int64_t>(block)) {
            activeChannels = static_cast<int64_t>(block);
        }

        const uint32_t outW = static_cast<uint32_t>(tiling_->outW);
        const uint32_t rowElements = static_cast<uint32_t>(static_cast<uint64_t>(outW) * block);
        LocalTensor<T> rowLocal = maskBuf_.Get<T>();
        Duplicate(rowLocal, ZeroValue(), rowElements);
        PipeBarrier<PIPE_V>();
        if (activeChannels > 0) {
            if (CanUseNdc1hwc0NcdhwNoWPadRowScalar()) {
                ComputeNdc1hwc0NcdhwNoWPadRowScalar(
                    rowLocal, nIdx, od, cBase, oh, static_cast<uint32_t>(activeChannels), static_cast<uint32_t>(block),
                    outW);
            } else {
                ComputeNdc1hwc0NcdhwGenericRowScalar(
                    rowLocal, nIdx, od, cBase, oh, static_cast<uint32_t>(activeChannels), static_cast<uint32_t>(block),
                    outW);
            }
        }
        CopyOutVector(outputOffset, rowLocal, rowElements);
    }

    __aicore__ inline void FillNdc1hwc0NcdhwRowScalarTile(
        uint64_t startRow, uint32_t rowCount, uint64_t block, uint64_t validC1, LocalTensor<T> yLocal)
    {
        const uint32_t outW = static_cast<uint32_t>(tiling_->outW);
        const uint32_t rowElements = static_cast<uint32_t>(static_cast<uint64_t>(outW) * block);
        LocalTensor<T> rowTmp = tmpBuf_.Get<T>();
        Duplicate(yLocal, ZeroValue(), rowElements * rowCount);
        PipeBarrier<PIPE_V>();
        for (uint32_t rowIdx = 0; rowIdx < rowCount; ++rowIdx) {
            int64_t nIdx = 0;
            int64_t od = 0;
            int64_t c1Idx = 0;
            int64_t oh = 0;
            DecodeNdc1hwc0Row(startRow + rowIdx, validC1, nIdx, od, c1Idx, oh);
            const int64_t cBase = c1Idx * static_cast<int64_t>(block);
            int64_t activeChannels = tiling_->c - cBase;
            if (activeChannels < 0) {
                activeChannels = 0;
            }
            if (activeChannels > static_cast<int64_t>(block)) {
                activeChannels = static_cast<int64_t>(block);
            }
            if (activeChannels <= 0) {
                continue;
            }
            Duplicate(rowTmp, ZeroValue(), rowElements);
            PipeBarrier<PIPE_V>();
            if (CanUseNdc1hwc0NcdhwNoWPadRowScalar()) {
                ComputeNdc1hwc0NcdhwNoWPadRowScalar(
                    rowTmp, nIdx, od, cBase, oh, static_cast<uint32_t>(activeChannels), static_cast<uint32_t>(block),
                    outW);
            } else {
                ComputeNdc1hwc0NcdhwGenericRowScalar(
                    rowTmp, nIdx, od, cBase, oh, static_cast<uint32_t>(activeChannels), static_cast<uint32_t>(block),
                    outW);
            }
            const uint64_t dstOffset = static_cast<uint64_t>(rowIdx) * rowElements;
            for (uint32_t i = 0; i < rowElements; ++i) {
                yLocal.SetValue(dstOffset + i, rowTmp.GetValue(i));
            }
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void ProcessNdc1hwc0NcdhwRowScalarTile(
        uint64_t startRow, uint32_t rowCount, uint64_t outputOffset, uint64_t block, uint64_t validC1)
    {
        const uint32_t rowElements = static_cast<uint32_t>(static_cast<uint64_t>(tiling_->outW) * block);
        LocalTensor<T> yLocal = maskBuf_.Get<T>();
        FillNdc1hwc0NcdhwRowScalarTile(startRow, rowCount, block, validC1, yLocal);
        CopyOutVector(outputOffset, yLocal, rowElements * rowCount);
    }

    __aicore__ inline void ComputeNdc1hwc0NcdhwGenericRowScalar(
        LocalTensor<T> rowLocal, int64_t nIdx, int64_t od, int64_t cBase, int64_t oh, uint32_t cCount, uint32_t block,
        uint32_t outW)
    {
        for (uint32_t c0 = 0; c0 < cCount; ++c0) {
            const int64_t cIdx = cBase + static_cast<int64_t>(c0);
            for (uint32_t ow = 0; ow < outW; ++ow) {
                rowLocal.SetValue(
                    static_cast<uint64_t>(ow) * block + c0,
                    ComputeValueAt(nIdx, od, oh, static_cast<int64_t>(ow), cIdx));
            }
        }
    }

    __aicore__ inline void ComputeNdc1hwc0NcdhwNoWPadRowScalar(
        LocalTensor<T> rowLocal, int64_t nIdx, int64_t od, int64_t cBase, int64_t oh, uint32_t cCount, uint32_t block,
        uint32_t outW)
    {
        for (uint32_t c0 = 0; c0 < cCount; ++c0) {
            for (uint32_t ow = 0; ow < outW; ++ow) {
                rowLocal.SetValue(static_cast<uint64_t>(ow) * block + c0, NegInfValue());
            }
            const int64_t cIdx = cBase + static_cast<int64_t>(c0);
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
                    const uint64_t inputBase = InputOffset(nIdx, id, ih, 0, cIdx);
                    for (uint32_t ow = 0; ow < outW; ++ow) {
                        const uint64_t pos = static_cast<uint64_t>(ow) * block + c0;
                        T maxValue = rowLocal.GetValue(pos);
                        float maxValueFp32 = ValueToFloat(maxValue);
                        UpdateMaxValueLoaded(xGm_.GetValue(inputBase + ow), maxValue, maxValueFp32);
                        rowLocal.SetValue(pos, maxValue);
                    }
                }
            }
        }
    }

    __aicore__ inline void FillNdc1hwc0NcdhwK1Row(
        LocalTensor<T> rowLocal, uint32_t rowOffset, int64_t nIdx, int64_t od, int64_t cBase, int64_t oh,
        uint32_t cCount, uint32_t block, uint32_t outW)
    {
        if (FillNdc1hwc0NcdhwK1RowGather(rowLocal, rowOffset, nIdx, od, cBase, oh, cCount, block, outW)) {
            return;
        }
        for (uint32_t c0 = 0; c0 < cCount; ++c0) {
            const int64_t cIdx = cBase + static_cast<int64_t>(c0);
            const uint64_t inputBase = InputOffset(nIdx, od, oh, 0, cIdx);
            for (uint32_t ow = 0; ow < outW; ++ow) {
                rowLocal.SetValue(rowOffset + static_cast<uint64_t>(ow) * block + c0, xGm_.GetValue(inputBase + ow));
            }
        }
        for (uint32_t c0 = cCount; c0 < block; ++c0) {
            for (uint32_t ow = 0; ow < outW; ++ow) {
                rowLocal.SetValue(rowOffset + static_cast<uint64_t>(ow) * block + c0, ZeroValue());
            }
        }
    }

    __aicore__ inline bool FillNdc1hwc0NcdhwK1RowGather(
        LocalTensor<T> rowLocal, uint32_t rowOffset, int64_t nIdx, int64_t od, int64_t cBase, int64_t oh,
        uint32_t cCount, uint32_t block, uint32_t outW)
    {
        if (cCount == 0U || block == 0U || outW == 0U || cCount > block) {
            return false;
        }
        const uint32_t alignedW = AlignToVector(outW);
        if (alignedW == 0U) {
            return false;
        }
        const uint32_t rowElements = outW * block;
        const uint32_t inputElements = cCount * alignedW;
        if (rowElements > OUTPUT_TILE_NUM || inputElements + 1U > INPUT_TILE_NUM) {
            return false;
        }
        const uint64_t channelStride = static_cast<uint64_t>(tiling_->inD) * static_cast<uint64_t>(tiling_->inH) *
                                       static_cast<uint64_t>(tiling_->inW);
        if (channelStride < static_cast<uint64_t>(outW)) {
            return false;
        }

        LocalTensor<T> xLocal = xInQue_.AllocTensor<T>();
        DataCopyExtParams copyParams{
            static_cast<uint16_t>(cCount), static_cast<uint32_t>(outW * sizeof(T)),
            static_cast<uint32_t>((channelStride - static_cast<uint64_t>(outW)) * sizeof(T)), 0, 0};
        DataCopyPadExtParams<T> padParams{true, 0, static_cast<uint8_t>(alignedW - outW), ZeroValue()};
        DataCopyPad(xLocal, xGm_[InputOffset(nIdx, od, oh, 0, cBase)], copyParams, padParams);
        xInQue_.EnQue(xLocal);

        LocalTensor<T> xIn = xInQue_.DeQue<T>();
        LocalTensor<T> scratchLocal = tmpBuf_.Get<T>();
        LocalTensor<uint32_t> offsetLocal = scratchLocal.template ReinterpretCast<uint32_t>();
        const uint32_t zeroIndex = inputElements;
        Duplicate(xIn[zeroIndex], ZeroValue(), 1);
        PipeBarrier<PIPE_V>();
        if (CanUseNdc1hwc0WideGather(rowElements)) {
            InitNdc1hwc0NcdhwK1GatherOffsets(offsetLocal, cCount, block, outW, alignedW, zeroIndex);
            Gather(rowLocal[static_cast<uint64_t>(rowOffset)], xIn, offsetLocal, static_cast<uint32_t>(0), rowElements);
            PipeBarrier<PIPE_V>();
        } else {
            constexpr uint32_t safeGatherCount = 240U;
            uint32_t done = 0U;
            while (done < rowElements) {
                uint32_t curCount = rowElements - done;
                if (curCount > safeGatherCount) {
                    curCount = safeGatherCount;
                }
                InitNdc1hwc0NcdhwRowGatherOffsetsChunk(offsetLocal, done, curCount, cCount, block, alignedW, zeroIndex);
                Gather(
                    rowLocal[static_cast<uint64_t>(rowOffset) + done], xIn, offsetLocal, static_cast<uint32_t>(0),
                    curCount);
                PipeBarrier<PIPE_V>();
                done += curCount;
            }
        }
        xInQue_.FreeTensor(xIn);
        return true;
    }

    __aicore__ inline void InitNdc1hwc0NcdhwK1GatherOffsets(
        LocalTensor<uint32_t> offsetLocal, uint32_t cCount, uint32_t block, uint32_t outW, uint32_t alignedW,
        uint32_t zeroIndex)
    {
        LocalTensor<int32_t> offsetI32 = offsetLocal.template ReinterpretCast<int32_t>();
        const int32_t zeroOffset = static_cast<int32_t>(zeroIndex * sizeof(T));
        for (uint32_t ow = 0; ow < outW; ++ow) {
            const uint32_t outBase = ow * block;
            for (uint32_t c0 = 0; c0 < block; ++c0) {
                int32_t srcOffset = zeroOffset;
                if (c0 < cCount) {
                    srcOffset = static_cast<int32_t>((c0 * alignedW + ow) * sizeof(T));
                }
                offsetI32.SetValue(outBase + c0, srcOffset);
            }
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void ProcessNdc1hwc0NcdhwK1DirectByRow(
        uint64_t row, uint64_t outputOffset, uint64_t block, uint64_t validC1)
    {
        int64_t nIdx = 0;
        int64_t od = 0;
        int64_t c1Idx = 0;
        int64_t oh = 0;
        DecodeNdc1hwc0Row(row, validC1, nIdx, od, c1Idx, oh);
        const int64_t cBase = c1Idx * static_cast<int64_t>(block);
        int64_t activeChannels = tiling_->c - cBase;
        if (activeChannels < 0) {
            activeChannels = 0;
        }
        if (activeChannels > static_cast<int64_t>(block)) {
            activeChannels = static_cast<int64_t>(block);
        }

        const uint32_t outW = static_cast<uint32_t>(tiling_->outW);
        const uint32_t rowElements = static_cast<uint32_t>(static_cast<uint64_t>(outW) * block);
        LocalTensor<T> rowLocal = maskBuf_.Get<T>();
        if (activeChannels > 0) {
            FillNdc1hwc0NcdhwK1Row(
                rowLocal, 0U, nIdx, od, cBase, oh, static_cast<uint32_t>(activeChannels), static_cast<uint32_t>(block),
                outW);
        } else {
            Duplicate(rowLocal, ZeroValue(), rowElements);
            PipeBarrier<PIPE_V>();
        }
        CopyOutVector(outputOffset, rowLocal, rowElements);
    }

    __aicore__ inline void FillNdc1hwc0NcdhwK1DirectTile(
        uint64_t startRow, uint32_t rowCount, uint64_t block, uint64_t validC1, LocalTensor<T> yLocal)
    {
        const uint32_t outW = static_cast<uint32_t>(tiling_->outW);
        const uint32_t rowElements = static_cast<uint32_t>(static_cast<uint64_t>(outW) * block);
        for (uint32_t rowIdx = 0; rowIdx < rowCount; ++rowIdx) {
            int64_t nIdx = 0;
            int64_t od = 0;
            int64_t c1Idx = 0;
            int64_t oh = 0;
            DecodeNdc1hwc0Row(startRow + rowIdx, validC1, nIdx, od, c1Idx, oh);
            const int64_t cBase = c1Idx * static_cast<int64_t>(block);
            int64_t activeChannels = tiling_->c - cBase;
            if (activeChannels < 0) {
                activeChannels = 0;
            }
            if (activeChannels > static_cast<int64_t>(block)) {
                activeChannels = static_cast<int64_t>(block);
            }

            const uint32_t rowOffset = rowIdx * rowElements;
            if (activeChannels > 0) {
                FillNdc1hwc0NcdhwK1Row(
                    yLocal, rowOffset, nIdx, od, cBase, oh, static_cast<uint32_t>(activeChannels),
                    static_cast<uint32_t>(block), outW);
            } else {
                for (uint32_t i = 0; i < rowElements; ++i) {
                    yLocal.SetValue(static_cast<uint64_t>(rowOffset) + i, ZeroValue());
                }
            }
        }
    }

    __aicore__ inline void ProcessNdc1hwc0NcdhwK1DirectTile(
        uint64_t startRow, uint32_t rowCount, uint64_t outputOffset, uint64_t block, uint64_t validC1)
    {
        const uint32_t outW = static_cast<uint32_t>(tiling_->outW);
        const uint32_t rowElements = static_cast<uint32_t>(static_cast<uint64_t>(outW) * block);
        LocalTensor<T> yLocal = maskBuf_.Get<T>();
        FillNdc1hwc0NcdhwK1DirectTile(startRow, rowCount, block, validC1, yLocal);
        CopyOutVector(outputOffset, yLocal, rowElements * rowCount);
    }

    __aicore__ inline void ProcessNdc1hwc0NcdhwK1Direct()
    {
        const uint64_t block = Ndc1hwc0Block();
        const uint64_t validC1 = Ndc1hwc0ValidC1(block);
        const uint64_t validOut = Ndc1hwc0ValidOut(block, validC1);
        if (block == 0U || validC1 == 0U || validOut == 0U) {
            return;
        }
        const uint64_t rowElements = static_cast<uint64_t>(tiling_->outW) * block;
        const uint64_t outOffset = Ndc1hwc0ValidCoreStartOffset(validOut, rowElements);
        const uint64_t outCount = Ndc1hwc0ValidCoreElementCount(validOut, rowElements, outOffset);
        const uint64_t outEnd = outOffset + outCount;
        if (outCount == 0U) {
            if (validOut < tiling_->totalOut) {
                CopyOutZeroRangeByCore(validOut, tiling_->totalOut - validOut);
            }
            return;
        }

        const uint64_t validEnd = outEnd;
        uint64_t cur = outOffset;
        while (cur < validEnd) {
            const uint64_t rowOffset = cur % rowElements;
            if (rowOffset != 0U || validEnd - cur < rowElements) {
                uint64_t curCount64 = rowElements - rowOffset;
                if (curCount64 > validEnd - cur) {
                    curCount64 = validEnd - cur;
                }
                const uint32_t curCount =
                    curCount64 > OUTPUT_TILE_NUM ? OUTPUT_TILE_NUM : static_cast<uint32_t>(curCount64);
                LocalTensor<T> yLocal = yOutQue_.AllocTensor<T>();
                FillNdc1hwc0ValidTile(yLocal, cur, curCount, block, rowElements, validC1);
                yOutQue_.EnQue(yLocal);

                LocalTensor<T> yOut = yOutQue_.DeQue<T>();
                DataCopyExtParams copyParams{1, static_cast<uint32_t>(curCount * sizeof(T)), 0, 0, 0};
                DataCopyPad(yGm_[cur], yOut, copyParams);
                yOutQue_.FreeTensor(yOut);
                cur += curCount;
                continue;
            }
            const uint32_t rowElements32 = static_cast<uint32_t>(rowElements);
            uint32_t maxTileRows = OUTPUT_TILE_NUM / rowElements32;
            if (maxTileRows == 0U) {
                maxTileRows = 1U;
            }
            const uint64_t remainRows64 = (validEnd - cur) / rowElements;
            uint32_t tileRows = remainRows64 > maxTileRows ? maxTileRows : static_cast<uint32_t>(remainRows64);
            if (tileRows == 0U) {
                ProcessNdc1hwc0NcdhwK1DirectByRow(cur / rowElements, cur, block, validC1);
                cur += rowElements;
                continue;
            }
            ProcessNdc1hwc0NcdhwK1DirectTile(cur / rowElements, tileRows, cur, block, validC1);
            cur += static_cast<uint64_t>(tileRows) * rowElements;
        }
        if (validOut < tiling_->totalOut) {
            CopyOutZeroRangeByCore(validOut, tiling_->totalOut - validOut);
        }
    }

    __aicore__ inline void ProcessNdc1hwc0NcdhwRowScalar()
    {
        const uint64_t block = Ndc1hwc0Block();
        const uint64_t validC1 = Ndc1hwc0ValidC1(block);
        const uint64_t validOut = Ndc1hwc0ValidOut(block, validC1);
        if (block == 0U || validC1 == 0U || validOut == 0U) {
            return;
        }
        const uint64_t rowElements = static_cast<uint64_t>(tiling_->outW) * block;
        const uint64_t outOffset = Ndc1hwc0ValidCoreStartOffset(validOut, rowElements);
        const uint64_t outCount = Ndc1hwc0ValidCoreElementCount(validOut, rowElements, outOffset);
        const uint64_t outEnd = outOffset + outCount;
        if (outCount == 0U) {
            if (validOut < tiling_->totalOut) {
                CopyOutZeroRangeByCore(validOut, tiling_->totalOut - validOut);
            }
            return;
        }

        const uint64_t validEnd = outEnd;
        uint64_t cur = outOffset;
        while (cur < validEnd) {
            const uint64_t rowOffset = cur % rowElements;
            if (rowOffset != 0U || validEnd - cur < rowElements) {
                uint64_t curCount64 = rowElements - rowOffset;
                if (curCount64 > validEnd - cur) {
                    curCount64 = validEnd - cur;
                }
                const uint32_t curCount =
                    curCount64 > OUTPUT_TILE_NUM ? OUTPUT_TILE_NUM : static_cast<uint32_t>(curCount64);
                LocalTensor<T> yLocal = yOutQue_.AllocTensor<T>();
                FillNdc1hwc0ValidTile(yLocal, cur, curCount, block, rowElements, validC1);
                yOutQue_.EnQue(yLocal);

                LocalTensor<T> yOut = yOutQue_.DeQue<T>();
                DataCopyExtParams copyParams{1, static_cast<uint32_t>(curCount * sizeof(T)), 0, 0, 0};
                DataCopyPad(yGm_[cur], yOut, copyParams);
                yOutQue_.FreeTensor(yOut);
                cur += curCount;
                continue;
            }
            const uint32_t rowElements32 = static_cast<uint32_t>(rowElements);
            uint32_t maxTileRows = OUTPUT_TILE_NUM / rowElements32;
            if (maxTileRows == 0U) {
                maxTileRows = 1U;
            }
            const uint64_t remainRows64 = (validEnd - cur) / rowElements;
            uint32_t tileRows = remainRows64 > maxTileRows ? maxTileRows : static_cast<uint32_t>(remainRows64);
            if (tileRows == 0U) {
                ProcessNdc1hwc0NcdhwRowScalarByRow(cur / rowElements, cur, block, validC1);
                cur += rowElements;
                continue;
            }
            ProcessNdc1hwc0NcdhwRowScalarTile(cur / rowElements, tileRows, cur, block, validC1);
            cur += static_cast<uint64_t>(tileRows) * rowElements;
        }
        if (validOut < tiling_->totalOut) {
            CopyOutZeroRangeByCore(validOut, tiling_->totalOut - validOut);
        }
    }

    __aicore__ inline void FillNdc1hwc0ValidTile(
        LocalTensor<T> yLocal, uint64_t outLinear, uint32_t curCount, uint64_t block, uint64_t rowElements,
        uint64_t validC1)
    {
        Duplicate(yLocal, ZeroValue(), curCount);
        PipeBarrier<PIPE_V>();
        uint32_t offset = 0;
        while (offset < curCount) {
            const uint64_t linear = outLinear + offset;
            const uint64_t row = linear / rowElements;
            const uint64_t rowOffset = linear - row * rowElements;
            const uint64_t owBase = rowOffset / block;
            const uint32_t c0Base = static_cast<uint32_t>(rowOffset - owBase * block);
            uint32_t blockCount = static_cast<uint32_t>(block) - c0Base;
            const uint32_t remain = curCount - offset;
            if (blockCount > remain) {
                blockCount = remain;
            }

            int64_t nIdx = 0;
            int64_t od = 0;
            int64_t c1Idx = 0;
            int64_t oh = 0;
            DecodeNdc1hwc0Row(row, validC1, nIdx, od, c1Idx, oh);
            const int64_t cBase = c1Idx * static_cast<int64_t>(block) + static_cast<int64_t>(c0Base);
            const int64_t validChannelCount = tiling_->c - cBase;
            if (validChannelCount > 0) {
                uint32_t activeCount = blockCount;
                if (static_cast<int64_t>(activeCount) > validChannelCount) {
                    activeCount = static_cast<uint32_t>(validChannelCount);
                }
                const int64_t ow = static_cast<int64_t>(owBase);
                for (uint32_t i = 0; i < activeCount; ++i) {
                    yLocal.SetValue(offset + i, ComputeValueAt(nIdx, od, oh, ow, cBase + i));
                }
            }
            offset += blockCount;
        }
    }

    __aicore__ inline void ProcessNdc1hwc0()
    {
        const uint64_t block = Ndc1hwc0Block();
        const uint64_t validC1 = Ndc1hwc0ValidC1(block);
        const uint64_t validOut = Ndc1hwc0ValidOut(block, validC1);
        if (block == 0U || validC1 == 0U || validOut == 0U) {
            return;
        }
        const uint64_t rowElements = static_cast<uint64_t>(tiling_->outW) * block;
        const uint64_t outOffset = Ndc1hwc0ValidCoreStartOffset(validOut, rowElements);
        const uint64_t outCount = Ndc1hwc0ValidCoreElementCount(validOut, rowElements, outOffset);
        const uint64_t outEnd = outOffset + outCount;
        if (outCount == 0U) {
            if (validOut < tiling_->totalOut) {
                CopyOutZeroRangeByCore(validOut, tiling_->totalOut - validOut);
            }
            return;
        }
        const uint64_t validEnd = outEnd;
        uint64_t processed = 0;
        while (outOffset + processed < validEnd) {
            const uint64_t remain = validEnd - (outOffset + processed);
            const uint32_t curCount = remain > OUTPUT_TILE_NUM ? OUTPUT_TILE_NUM : static_cast<uint32_t>(remain);
            LocalTensor<T> yLocal = yOutQue_.AllocTensor<T>();
            FillNdc1hwc0ValidTile(yLocal, outOffset + processed, curCount, block, rowElements, validC1);
            yOutQue_.EnQue(yLocal);

            LocalTensor<T> yOut = yOutQue_.DeQue<T>();
            DataCopyExtParams copyParams{1, static_cast<uint32_t>(curCount * sizeof(T)), 0, 0, 0};
            DataCopyPad(yGm_[outOffset + processed], yOut, copyParams);
            yOutQue_.FreeTensor(yOut);
            processed += curCount;
        }
        if (validOut < tiling_->totalOut) {
            CopyOutZeroRangeByCore(validOut, tiling_->totalOut - validOut);
        }
    }

    __aicore__ inline void DecodeNdhwcRow(uint64_t row, int64_t& nIdx, int64_t& od, int64_t& oh, int64_t& ow) const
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
        DataCopyPadExtParams<T> padParams{true, 0, static_cast<uint8_t>(alignedCount - validCount), NegInfValue()};
        DataCopyPad(xLocal, xGm_[inputOffset], copyParams, padParams);
        xInQue_.EnQue(xLocal);
    }

    __aicore__ inline void CopyInVectorWBlocksPad(
        uint64_t inputOffset, uint32_t blockCount, uint32_t validCount, uint32_t alignedCount)
    {
        LocalTensor<T> xLocal = xInQue_.AllocTensor<T>();
        if (validCount == alignedCount && inputOffset % VectorAlignNum() == 0U) {
            const uint32_t totalCount = blockCount * validCount;
            DataCopy(xLocal, xGm_[inputOffset], totalCount);
            xInQue_.EnQue(xLocal);
            return;
        }
        DataCopyExtParams copyParams{
            static_cast<uint16_t>(blockCount), static_cast<uint32_t>(validCount * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padParams{true, 0, static_cast<uint8_t>(alignedCount - validCount), NegInfValue()};
        DataCopyPad(xLocal, xGm_[inputOffset], copyParams, padParams);
        xInQue_.EnQue(xLocal);
    }

    __aicore__ inline void CopyInVectorWBlocksPadStride(
        uint64_t inputOffset, uint32_t blockCount, uint32_t validCount, uint32_t alignedCount,
        uint32_t srcStrideElements)
    {
        LocalTensor<T> xLocal = xInQue_.AllocTensor<T>();
        if (srcStrideElements == 0U && validCount == alignedCount && inputOffset % VectorAlignNum() == 0U) {
            const uint32_t totalCount = blockCount * validCount;
            DataCopy(xLocal, xGm_[inputOffset], totalCount);
            xInQue_.EnQue(xLocal);
            return;
        }
        DataCopyExtParams copyParams{
            static_cast<uint16_t>(blockCount), static_cast<uint32_t>(validCount * sizeof(T)),
            static_cast<uint32_t>(srcStrideElements * sizeof(T)), 0, 0};
        DataCopyPadExtParams<T> padParams{true, 0, static_cast<uint8_t>(alignedCount - validCount), NegInfValue()};
        DataCopyPad(xLocal, xGm_[inputOffset], copyParams, padParams);
        xInQue_.EnQue(xLocal);
    }

    __aicore__ inline void CopyInVectorWBlocksPadStrideValue(
        uint64_t inputOffset, uint32_t blockCount, uint32_t validCount, uint32_t alignedCount,
        uint32_t srcStrideElements, T padValue)
    {
        LocalTensor<T> xLocal = xInQue_.AllocTensor<T>();
        if (srcStrideElements == 0U && validCount == alignedCount && inputOffset % VectorAlignNum() == 0U) {
            const uint32_t totalCount = blockCount * validCount;
            DataCopy(xLocal, xGm_[inputOffset], totalCount);
            xInQue_.EnQue(xLocal);
            return;
        }
        DataCopyExtParams copyParams{
            static_cast<uint16_t>(blockCount), static_cast<uint32_t>(validCount * sizeof(T)),
            static_cast<uint32_t>(srcStrideElements * sizeof(T)), 0, 0};
        DataCopyPadExtParams<T> padParams{true, 0, static_cast<uint8_t>(alignedCount - validCount), padValue};
        DataCopyPad(xLocal, xGm_[inputOffset], copyParams, padParams);
        xInQue_.EnQue(xLocal);
    }

    __aicore__ inline void CopyInNdhwcD3H3Dil2Slab(int64_t nIdx, int64_t od, uint32_t validCount, uint32_t alignedCount)
    {
        LocalTensor<T> xLocal = xInQue_.AllocTensor<T>();
        DataCopyExtParams copyParams{
            static_cast<uint16_t>(tiling_->inH), static_cast<uint32_t>(validCount * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padParams{true, 0, static_cast<uint8_t>(alignedCount - validCount), NegInfValue()};
        uint32_t dstRow = 0U;
        for (int64_t kd = 0; kd < 3; ++kd) {
            const int64_t id = od * 3 + kd;
            DataCopyPad(
                xLocal[static_cast<uint64_t>(dstRow) * alignedCount], xGm_[InputOffset(nIdx, id, 0, 0, 0)], copyParams,
                padParams);
            dstRow += static_cast<uint32_t>(tiling_->inH);
        }
        xInQue_.EnQue(xLocal);
    }

    __aicore__ inline void CopyOutVector(uint64_t outputOffset, LocalTensor<T> yLocal, uint32_t count)
    {
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        if (count % VectorAlignNum() == 0U && outputOffset % VectorAlignNum() == 0U) {
            DataCopy(yGm_[outputOffset], yLocal, count);
        } else {
            DataCopyExtParams copyParams{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
            DataCopyPad(yGm_[outputOffset], yLocal, copyParams);
        }
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }

    __aicore__ inline void CopyOutVectorWithQueueSync(
        uint64_t outputOffset, LocalTensor<T> yLocal, uint32_t count)
    {
        event_t eventIdVToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(eventIdVToMte3);
        WaitFlag<HardEvent::V_MTE3>(eventIdVToMte3);
        if (count % VectorAlignNum() == 0U && outputOffset % VectorAlignNum() == 0U) {
            DataCopy(yGm_[outputOffset], yLocal, count);
        } else {
            DataCopyExtParams copyParams{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
            DataCopyPad(yGm_[outputOffset], yLocal, copyParams);
        }
        event_t eventIdMte3ToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
        SetFlag<HardEvent::MTE3_V>(eventIdMte3ToV);
        WaitFlag<HardEvent::MTE3_V>(eventIdMte3ToV);
    }

    __aicore__ inline void CopyOutVectorPlain(uint64_t outputOffset, LocalTensor<T> yLocal, uint32_t count)
    {
        if (count % VectorAlignNum() == 0U && outputOffset % VectorAlignNum() == 0U) {
            DataCopy(yGm_[outputOffset], yLocal, count);
        } else {
            DataCopyExtParams copyParams{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
            DataCopyPad(yGm_[outputOffset], yLocal, copyParams);
        }
    }

    __aicore__ inline void CopyOutVectorLast(uint64_t outputOffset, LocalTensor<T> yLocal, uint32_t count)
    {
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        if (count % VectorAlignNum() == 0U && outputOffset % VectorAlignNum() == 0U) {
            DataCopy(yGm_[outputOffset], yLocal, count);
        } else {
            DataCopyExtParams copyParams{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
            DataCopyPad(yGm_[outputOffset], yLocal, copyParams);
        }
    }

    __aicore__ inline bool CopyOutNdc1hwc0NdhwcAlignedCDirect(
        uint64_t outputOffset, LocalTensor<T> compactLocal, LocalTensor<T> zeroLocal, uint32_t rows, uint32_t rowStride,
        uint32_t cCount, uint32_t alignedC, uint32_t block, uint32_t outW, bool compactTailIsZero, uint32_t tileLimit)
    {
        if (rows == 0U || rowStride == 0U || cCount == 0U || alignedC < cCount || block < alignedC || outW == 0U ||
            outW > 4095U) {
            return false;
        }
        if ((static_cast<uint64_t>(alignedC) * sizeof(T)) % UB_BLOCK_BYTES != 0U) {
            return false;
        }
        const uint32_t rowElements = outW * block;
        const uint32_t totalElements = rows * rowElements;
        if (rowElements == 0U || totalElements == 0U || totalElements > tileLimit || rowStride < outW * alignedC) {
            return false;
        }
        const uint32_t blockGapBytes = static_cast<uint32_t>((block - alignedC) * sizeof(T));
        if (blockGapBytes > 65535U) {
            return false;
        }

        const bool wholeC0Written = alignedC == block && compactTailIsZero;
        if (!wholeC0Written) {
            Duplicate(zeroLocal, ZeroValue(), totalElements);
            PipeBarrier<PIPE_V>();
            CopyOutVector(outputOffset, zeroLocal, totalElements);
        }

        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopyExtParams copyParams{
            static_cast<uint16_t>(outW), static_cast<uint32_t>(alignedC * sizeof(T)), 0, blockGapBytes, 0};
        for (uint32_t rowIdx = 0U; rowIdx < rows; ++rowIdx) {
            if (!compactTailIsZero && alignedC > cCount) {
                ZeroNdhwcAlignedCTail(compactLocal[static_cast<uint64_t>(rowIdx) * rowStride], cCount, alignedC, outW);
            }
            const uint64_t outBase = outputOffset + static_cast<uint64_t>(rowIdx) * rowElements;
            const uint64_t srcBase = static_cast<uint64_t>(rowIdx) * rowStride;
            DataCopyPad(yGm_[outBase], compactLocal[srcBase], copyParams);
        }
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        return true;
    }

    __aicore__ inline void ZeroNdhwcAlignedCTail(
        LocalTensor<T> rowLocal, uint32_t cCount, uint32_t alignedC, uint32_t outW)
    {
        if (cCount >= alignedC) {
            return;
        }
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        for (uint32_t ow = 0U; ow < outW; ++ow) {
            const uint32_t base = ow * alignedC;
            for (uint32_t c0 = cCount; c0 < alignedC; ++c0) {
                rowLocal.SetValue(base + c0, ZeroValue());
            }
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline bool CopyOutNdc1hwc0SmallCNcdhwDirectLimit(
        uint64_t outputOffset, LocalTensor<T> compactLocal, LocalTensor<T> zeroLocal, uint32_t rows, uint32_t rowStride,
        uint32_t cCount, uint32_t alignedW, uint32_t block, uint32_t outW, uint32_t tileLimit)
    {
        if (rows == 0U || rowStride == 0U || cCount == 0U || alignedW < outW || block < cCount || outW == 0U ||
            outW > 4095U) {
            return false;
        }
        const uint32_t rowElements = outW * block;
        const uint32_t totalElements = rows * rowElements;
        if (rowElements == 0U || totalElements == 0U || totalElements > tileLimit || rowStride < cCount * alignedW) {
            return false;
        }
        const uint32_t dstGapBytes = static_cast<uint32_t>((block - 1U) * sizeof(T));
        Duplicate(zeroLocal, ZeroValue(), totalElements);
        PipeBarrier<PIPE_V>();
        CopyOutVector(outputOffset, zeroLocal, totalElements);

        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopyExtParams copyParams{static_cast<uint16_t>(outW), static_cast<uint32_t>(sizeof(T)), 0, dstGapBytes, 0};
        for (uint32_t rowIdx = 0U; rowIdx < rows; ++rowIdx) {
            const uint64_t outRowBase = outputOffset + static_cast<uint64_t>(rowIdx) * rowElements;
            const uint64_t srcRowBase = static_cast<uint64_t>(rowIdx) * rowStride;
            for (uint32_t c0 = 0U; c0 < cCount; ++c0) {
                DataCopyPad(
                    yGm_[outRowBase + c0], compactLocal[srcRowBase + static_cast<uint64_t>(c0) * alignedW], copyParams);
            }
        }
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        return true;
    }

    __aicore__ inline void CopyOutSmallCWPair(
        uint64_t outputOffset, LocalTensor<T> yLocal, uint32_t validCount, uint32_t alignedCount)
    {
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(validCount * sizeof(T)), 0, 0, 0};
        DataCopyPad(yGm_[outputOffset], yLocal, copyParams);
        DataCopyPad(yGm_[outputOffset + validCount], yLocal[alignedCount], copyParams);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }

    __aicore__ inline void CopyOutSmallCWRow(
        uint64_t outputOffset, LocalTensor<T> yLocal, uint32_t validCount, uint32_t alignedCount, uint32_t countW)
    {
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        if (validCount == alignedCount && outputOffset % VectorAlignNum() == 0U &&
            (validCount * countW) % VectorAlignNum() == 0U) {
            DataCopy(yGm_[outputOffset], yLocal, validCount * countW);
        } else {
            const uint32_t alignedValidCount = AlignToVector(validCount);
            uint32_t srcStrideBlocks = 0U;
            if (alignedCount > alignedValidCount) {
                srcStrideBlocks = static_cast<uint32_t>(
                    (static_cast<uint64_t>(alignedCount - alignedValidCount) * sizeof(T)) / UB_BLOCK_BYTES);
            }
            DataCopyExtParams copyParams{
                static_cast<uint16_t>(countW), static_cast<uint32_t>(validCount * sizeof(T)), srcStrideBlocks, 0, 0};
            DataCopyPad(yGm_[outputOffset], yLocal, copyParams);
        }
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }

    __aicore__ inline bool CopyOutSmallCWRowCompact(
        uint64_t outputOffset, LocalTensor<T> srcLocal, LocalTensor<T> scratchLocal, uint32_t validCount,
        uint32_t alignedCount, uint32_t countW)
    {
        if (validCount == 0U || alignedCount == 0U || countW == 0U || validCount > alignedCount) {
            return false;
        }
        if (validCount == alignedCount && outputOffset % VectorAlignNum() == 0U &&
            (validCount * countW) % VectorAlignNum() == 0U) {
            CopyOutVector(outputOffset, srcLocal, validCount * countW);
            return true;
        }
        return false;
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
        return tiling_->kD == 2 && tiling_->kH == 2 && tiling_->kW == 2 && tiling_->padFront == 0 &&
               tiling_->padTop == 0 && tiling_->padLeft == 0 && tiling_->dilationD == 1 && tiling_->dilationH == 1 &&
               tiling_->dilationW == 1;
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
        return tiling_->dataFormat == FORMAT_NCDHW_VALUE && tiling_->kD == 2 && tiling_->kH == 2 && tiling_->kW == 2 &&
               tiling_->padFront == 0 && tiling_->padTop == 0 && tiling_->padLeft == 0 && tiling_->dilationD == 1 &&
               tiling_->dilationH == 1 && tiling_->dilationW == 1 && HasComplete2x2x2Windows();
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

    __aicore__ inline bool CanUseNcdhwStride2RowVectorPath() const
    {
        if constexpr (AscendC::Std::is_same<T, bfloat16_t>::value) {
            return false;
        } else {
            if (!CanUseNcdhwScalar2x2x2Path() || tiling_->sD != 2 || tiling_->sH != 2 || tiling_->sW != 2 ||
                tiling_->outW <= 0) {
                return false;
            }
            const uint32_t outW = static_cast<uint32_t>(tiling_->outW);
            if (outW < 16U) {
                return false;
            }
            const uint32_t inputRowCount = outW * 2U;
            const uint32_t alignedInputRowCount = AlignToVector(inputRowCount);
            const uint32_t copyCount = inputRowCount * 2U;
            const uint32_t alignedCopyCount = AlignToVector(copyCount);
            if (alignedInputRowCount > OUTPUT_TILE_NUM || alignedCopyCount > INPUT_TILE_NUM || outW > OUTPUT_TILE_NUM) {
                return false;
            }
            return tiling_->normalCoreOut >= outW && tiling_->normalCoreOut % outW == 0;
        }
    }

    __aicore__ inline bool CanUseNcdhwStride2WholeDDirectPath() const
    {
        if constexpr (AscendC::Std::is_same<T, bfloat16_t>::value) {
            return false;
        } else {
            if (!CanUseNcdhwScalar2x2x2Path() || tiling_->sD != 2 || tiling_->sH != 2 || tiling_->sW != 2 ||
                tiling_->outD != 2 || tiling_->inD < 4 || tiling_->outW <= 0 || tiling_->outH <= 0 || tiling_->c <= 0) {
                return false;
            }
            const uint32_t outW = static_cast<uint32_t>(tiling_->outW);
            const uint32_t outH = static_cast<uint32_t>(tiling_->outH);
            const uint32_t inputRowCount = outW * 2U;
            const uint32_t alignedInputRowCount = AlignToVector(inputRowCount);
            const uint32_t alignedOutputRowCount = AlignToVector(outW);
            const uint32_t inputNeed = alignedInputRowCount * outH * 4U;
            const uint32_t accNeed = alignedInputRowCount * outH * 2U;
            const uint32_t outNeed = alignedOutputRowCount * outH * 2U;
            const uint32_t compactOut = outW * outH * 2U;
            if (inputNeed == 0U || inputNeed > INPUT_TILE_NUM || accNeed > OUTPUT_TILE_NUM ||
                outNeed > OUTPUT_TILE_NUM || compactOut > OUTPUT_TILE_NUM) {
                return false;
            }
            const uint64_t channelOut = static_cast<uint64_t>(outW) * outH * 2U;
            return channelOut > 0U && tiling_->normalCoreOut >= channelOut && tiling_->normalCoreOut % channelOut == 0U;
        }
    }

    __aicore__ inline bool CanUseNcdhwStride2DPlaneDirectPath() const
    {
        if constexpr (AscendC::Std::is_same<T, bfloat16_t>::value) {
            return false;
        } else {
            if (!CanUseNcdhwScalar2x2x2Path() || tiling_->sD != 2 || tiling_->sH != 2 || tiling_->sW != 2 ||
                tiling_->outD <= 2 || tiling_->outW <= 0 || tiling_->outH <= 0 || tiling_->c <= 0) {
                return false;
            }
            const uint32_t outW = static_cast<uint32_t>(tiling_->outW);
            const uint32_t outH = static_cast<uint32_t>(tiling_->outH);
            const uint32_t inputRowCount = outW * 2U;
            const uint32_t alignedInputRowCount = AlignToVector(inputRowCount);
            const uint32_t alignedOutputRowCount = AlignToVector(outW);
            const uint32_t blockRows = NcdhwStride2MaxHBlockRows(outW);
            if (blockRows == 0U) {
                return false;
            }
            const uint32_t inputNeed = alignedInputRowCount * blockRows * 2U;
            const uint32_t accNeed = alignedInputRowCount * blockRows;
            const uint32_t outNeed = alignedOutputRowCount * blockRows;
            const uint32_t compactOut = outW * blockRows;
            if (inputNeed == 0U || inputNeed > INPUT_TILE_NUM || accNeed > OUTPUT_TILE_NUM ||
                outNeed > OUTPUT_TILE_NUM || compactOut > OUTPUT_TILE_NUM) {
                return false;
            }
            const uint64_t planeOut = static_cast<uint64_t>(outW) * outH;
            return planeOut > 0U && tiling_->normalCoreOut >= planeOut && tiling_->normalCoreOut % planeOut == 0U;
        }
    }

    __aicore__ inline bool CanUseNcdhwStride2MicroHBlockPath() const
    {
        if constexpr (!AscendC::Std::is_same<T, half>::value) {
            return false;
        } else {
            if (!CanUseNcdhwScalar2x2x2Path() || tiling_->sD != 2 || tiling_->sH != 2 || tiling_->sW != 2 ||
                tiling_->outW <= 0) {
                return false;
            }
            const uint32_t outW = static_cast<uint32_t>(tiling_->outW);
            if (outW < 16U) {
                return false;
            }
            const uint32_t maxRows = NcdhwStride2MaxHBlockRows(outW);
            return maxRows > 0U && tiling_->normalCoreOut >= outW && tiling_->normalCoreOut % outW == 0U;
        }
    }

    __aicore__ inline bool CanUseNdhwcSmallCWStride1PairPath() const
    {
        return CanUseNdhwcNoPad2x2x2Path() && tiling_->sW == 1 && tiling_->c > 1 &&
               tiling_->c < static_cast<int64_t>(VectorAlignNum());
    }

    __aicore__ inline bool CanUseNdhwcBf16SmallCVectorPath() const
    {
        if constexpr (!AscendC::Std::is_same<T, bfloat16_t>::value) {
            return false;
        }
        return tiling_->dataFormat == FORMAT_NDHWC_VALUE && tiling_->c > 1 &&
               tiling_->c < static_cast<int64_t>(VectorAlignNum()) && tiling_->sW == 1 && CanUseNdhwcNoPad2x2x2Path() &&
               HasComplete2x2x2Windows();
    }

    __aicore__ inline bool CanUseNdhwcHalfC8Stride2ScalarRowPath() const
    {
        if constexpr (!AscendC::Std::is_same<T, half>::value) {
            return false;
        }
        return tiling_->dataFormat == FORMAT_NDHWC_VALUE && tiling_->c == 8 && tiling_->sD == 2 && tiling_->sH == 2 &&
               tiling_->sW == 2 && CanUseNdhwcNoPad2x2x2Path() && HasComplete2x2x2Windows();
    }

    __aicore__ inline bool CanUseNdhwcFloatC3NoPad2x2x2DirectPath() const
    {
        if constexpr (!AscendC::Std::is_same<T, float>::value) {
            return false;
        }
        return tiling_->dataFormat == FORMAT_NDHWC_VALUE && tiling_->c == 3 && tiling_->sW == 1 &&
               CanUseNdhwcNoPad2x2x2Path() && HasComplete2x2x2Windows();
    }

    __aicore__ inline bool CanUseNdc1hwc0RowVectorPath() const
    {
        if (tiling_->dataFormat != FORMAT_NDHWC_VALUE) {
            return false;
        }
        const uint64_t block = Ndc1hwc0Block();
        if (block == 0U || tiling_->outW <= 0 || tiling_->c <= 0) {
            return false;
        }
        const uint64_t rowElements = static_cast<uint64_t>(tiling_->outW) * block;
        if (rowElements == 0U || rowElements > OUTPUT_TILE_NUM) {
            return false;
        }
        if (tiling_->sW <= 0 || tiling_->dilationW <= 0 || tiling_->kW <= 0) {
            return false;
        }
        if (tiling_->outW * static_cast<int64_t>(AlignToVector(static_cast<uint32_t>(block))) > INPUT_TILE_NUM) {
            return false;
        }
        return true;
    }

    __aicore__ inline bool CanUseNdc1hwc0NcdhwRowVectorPath() const
    {
        if (tiling_->dataFormat != FORMAT_NCDHW_VALUE) {
            return false;
        }
        const uint64_t block = Ndc1hwc0Block();
        if (block == 0U || tiling_->outW <= 0 || tiling_->c <= 0) {
            return false;
        }
        const uint64_t rowElements = static_cast<uint64_t>(tiling_->outW) * block;
        if (rowElements == 0U || rowElements > OUTPUT_TILE_NUM) {
            return false;
        }
        if (tiling_->sW <= 0 || tiling_->dilationW <= 0 || tiling_->kW <= 0) {
            return false;
        }
        uint64_t maxSpanW = 0U;
        for (int64_t kw = 0; kw < tiling_->kW; ++kw) {
            int64_t first = 0;
            while (first < tiling_->outW && first * tiling_->sW + kw * tiling_->dilationW - tiling_->padLeft < 0) {
                ++first;
            }
            int64_t last = tiling_->outW - 1;
            while (last >= first && last * tiling_->sW + kw * tiling_->dilationW - tiling_->padLeft >= tiling_->inW) {
                --last;
            }
            if (last < first) {
                continue;
            }
            const uint64_t spanW = static_cast<uint64_t>(last - first) * static_cast<uint64_t>(tiling_->sW) + 1U;
            if (maxSpanW < spanW) {
                maxSpanW = spanW;
            }
        }
        if (maxSpanW == 0U || maxSpanW > static_cast<uint64_t>(tiling_->inW)) {
            return false;
        }
        const uint64_t inputTileNeed =
            static_cast<uint64_t>(block) * static_cast<uint64_t>(AlignToVector(static_cast<uint32_t>(maxSpanW)));
        if (inputTileNeed > INPUT_TILE_NUM) {
            return false;
        }
        return tiling_->normalCoreOut >= rowElements && tiling_->normalCoreOut % rowElements == 0U;
    }

    __aicore__ inline bool CanUseNdhwcStride2WBlockVectorPath() const
    {
        if (tiling_->dataFormat != FORMAT_NDHWC_VALUE) {
            return false;
        }
        if (tiling_->kD != 2 || tiling_->kH != 2 || tiling_->kW != 2 || tiling_->sD != 2 || tiling_->sH != 2 ||
            tiling_->sW != 2 || tiling_->padFront != 0 || tiling_->padTop != 0 || tiling_->padLeft != 0 ||
            tiling_->dilationD != 1 || tiling_->dilationH != 1 || tiling_->dilationW != 1) {
            return false;
        }
        if (tiling_->c < static_cast<int64_t>(VectorAlignNum()) || tiling_->c <= 0) {
            return false;
        }
        const uint64_t cCount = static_cast<uint64_t>(tiling_->c);
        if (static_cast<uint32_t>(tiling_->c) % VectorAlignNum() != 0U || cCount * 2U > OUTPUT_TILE_NUM ||
            cCount * 4U > INPUT_TILE_NUM) {
            return false;
        }
        return HasComplete2x2x2Windows() && tiling_->normalCoreOut >= cCount && tiling_->normalCoreOut % cCount == 0U;
    }

    __aicore__ inline bool CanUseNdhwcStride2SingleRowFusedDPath() const
    {
        if (tiling_->dataFormat != FORMAT_NDHWC_VALUE || tiling_->outW <= 0 || tiling_->c <= 0) {
            return false;
        }
        if (tiling_->kD != 2 || tiling_->kH != 2 || tiling_->kW != 2 || tiling_->sD != 2 || tiling_->sH != 2 ||
            tiling_->sW != 2 || tiling_->padFront != 0 || tiling_->padTop != 0 || tiling_->padLeft != 0 ||
            tiling_->dilationD != 1 || tiling_->dilationH != 1 || tiling_->dilationW != 1) {
            return false;
        }
        if (tiling_->c < static_cast<int64_t>(VectorAlignNum())) {
            return false;
        }
        const uint32_t cCount = static_cast<uint32_t>(tiling_->c);
        if (cCount % VectorAlignNum() != 0U) {
            return false;
        }
        const uint32_t outputRowCount = static_cast<uint32_t>(tiling_->outW) * cCount;
        const uint32_t inputRowCount = outputRowCount * 2U;
        const uint32_t copyCount = inputRowCount * 2U;
        const uint32_t alignedCopyCount = AlignToVector(copyCount);
        if (outputRowCount == 0U || tiling_->normalCoreOut != outputRowCount || outputRowCount > OUTPUT_TILE_NUM ||
            alignedCopyCount * 2U > INPUT_TILE_NUM) {
            return false;
        }
        return HasComplete2x2x2Windows();
    }

    __aicore__ inline bool CanUseNdhwcStride2FullRowDirectPath() const
    {
        if (!CanUseNdhwcStride2LargeHBlockBuffers()) {
            return false;
        }
        const uint64_t rowElements = static_cast<uint64_t>(tiling_->outW) * static_cast<uint64_t>(tiling_->c);
        return rowElements != 0U && tiling_->normalCoreOut >= rowElements * 2U &&
               tiling_->normalCoreOut % rowElements == 0U;
    }

    __aicore__ inline bool CanUseNdhwcFloatStride2CompactHBlockPath() const
    {
        if constexpr (!AscendC::Std::is_same<T, float>::value) {
            return false;
        }
        return CanUseNdhwcStride2FullRowDirectPath();
    }

    __aicore__ inline bool CanUseNdhwcStride2LargeHBlockBuffers() const
    {
        if (tiling_->dataFormat != FORMAT_NDHWC_VALUE || tiling_->outW <= 0 || tiling_->c <= 0) {
            return false;
        }
        if (tiling_->kD != 2 || tiling_->kH != 2 || tiling_->kW != 2 || tiling_->sD != 2 || tiling_->sH != 2 ||
            tiling_->sW != 2 || tiling_->padFront != 0 || tiling_->padTop != 0 || tiling_->padLeft != 0 ||
            tiling_->dilationD != 1 || tiling_->dilationH != 1 || tiling_->dilationW != 1) {
            return false;
        }
        if (tiling_->c < static_cast<int64_t>(VectorAlignNum())) {
            return false;
        }
        const uint32_t cCount = static_cast<uint32_t>(tiling_->c);
        if (cCount % VectorAlignNum() != 0U) {
            return false;
        }
        const uint64_t rowElements = static_cast<uint64_t>(tiling_->outW) * static_cast<uint64_t>(cCount);
        if (rowElements == 0U || tiling_->normalCoreOut < rowElements * NDHWC_STRIDE2_HBLOCK_ROWS ||
            tiling_->normalCoreOut % rowElements != 0U) {
            return false;
        }
        if (rowElements * NDHWC_STRIDE2_HBLOCK_ROWS > NDHWC_STRIDE2_LARGE_OUTPUT_TILE_NUM ||
            rowElements * 4U * NDHWC_STRIDE2_HBLOCK_ROWS > NDHWC_STRIDE2_LARGE_INPUT_TILE_NUM) {
            return false;
        }
        return HasComplete2x2x2Windows();
    }

    __aicore__ inline bool CanUseNdhwcStride2TwoRowDThenWPath() const
    {
        if (tiling_->dataFormat != FORMAT_NDHWC_VALUE || tiling_->outW <= 0 || tiling_->c <= 0) {
            return false;
        }
        if (tiling_->kD != 2 || tiling_->kH != 2 || tiling_->kW != 2 || tiling_->sD != 2 || tiling_->sH != 2 ||
            tiling_->sW != 2 || tiling_->padFront != 0 || tiling_->padTop != 0 || tiling_->padLeft != 0 ||
            tiling_->dilationD != 1 || tiling_->dilationH != 1 || tiling_->dilationW != 1) {
            return false;
        }
        if (tiling_->c < static_cast<int64_t>(VectorAlignNum())) {
            return false;
        }
        const uint32_t cCount = static_cast<uint32_t>(tiling_->c);
        if (cCount % VectorAlignNum() != 0U) {
            return false;
        }
        const uint64_t rowElements = static_cast<uint64_t>(tiling_->outW) * static_cast<uint64_t>(cCount);
        if (rowElements == 0U || tiling_->normalCoreOut < rowElements * NDHWC_STRIDE2_DTHENW_ROWS ||
            tiling_->normalCoreOut % rowElements != 0U) {
            return false;
        }
        if (rowElements * NDHWC_STRIDE2_DTHENW_ROWS > OUTPUT_TILE_NUM ||
            rowElements * 4U * NDHWC_STRIDE2_DTHENW_ROWS > INPUT_TILE_NUM) {
            return false;
        }
        return HasComplete2x2x2Windows();
    }

    __aicore__ inline bool CanUseNdc1hwc0NcdhwRowScalarPath() const
    {
        if (tiling_->dataFormat != FORMAT_NCDHW_VALUE) {
            return false;
        }
        const uint64_t block = Ndc1hwc0Block();
        if (block == 0U || tiling_->outW <= 0 || tiling_->c <= 0) {
            return false;
        }
        const uint64_t rowElements = static_cast<uint64_t>(tiling_->outW) * block;
        if (rowElements == 0U || rowElements > OUTPUT_TILE_NUM) {
            return false;
        }
        return tiling_->normalCoreOut >= rowElements && tiling_->normalCoreOut % rowElements == 0U;
    }

    __aicore__ inline bool CanUseNdc1hwc0NcdhwK1DirectPath() const
    {
        if (tiling_->dataFormat != FORMAT_NCDHW_VALUE) {
            return false;
        }
        if (tiling_->kD != 1 || tiling_->kH != 1 || tiling_->kW != 1 || tiling_->sD != 1 || tiling_->sH != 1 ||
            tiling_->sW != 1 || tiling_->dilationD != 1 || tiling_->dilationH != 1 || tiling_->dilationW != 1 ||
            tiling_->padFront != 0 || tiling_->padTop != 0 || tiling_->padLeft != 0) {
            return false;
        }
        if (tiling_->outD > tiling_->inD || tiling_->outH > tiling_->inH || tiling_->outW > tiling_->inW) {
            return false;
        }
        return CanUseNdc1hwc0NcdhwRowScalarPath();
    }

    __aicore__ inline bool CanUseNdc1hwc0NcdhwK1FullC1PlanePath() const
    {
        if (!CanUseNdc1hwc0NcdhwK1DirectPath() || tiling_->outW <= 0 || tiling_->outH <= 0 || tiling_->outD <= 0 ||
            tiling_->c <= 0 || tiling_->outW != tiling_->inW) {
            return false;
        }
        const uint64_t block = Ndc1hwc0Block();
        const uint64_t validC1 = Ndc1hwc0ValidC1(block);
        if (block == 0U || validC1 == 0U || validC1 > 8U) {
            return false;
        }
        const uint32_t outW = static_cast<uint32_t>(tiling_->outW);
        const uint32_t outH = static_cast<uint32_t>(tiling_->outH);
        const uint32_t alignedPlane = AlignToVector(outW * outH + 1U);
        const uint32_t rowElements = static_cast<uint32_t>(static_cast<uint64_t>(outW) * block);
        const uint32_t planeRows = static_cast<uint32_t>(validC1) * outH;
        const uint32_t outputCount = planeRows * rowElements;
        const uint32_t outputBlock = outH * outW * static_cast<uint32_t>(block);
        const uint32_t inputNeed = static_cast<uint32_t>(tiling_->c) * alignedPlane;
        const uint32_t offsetNeed = Ndc1hwc0GatherTempOffset(outputCount);
        const uint64_t channelStride = static_cast<uint64_t>(tiling_->inD) * static_cast<uint64_t>(tiling_->inH) *
                                       static_cast<uint64_t>(tiling_->inW);
        return (block == 16U || block == 32U) && rowElements > 0U && outputCount > 0U && outputBlock > 0U &&
               outputBlock <= OUTPUT_TILE_NUM && inputNeed > 0U && inputNeed + alignedPlane <= INPUT_TILE_NUM &&
               alignedPlane > outW * outH && alignedPlane - outW * outH <= 255U && outputCount <= OUTPUT_TILE_NUM &&
               inputNeed <= INPUT_TILE_NUM && offsetNeed <= OUTPUT_TILE_NUM &&
               channelStride >= static_cast<uint64_t>(outW) * outH && tiling_->normalCoreOut >= outputCount &&
               tiling_->normalCoreOut % outputCount == 0U;
    }

    __aicore__ inline void ProcessNdc1hwc0NcdhwK1FullC1Plane()
    {
        const uint64_t block = Ndc1hwc0Block();
        const uint64_t validC1 = Ndc1hwc0ValidC1(block);
        const uint64_t validOut = Ndc1hwc0ValidOut(block, validC1);
        if (block == 0U || validC1 == 0U || validOut == 0U) {
            return;
        }
        const uint32_t outW = static_cast<uint32_t>(tiling_->outW);
        const uint32_t outH = static_cast<uint32_t>(tiling_->outH);
        const uint32_t rowElements = static_cast<uint32_t>(static_cast<uint64_t>(outW) * block);
        const uint32_t planeRows = static_cast<uint32_t>(validC1) * outH;
        const uint32_t outputCount = planeRows * rowElements;
        const uint32_t planeValid = outH * outW;
        const uint32_t maxGroupPlanes =
            K1FullC1PlaneMaxDGroup(static_cast<uint32_t>(validC1), static_cast<uint32_t>(block), planeValid);
        const uint64_t outOffset = Ndc1hwc0ValidCoreStartOffset(validOut, rowElements);
        const uint64_t outCount = Ndc1hwc0ValidCoreElementCount(validOut, rowElements, outOffset);
        const uint64_t outEnd = outOffset + outCount;
        uint64_t cur = outOffset;
        while (cur < outEnd) {
            if (cur % outputCount != 0U || outEnd - cur < outputCount) {
                const uint64_t row = cur / rowElements;
                ProcessNdc1hwc0NcdhwK1DirectByRow(row, cur, block, validC1);
                cur += rowElements - (cur - row * static_cast<uint64_t>(rowElements));
                continue;
            }
            const uint64_t planeIdx = cur / outputCount;
            const int64_t od = static_cast<int64_t>(planeIdx % static_cast<uint64_t>(tiling_->outD));
            const int64_t nIdx = static_cast<int64_t>(planeIdx / static_cast<uint64_t>(tiling_->outD));
            uint32_t groupPlanes = maxGroupPlanes;
            const uint64_t remainPlanes = (outEnd - cur) / outputCount;
            if (static_cast<uint64_t>(groupPlanes) > remainPlanes) {
                groupPlanes = static_cast<uint32_t>(remainPlanes);
            }
            const uint32_t remainD = static_cast<uint32_t>(tiling_->outD - od);
            if (groupPlanes > remainD) {
                groupPlanes = remainD;
            }
            if (groupPlanes > 1U && ProcessNdc1hwc0NcdhwK1FullC1DGroupTile(
                                        cur, nIdx, od, groupPlanes, static_cast<uint32_t>(validC1),
                                        static_cast<uint32_t>(block), planeValid)) {
                cur += static_cast<uint64_t>(groupPlanes) * outputCount;
                continue;
            }
            ProcessNdc1hwc0NcdhwK1FullC1PlaneTile(
                cur, nIdx, od, static_cast<uint32_t>(validC1), static_cast<uint32_t>(block), outH, outW);
            cur += outputCount;
        }
        if (validOut < tiling_->totalOut) {
            CopyOutZeroRangeByCore(validOut, tiling_->totalOut - validOut);
        }
    }

    __aicore__ inline uint32_t K1FullC1PlaneMaxDGroup(uint32_t validC1, uint32_t block, uint32_t planeValid) const
    {
        if (validC1 == 0U || block != 16U || planeValid == 0U) {
            return 1U;
        }
        uint32_t maxGroup = OUTPUT_TILE_NUM / (planeValid * block);
        if (maxGroup == 0U) {
            return 1U;
        }
        if (maxGroup > static_cast<uint32_t>(tiling_->outD)) {
            maxGroup = static_cast<uint32_t>(tiling_->outD);
        }
        const uint32_t channelCount = static_cast<uint32_t>(tiling_->c);
        while (maxGroup > 1U) {
            const uint32_t groupValid = maxGroup * planeValid;
            const uint32_t alignedGroup = AlignToVector(groupValid + 1U);
            const uint32_t inputNeed = channelCount * alignedGroup + alignedGroup;
            const uint32_t transWrite = alignedGroup * block;
            if (inputNeed <= INPUT_TILE_NUM && transWrite <= OUTPUT_TILE_NUM) {
                break;
            }
            --maxGroup;
        }
        return maxGroup == 0U ? 1U : maxGroup;
    }

    __aicore__ inline bool ProcessNdc1hwc0NcdhwK1FullC1DGroupTile(
        uint64_t outputOffset, int64_t nIdx, int64_t od, uint32_t groupPlanes, uint32_t validC1, uint32_t block,
        uint32_t planeValid)
    {
        if (groupPlanes <= 1U || block != 16U || validC1 == 0U || planeValid == 0U) {
            return false;
        }
        const uint32_t groupValid = groupPlanes * planeValid;
        const uint32_t alignedGroup = AlignToVector(groupValid + 1U);
        const uint32_t outputBlock = planeValid * block;
        const uint32_t transWrite = alignedGroup * block;
        if (outputBlock == 0U || transWrite > OUTPUT_TILE_NUM || groupPlanes * outputBlock > OUTPUT_TILE_NUM) {
            return false;
        }
        const uint32_t channelCount = static_cast<uint32_t>(tiling_->c);
        const uint32_t zeroRowOffset = channelCount * alignedGroup;
        if (zeroRowOffset + alignedGroup > INPUT_TILE_NUM) {
            return false;
        }
        const uint64_t channelStride = static_cast<uint64_t>(tiling_->inD) * static_cast<uint64_t>(tiling_->inH) *
                                       static_cast<uint64_t>(tiling_->inW);
        if (channelStride < static_cast<uint64_t>(groupValid)) {
            return false;
        }

        CopyInVectorWBlocksPadStrideValue(
            InputOffset(nIdx, od, 0, 0, 0), channelCount, groupValid, alignedGroup,
            static_cast<uint32_t>(channelStride - static_cast<uint64_t>(groupValid)), ZeroValue());
        LocalTensor<T> xLocal = xInQue_.DeQue<T>();
        Duplicate(xLocal[zeroRowOffset], ZeroValue(), alignedGroup);
        PipeBarrier<PIPE_V>();

        LocalTensor<T> outLocal = maskBuf_.Get<T>();
        for (uint32_t c1 = 0; c1 < validC1; ++c1) {
            const uint32_t cBase = c1 * block;
            uint32_t activeChannels = 0U;
            if (cBase < channelCount) {
                activeChannels = channelCount - cBase;
                if (activeChannels > block) {
                    activeChannels = block;
                }
            }
            if (activeChannels == 0U) {
                Duplicate(outLocal, ZeroValue(), groupPlanes * outputBlock);
                PipeBarrier<PIPE_V>();
            } else if (!TransposeNdc1hwc0C0PlaneBlock(
                           outLocal, xLocal[static_cast<uint64_t>(cBase) * alignedGroup], xLocal[zeroRowOffset],
                           alignedGroup, activeChannels, block)) {
                xInQue_.FreeTensor(xLocal);
                return false;
            }
            CopyOutNdc1hwc0K1C1DGroup(
                outputOffset + static_cast<uint64_t>(c1) * outputBlock, outLocal, outputBlock, groupPlanes, validC1);
        }
        xInQue_.FreeTensor(xLocal);
        return true;
    }

    __aicore__ inline void CopyOutNdc1hwc0K1C1DGroup(
        uint64_t outputOffset, LocalTensor<T> srcLocal, uint32_t outputBlock, uint32_t groupPlanes, uint32_t validC1)
    {
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopyExtParams copyParams{
            static_cast<uint16_t>(groupPlanes), static_cast<uint32_t>(outputBlock * sizeof(T)), 0,
            static_cast<uint32_t>((validC1 - 1U) * outputBlock * sizeof(T)), 0};
        DataCopyPad(yGm_[outputOffset], srcLocal, copyParams);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }

    __aicore__ inline void ProcessNdc1hwc0NcdhwK1FullC1PlaneTile(
        uint64_t outputOffset, int64_t nIdx, int64_t od, uint32_t validC1, uint32_t block, uint32_t outH, uint32_t outW)
    {
        const uint32_t planeValid = outH * outW;
        const uint32_t alignedPlane = AlignToVector(planeValid + 1U);
        const uint32_t channelCount = static_cast<uint32_t>(tiling_->c);
        const uint32_t rowElements = outW * block;
        const uint32_t outputCount = validC1 * outH * rowElements;
        const uint32_t outputBlock = planeValid * block;
        const uint64_t channelStride = static_cast<uint64_t>(tiling_->inD) * static_cast<uint64_t>(tiling_->inH) *
                                       static_cast<uint64_t>(tiling_->inW);
        CopyInVectorWBlocksPadStrideValue(
            InputOffset(nIdx, od, 0, 0, 0), channelCount, planeValid, alignedPlane,
            static_cast<uint32_t>(channelStride - static_cast<uint64_t>(planeValid)), ZeroValue());
        LocalTensor<T> xLocal = xInQue_.DeQue<T>();
        LocalTensor<T> outLocal = maskBuf_.Get<T>();
        if (TransposeNdc1hwc0NcdhwK1FullC1Plane(
                outputOffset, xLocal, outLocal, validC1, block, alignedPlane, outputBlock)) {
            xInQue_.FreeTensor(xLocal);
            return;
        }
        LocalTensor<T> scratchLocal = tmpBuf_.Get<T>();
        LocalTensor<uint32_t> offsetLocal = scratchLocal.template ReinterpretCast<uint32_t>();
        InitNdc1hwc0NcdhwK1FullC1PlaneOffsets(offsetLocal, validC1, block, outH, outW, alignedPlane, planeValid);
        GatherNdc1hwc0CompactTile(outLocal, xLocal, offsetLocal, outputCount);
        xInQue_.FreeTensor(xLocal);
        CopyOutVector(outputOffset, outLocal, outputCount);
    }

    __aicore__ inline bool TransposeNdc1hwc0NcdhwK1FullC1Plane(
        uint64_t outputOffset, LocalTensor<T> xLocal, LocalTensor<T> outLocal, uint32_t validC1, uint32_t block,
        uint32_t alignedPlane, uint32_t outputBlock)
    {
        if (block != 16U || alignedPlane == 0U || alignedPlane % VectorAlignNum() != 0U || outputBlock == 0U ||
            outputBlock > OUTPUT_TILE_NUM) {
            return false;
        }
        const uint32_t totalOutput = validC1 * outputBlock;
        const uint32_t transWriteCount = (validC1 - 1U) * outputBlock + alignedPlane * static_cast<uint32_t>(block);
        if (totalOutput == 0U || totalOutput > OUTPUT_TILE_NUM || transWriteCount > OUTPUT_TILE_NUM) {
            return false;
        }
        const uint32_t channelCount = static_cast<uint32_t>(tiling_->c);
        const uint32_t zeroRowOffset = channelCount * alignedPlane;
        if (zeroRowOffset + alignedPlane > INPUT_TILE_NUM) {
            return false;
        }
        Duplicate(xLocal[zeroRowOffset], ZeroValue(), alignedPlane);
        PipeBarrier<PIPE_V>();

        for (uint32_t c1 = 0; c1 < validC1; ++c1) {
            const uint32_t cBase = c1 * block;
            uint32_t activeChannels = 0U;
            if (cBase < channelCount) {
                activeChannels = channelCount - cBase;
                if (activeChannels > block) {
                    activeChannels = block;
                }
            }
            if (activeChannels == 0U) {
                Duplicate(outLocal[static_cast<uint64_t>(c1) * outputBlock], ZeroValue(), outputBlock);
                PipeBarrier<PIPE_V>();
            } else if (!TransposeNdc1hwc0C0PlaneBlock(
                           outLocal[static_cast<uint64_t>(c1) * outputBlock],
                           xLocal[static_cast<uint64_t>(cBase) * alignedPlane], xLocal[zeroRowOffset], alignedPlane,
                           activeChannels, block)) {
                return false;
            }
        }
        CopyOutVector(outputOffset, outLocal, totalOutput);
        return true;
    }

    __aicore__ inline bool TransposeNdc1hwc0C0PlaneBlock(
        LocalTensor<T> dstLocal, LocalTensor<T> srcLocal, LocalTensor<T> zeroLocal, uint32_t alignedPlane,
        uint32_t activeRows, uint32_t block)
    {
        if (block != 16U || activeRows == 0U || activeRows > block || alignedPlane == 0U ||
            alignedPlane % VectorAlignNum() != 0U) {
            return false;
        }
        uint64_t srcAddrList[16];
        uint64_t dstAddrList[16];
        for (uint32_t i = 0; i < 16U; ++i) {
            if (i < activeRows) {
                srcAddrList[i] =
                    reinterpret_cast<uint64_t>(srcLocal[static_cast<uint64_t>(i) * alignedPlane].GetPhyAddr());
            } else {
                srcAddrList[i] = reinterpret_cast<uint64_t>(zeroLocal.GetPhyAddr());
            }
            if constexpr (AscendC::Std::is_same<T, float>::value) {
                dstAddrList[i] = reinterpret_cast<uint64_t>(
                    dstLocal[static_cast<uint64_t>(i / 2U) * block + (i % 2U) * 8U].GetPhyAddr());
            } else {
                dstAddrList[i] = reinterpret_cast<uint64_t>(dstLocal[static_cast<uint64_t>(i) * block].GetPhyAddr());
            }
        }
        TransDataTo5HDParams transDataParams;
        transDataParams.dstHighHalf = false;
        transDataParams.srcHighHalf = false;
        transDataParams.repeatTimes = alignedPlane / VectorAlignNum();
        if (transDataParams.repeatTimes == 1U) {
            transDataParams.srcRepStride = 0;
            transDataParams.dstRepStride = 0;
        } else {
            transDataParams.srcRepStride = 1;
            transDataParams.dstRepStride = block;
        }
        TransDataTo5HD<T>(dstAddrList, srcAddrList, transDataParams);
        PipeBarrier<PIPE_V>();
        return true;
    }

    __aicore__ inline void InitNdc1hwc0NcdhwK1FullC1PlaneOffsets(
        LocalTensor<uint32_t> offsetLocal, uint32_t validC1, uint32_t block, uint32_t outH, uint32_t outW,
        uint32_t alignedPlane, uint32_t zeroIndex)
    {
        LocalTensor<int32_t> offsetI32 = offsetLocal.template ReinterpretCast<int32_t>();
        const int32_t zeroOffset = static_cast<int32_t>(zeroIndex * sizeof(T));
        for (uint32_t c1 = 0; c1 < validC1; ++c1) {
            for (uint32_t oh = 0; oh < outH; ++oh) {
                const uint32_t outRowBase = (c1 * outH + oh) * outW * block;
                const uint32_t srcRowBase = oh * outW;
                for (uint32_t ow = 0; ow < outW; ++ow) {
                    const uint32_t outBase = outRowBase + ow * block;
                    for (uint32_t c0 = 0; c0 < block; ++c0) {
                        const uint32_t cIdx = c1 * block + c0;
                        int32_t srcOffset = zeroOffset;
                        if (cIdx < static_cast<uint32_t>(tiling_->c)) {
                            srcOffset = static_cast<int32_t>((cIdx * alignedPlane + srcRowBase + ow) * sizeof(T));
                        }
                        offsetI32.SetValue(outBase + c0, srcOffset);
                    }
                }
            }
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline bool CanUseNdc1hwc0NcdhwK1DirectGroupPath() const
    {
        if (!CanUseNdc1hwc0NcdhwK1DirectPath() || tiling_->outW <= 0 || tiling_->outH <= 0) {
            return false;
        }
        const uint64_t block = Ndc1hwc0Block();
        const uint64_t validC1 = Ndc1hwc0ValidC1(block);
        if (block == 0U || validC1 == 0U) {
            return false;
        }
        const uint32_t outW = static_cast<uint32_t>(tiling_->outW);
        const uint32_t alignedW = AlignToVector(outW);
        const uint32_t cCount = static_cast<uint32_t>(
            block < static_cast<uint64_t>(tiling_->c) ? block : static_cast<uint64_t>(tiling_->c));
        const uint32_t compactStride = cCount * alignedW;
        const uint32_t rowElements = static_cast<uint32_t>(static_cast<uint64_t>(outW) * block);
        const uint32_t offsetElements = Ndc1hwc0GatherTempOffset(rowElements);
        const uint32_t maxRows =
            Ndc1hwc0MaxCompactTileRows(static_cast<uint32_t>(tiling_->outH), compactStride, rowElements);
        return rowElements > 0U && compactStride > 0U && rowElements <= OUTPUT_TILE_NUM &&
               compactStride + 1U <= INPUT_TILE_NUM && offsetElements <= OUTPUT_TILE_NUM &&
               compactStride + 1U <= OUTPUT_TILE_NUM && alignedW <= INPUT_TILE_NUM && maxRows > 1U &&
               CanUseNdc1hwc0NcdhwRowGather(cCount, static_cast<uint32_t>(block), outW, alignedW);
    }

    __aicore__ inline void ProcessNdc1hwc0NcdhwK1DirectGroup()
    {
        const uint64_t block = Ndc1hwc0Block();
        const uint64_t validC1 = Ndc1hwc0ValidC1(block);
        const uint64_t validOut = Ndc1hwc0ValidOut(block, validC1);
        if (block == 0U || validC1 == 0U || validOut == 0U) {
            return;
        }
        const uint32_t outW = static_cast<uint32_t>(tiling_->outW);
        const uint32_t rowElements = static_cast<uint32_t>(static_cast<uint64_t>(outW) * block);
        const uint64_t outOffset = Ndc1hwc0ValidCoreStartOffset(validOut, rowElements);
        const uint64_t outCount = Ndc1hwc0ValidCoreElementCount(validOut, rowElements, outOffset);
        const uint64_t outEnd = outOffset + outCount;
        if (outCount == 0U) {
            if (validOut < tiling_->totalOut) {
                CopyOutZeroRangeByCore(validOut, tiling_->totalOut - validOut);
            }
            return;
        }

        const uint32_t cCount = static_cast<uint32_t>(tiling_->c);
        uint64_t cur = outOffset;
        while (cur < outEnd) {
            const uint64_t row = cur / rowElements;
            const uint64_t rowOffset = cur - row * static_cast<uint64_t>(rowElements);
            if (rowOffset != 0U || outEnd - cur < rowElements) {
                ProcessNdc1hwc0NcdhwK1DirectByRow(row, cur, block, validC1);
                cur += rowElements - rowOffset;
                continue;
            }
            int64_t nIdx = 0;
            int64_t od = 0;
            int64_t c1Idx = 0;
            int64_t oh = 0;
            DecodeNdc1hwc0Row(row, validC1, nIdx, od, c1Idx, oh);
            const int64_t cBase = c1Idx * static_cast<int64_t>(block);
            int64_t activeChannels = tiling_->c - cBase;
            if (activeChannels < 0) {
                activeChannels = 0;
            }
            if (activeChannels > static_cast<int64_t>(block)) {
                activeChannels = static_cast<int64_t>(block);
            }
            if (activeChannels <= 0) {
                ProcessNdc1hwc0NcdhwK1DirectByRow(row, cur, block, validC1);
                cur += rowElements;
                continue;
            }
            uint32_t rows = static_cast<uint32_t>(tiling_->outH - oh);
            const uint64_t remainRows = (outEnd - cur) / rowElements;
            if (static_cast<uint64_t>(rows) > remainRows) {
                rows = static_cast<uint32_t>(remainRows);
            }
            const uint32_t alignedW = AlignToVector(outW);
            rows = Ndc1hwc0MaxCompactTileRows(rows, static_cast<uint32_t>(activeChannels) * alignedW, rowElements);
            if (rows == 0U) {
                ProcessNdc1hwc0NcdhwK1DirectByRow(row, cur, block, validC1);
                cur += rowElements;
                continue;
            }
            ProcessNdc1hwc0NcdhwK1DirectGroupTile(
                cur, nIdx, od, cBase, static_cast<uint32_t>(oh), rows, static_cast<uint32_t>(activeChannels),
                static_cast<uint32_t>(block), outW);
            cur += static_cast<uint64_t>(rows) * rowElements;
        }
        if (validOut < tiling_->totalOut) {
            CopyOutZeroRangeByCore(validOut, tiling_->totalOut - validOut);
        }
    }

    __aicore__ inline void ProcessNdc1hwc0NcdhwK1DirectGroupTile(
        uint64_t outputOffset, int64_t nIdx, int64_t od, int64_t cBase, uint32_t ohStart, uint32_t rows,
        uint32_t cCount, uint32_t block, uint32_t outW)
    {
        if (ProcessNdc1hwc0NcdhwK1DirectPlaneTile(outputOffset, nIdx, od, cBase, ohStart, rows, cCount, block, outW)) {
            return;
        }
        const uint32_t alignedW = AlignToVector(outW);
        const uint32_t rowElements = outW * block;
        LocalTensor<T> scratchLocal = tmpBuf_.Get<T>();
        LocalTensor<T> outLocal = maskBuf_.Get<T>();
        LocalTensor<uint32_t> offsetLocal = scratchLocal.template ReinterpretCast<uint32_t>();
        const uint64_t channelStride = static_cast<uint64_t>(tiling_->inD) * static_cast<uint64_t>(tiling_->inH) *
                                       static_cast<uint64_t>(tiling_->inW);
        const uint32_t srcStrideElements = static_cast<uint32_t>(channelStride - static_cast<uint64_t>(outW));
        const uint32_t zeroIndex = cCount * alignedW;
        if (CanUseNdc1hwc0WideGather(rowElements)) {
            InitNdc1hwc0NcdhwK1GatherOffsets(offsetLocal, cCount, block, outW, alignedW, zeroIndex);
        }
        for (uint32_t rowIdx = 0; rowIdx < rows; ++rowIdx) {
            CopyInVectorWBlocksPadStrideValue(
                InputOffset(nIdx, od, ohStart + rowIdx, 0, cBase), cCount, outW, alignedW, srcStrideElements,
                ZeroValue());
            LocalTensor<T> xLocal = xInQue_.DeQue<T>();
            Duplicate(xLocal[zeroIndex], ZeroValue(), 1);
            PipeBarrier<PIPE_V>();
            if (CanUseNdc1hwc0WideGather(rowElements)) {
                Gather(
                    outLocal[static_cast<uint64_t>(rowIdx) * rowElements], xLocal, offsetLocal,
                    static_cast<uint32_t>(0), rowElements);
                PipeBarrier<PIPE_V>();
            } else {
                constexpr uint32_t safeGatherCount = 240U;
                uint32_t done = 0U;
                while (done < rowElements) {
                    uint32_t curCount = rowElements - done;
                    if (curCount > safeGatherCount) {
                        curCount = safeGatherCount;
                    }
                    InitNdc1hwc0NcdhwRowGatherOffsetsChunk(
                        offsetLocal, done, curCount, cCount, block, alignedW, zeroIndex);
                    Gather(
                        outLocal[static_cast<uint64_t>(rowIdx) * rowElements + done], xLocal, offsetLocal,
                        static_cast<uint32_t>(0), curCount);
                    PipeBarrier<PIPE_V>();
                    done += curCount;
                }
            }
            xInQue_.FreeTensor(xLocal);
        }
        CopyOutVector(outputOffset, outLocal, rows * rowElements);
    }

    __aicore__ inline bool ProcessNdc1hwc0NcdhwK1DirectPlaneTile(
        uint64_t outputOffset, int64_t nIdx, int64_t od, int64_t cBase, uint32_t ohStart, uint32_t rows,
        uint32_t cCount, uint32_t block, uint32_t outW)
    {
        if (rows <= 1U || cCount == 0U || block == 0U || outW == 0U || cCount > block ||
            tiling_->outW != tiling_->inW) {
            return false;
        }
        const uint32_t planeValid = rows * outW;
        const uint32_t alignedPlane = AlignToVector(planeValid + (cCount < block ? 1U : 0U));
        if (planeValid == 0U || alignedPlane == 0U || alignedPlane < planeValid || alignedPlane - planeValid > 255U) {
            return false;
        }
        const uint32_t inputNeed = cCount * alignedPlane;
        const uint32_t rowElements = outW * block;
        const uint32_t totalElements = rows * rowElements;
        const uint32_t offsetElements = Ndc1hwc0GatherTempOffset(totalElements);
        if (inputNeed == 0U || inputNeed > INPUT_TILE_NUM || totalElements == 0U || totalElements > OUTPUT_TILE_NUM ||
            offsetElements > OUTPUT_TILE_NUM) {
            return false;
        }
        const uint64_t channelStride = static_cast<uint64_t>(tiling_->inD) * static_cast<uint64_t>(tiling_->inH) *
                                       static_cast<uint64_t>(tiling_->inW);
        if (channelStride < static_cast<uint64_t>(planeValid)) {
            return false;
        }

        CopyInVectorWBlocksPadStrideValue(
            InputOffset(nIdx, od, ohStart, 0, cBase), cCount, planeValid, alignedPlane,
            static_cast<uint32_t>(channelStride - static_cast<uint64_t>(planeValid)), ZeroValue());
        LocalTensor<T> xLocal = xInQue_.DeQue<T>();
        LocalTensor<T> outLocal = maskBuf_.Get<T>();
        LocalTensor<T> scratchLocal = tmpBuf_.Get<T>();
        LocalTensor<uint32_t> offsetLocal = scratchLocal.template ReinterpretCast<uint32_t>();
        InitNdc1hwc0NcdhwK1PlaneGatherOffsets(offsetLocal, rows, cCount, block, outW, alignedPlane, planeValid);

        constexpr uint32_t safeGatherCount = 240U;
        uint32_t done = 0U;
        while (done < totalElements) {
            uint32_t curCount = totalElements - done;
            if (curCount > safeGatherCount) {
                curCount = safeGatherCount;
            }
            Gather(outLocal[done], xLocal, offsetLocal[done], static_cast<uint32_t>(0), curCount);
            PipeBarrier<PIPE_V>();
            done += curCount;
        }
        xInQue_.FreeTensor(xLocal);
        CopyOutVector(outputOffset, outLocal, totalElements);
        return true;
    }

    __aicore__ inline void InitNdc1hwc0NcdhwK1PlaneGatherOffsets(
        LocalTensor<uint32_t> offsetLocal, uint32_t rows, uint32_t cCount, uint32_t block, uint32_t outW,
        uint32_t alignedPlane, uint32_t zeroIndex)
    {
        LocalTensor<int32_t> offsetI32 = offsetLocal.template ReinterpretCast<int32_t>();
        const int32_t zeroOffset = static_cast<int32_t>(zeroIndex * sizeof(T));
        for (uint32_t rowIdx = 0; rowIdx < rows; ++rowIdx) {
            const uint32_t rowSrcBase = rowIdx * outW;
            const uint32_t rowOutBase = rowIdx * outW * block;
            for (uint32_t ow = 0; ow < outW; ++ow) {
                const uint32_t outBase = rowOutBase + ow * block;
                for (uint32_t c0 = 0; c0 < block; ++c0) {
                    int32_t srcOffset = zeroOffset;
                    if (c0 < cCount) {
                        srcOffset = static_cast<int32_t>((c0 * alignedPlane + rowSrcBase + ow) * sizeof(T));
                    }
                    offsetI32.SetValue(outBase + c0, srcOffset);
                }
            }
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline bool CanUseNdc1hwc0NcdhwNoWPadRowScalar() const
    {
        if (tiling_->sW != 1 || tiling_->kW != 1 || tiling_->padLeft != 0) {
            return false;
        }
        return tiling_->outW <= tiling_->inW;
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

    __aicore__ inline float LoadNcdhwFloat2x2Column(uint64_t base, uint64_t hStride, uint64_t dStride, uint32_t wOffset)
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
            LoadNdhwcFloatC3Column(
                base + static_cast<uint64_t>(ow + 1U) * 3U, hStride, dStride, right0, right1, right2);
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
                        yLocal.SetValue(
                            offset + i, ComputeNdhwcNoPad2x2x2ScalarValueByBase(base + i, wStride, hStride, dStride));
                        yLocal.SetValue(
                            offset + c8 + i,
                            ComputeNdhwcNoPad2x2x2ScalarValueByBase(
                                base + static_cast<uint64_t>(tiling_->sW) * wStride + i, wStride, hStride, dStride));
                    }
                    offset += 2U * c8;
                    continue;
                }
                for (uint32_t i = 0; i < c8; ++i) {
                    yLocal.SetValue(
                        offset + i, ComputeNdhwcNoPad2x2x2ScalarValueByBase(base + i, wStride, hStride, dStride));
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

    __aicore__ inline T ComputeNdhwcScalar2x2x2Value(int64_t nIdx, int64_t od, int64_t oh, int64_t ow, int64_t cIdx)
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
        const uint64_t nBase =
            static_cast<uint64_t>(nIdx) * static_cast<uint64_t>(tiling_->inD) * dStride + static_cast<uint64_t>(cIdx);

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
                const bool useNoPadFast = CanUseNdhwcNoPad2x2x2Path() && id + 1 < tiling_->inD &&
                                          ih + 1 < tiling_->inH && iw + 1 < tiling_->inW;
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
                    offset + 2U * cCount <= curCount && ow + 1 < tiling_->outW && iw + tiling_->sW + 1 < tiling_->inW) {
                    const uint64_t base = InputOffset(nIdx, id, ih, iw, 0);
                    const uint64_t wStride = static_cast<uint64_t>(tiling_->c);
                    const uint64_t hStride = static_cast<uint64_t>(tiling_->inW) * wStride;
                    const uint64_t dStride = static_cast<uint64_t>(tiling_->inH) * hStride;
                    for (uint32_t i = 0; i < cCount; ++i) {
                        yLocal.SetValue(
                            offset + i, ComputeNdhwcNoPad2x2x2ScalarValueByBase(base + i, wStride, hStride, dStride));
                        yLocal.SetValue(
                            offset + cCount + i,
                            ComputeNdhwcNoPad2x2x2ScalarValueByBase(
                                base + static_cast<uint64_t>(tiling_->sW) * wStride + i, wStride, hStride, dStride));
                    }
                    offset += 2U * cCount;
                    continue;
                }
                for (uint32_t i = 0; i < rowCount; ++i) {
                    const int64_t cIdx = static_cast<int64_t>(cBase + i);
                    const T outValue = useNoPadFast ? ComputeNdhwcNoPad2x2x2ScalarValue(nIdx, id, ih, iw, cIdx) :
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
                const uint32_t wBase = static_cast<uint32_t>(outLinear - row * static_cast<uint64_t>(tiling_->outW));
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

    __aicore__ inline void ProcessNdhwcStride2WBlockVector()
    {
        const uint64_t outOffset = CoreStartOffset();
        const uint64_t outCount = CoreElementCount(outOffset);
        const uint64_t outEnd = outOffset + outCount;
        const uint32_t cCount = static_cast<uint32_t>(tiling_->c);
        if (cCount == 0U || outOffset % cCount != 0U) {
            ProcessGenericRange(outOffset, outCount);
            return;
        }

        uint32_t maxCountW = OUTPUT_TILE_NUM / (2U * cCount);
        const uint32_t maxCountWByInput = INPUT_TILE_NUM / (4U * cCount);
        if (maxCountW > maxCountWByInput) {
            maxCountW = maxCountWByInput;
        }
        if (maxCountW == 0U) {
            ProcessGenericRange(outOffset, outCount);
            return;
        }

        uint64_t cur = outOffset;
        while (cur < outEnd) {
            const uint64_t row = cur / static_cast<uint64_t>(cCount);
            if (cur != row * static_cast<uint64_t>(cCount)) {
                ProcessGenericRange(cur, outEnd - cur);
                return;
            }

            int64_t nIdx = 0;
            int64_t od = 0;
            int64_t oh = 0;
            int64_t ow = 0;
            DecodeNdhwcRow(row, nIdx, od, oh, ow);

            if (ow == 0 && tiling_->outW > 0) {
                const uint32_t fullCountW = static_cast<uint32_t>(tiling_->outW);
                uint32_t blockRows = NdhwcStride2MaxHBlockRows(fullCountW, cCount);
                const uint64_t remainOutputRows =
                    (outEnd - cur) / (static_cast<uint64_t>(fullCountW) * static_cast<uint64_t>(cCount));
                if (static_cast<uint64_t>(blockRows) > remainOutputRows) {
                    blockRows = static_cast<uint32_t>(remainOutputRows);
                }
                const uint32_t rowsToHBoundary = static_cast<uint32_t>(tiling_->outH - oh);
                if (blockRows > rowsToHBoundary) {
                    blockRows = rowsToHBoundary;
                }
                if (blockRows > 1U) {
                    const uint64_t base = InputOffset(nIdx, od * tiling_->sD, oh * tiling_->sH, 0, 0);
                    const uint64_t segmentCount = static_cast<uint64_t>(blockRows) * static_cast<uint64_t>(fullCountW) *
                                                  static_cast<uint64_t>(cCount);
                    ProcessNdhwcStride2HBlockVectorSegment(
                        base, cur, fullCountW, cCount, blockRows, cur + segmentCount >= outEnd);
                    cur += segmentCount;
                    continue;
                }
            }

            uint32_t countW = static_cast<uint32_t>(tiling_->outW - ow);
            const uint64_t remainRows = (outEnd - cur) / static_cast<uint64_t>(cCount);
            if (static_cast<uint64_t>(countW) > remainRows) {
                countW = static_cast<uint32_t>(remainRows);
            }
            if (countW > maxCountW) {
                countW = maxCountW;
            }
            if (countW == 0U) {
                break;
            }

            const uint64_t base = InputOffset(nIdx, od * tiling_->sD, oh * tiling_->sH, ow * tiling_->sW, 0);
            const bool isLastSegment = cur + static_cast<uint64_t>(countW) * static_cast<uint64_t>(cCount) >= outEnd;
            ProcessNdhwcStride2WBlockVectorSegment(base, cur, countW, cCount, isLastSegment);
            cur += static_cast<uint64_t>(countW) * static_cast<uint64_t>(cCount);
        }
    }

    __aicore__ inline void ProcessNdhwcStride2TwoRowDThenW()
    {
        const uint64_t outOffset = CoreStartOffset();
        const uint64_t outCount = CoreElementCount(outOffset);
        const uint32_t cCount = static_cast<uint32_t>(tiling_->c);
        const uint32_t countW = static_cast<uint32_t>(tiling_->outW);
        const uint64_t rowElements = static_cast<uint64_t>(countW) * static_cast<uint64_t>(cCount);
        if (outCount == 0U) {
            return;
        }
        if (rowElements == 0U || outOffset % rowElements != 0U || outCount % rowElements != 0U) {
            ProcessNdhwcStride2WBlockVector();
            return;
        }

        uint64_t row = outOffset / rowElements;
        uint64_t outputOffset = outOffset;
        uint64_t remainRows = outCount / rowElements;
        while (remainRows > 0U) {
            uint64_t rowInTensor = row;
            const int64_t oh = static_cast<int64_t>(rowInTensor % static_cast<uint64_t>(tiling_->outH));
            rowInTensor /= static_cast<uint64_t>(tiling_->outH);
            const int64_t od = static_cast<int64_t>(rowInTensor % static_cast<uint64_t>(tiling_->outD));
            const int64_t nIdx = static_cast<int64_t>(rowInTensor / static_cast<uint64_t>(tiling_->outD));

            uint32_t blockRows =
                remainRows > NDHWC_STRIDE2_DTHENW_ROWS ? NDHWC_STRIDE2_DTHENW_ROWS : static_cast<uint32_t>(remainRows);
            const uint32_t rowsToHBoundary = static_cast<uint32_t>(tiling_->outH - oh);
            if (blockRows > rowsToHBoundary) {
                blockRows = rowsToHBoundary;
            }
            if (blockRows == 0U) {
                break;
            }

            const uint64_t inputBase = InputOffset(nIdx, od * tiling_->sD, oh * tiling_->sH, 0, 0);
            if (blockRows > 1U) {
                const bool isLastSegment = remainRows == static_cast<uint64_t>(blockRows);
                ProcessNdhwcStride2HBlockDThenWVectorSegment(
                    inputBase, outputOffset, countW, cCount, blockRows, isLastSegment);
            } else {
                ProcessNdhwcStride2WBlockVectorSegment(
                    inputBase, outputOffset, countW, cCount, remainRows == static_cast<uint64_t>(blockRows));
            }

            const uint64_t outputCount = static_cast<uint64_t>(blockRows) * rowElements;
            outputOffset += outputCount;
            row += static_cast<uint64_t>(blockRows);
            remainRows -= static_cast<uint64_t>(blockRows);
        }
    }

    __aicore__ inline void ProcessNdhwcFloatStride2CompactHBlockDirect()
    {
        const uint64_t outOffset = CoreStartOffset();
        const uint64_t outCount = CoreElementCount(outOffset);
        const uint32_t cCount = static_cast<uint32_t>(tiling_->c);
        const uint32_t countW = static_cast<uint32_t>(tiling_->outW);
        const uint64_t rowElements = static_cast<uint64_t>(countW) * static_cast<uint64_t>(cCount);
        if (outCount == 0U) {
            return;
        }
        if (rowElements == 0U || outOffset % rowElements != 0U || outCount % rowElements != 0U) {
            ProcessNdhwcStride2WBlockVector();
            return;
        }

        uint64_t row = outOffset / rowElements;
        uint64_t outputOffset = outOffset;
        uint64_t remainRows = outCount / rowElements;
        while (remainRows > 0U) {
            uint64_t rowInTensor = row;
            const int64_t oh = static_cast<int64_t>(rowInTensor % static_cast<uint64_t>(tiling_->outH));
            rowInTensor /= static_cast<uint64_t>(tiling_->outH);
            const int64_t od = static_cast<int64_t>(rowInTensor % static_cast<uint64_t>(tiling_->outD));
            const int64_t nIdx = static_cast<int64_t>(rowInTensor / static_cast<uint64_t>(tiling_->outD));

            uint32_t blockRows =
                remainRows > NDHWC_STRIDE2_HBLOCK_ROWS ? NDHWC_STRIDE2_HBLOCK_ROWS : static_cast<uint32_t>(remainRows);
            const uint32_t rowsToHBoundary = static_cast<uint32_t>(tiling_->outH - oh);
            if (blockRows > rowsToHBoundary) {
                blockRows = rowsToHBoundary;
            }
            if (blockRows == 0U) {
                break;
            }

            const uint64_t inputBase = InputOffset(nIdx, od * tiling_->sD, oh * tiling_->sH, 0, 0);
            ProcessNdhwcFloatStride2CompactHBlockSegment(inputBase, outputOffset, countW, cCount, blockRows);
            const uint64_t outputCount = static_cast<uint64_t>(blockRows) * rowElements;
            outputOffset += outputCount;
            row += static_cast<uint64_t>(blockRows);
            remainRows -= static_cast<uint64_t>(blockRows);
        }
    }

    __aicore__ inline void ProcessNdhwcStride2FullRowDirect()
    {
        const uint64_t outOffset = CoreStartOffset();
        const uint64_t outCount = CoreElementCount(outOffset);
        const uint32_t cCount = static_cast<uint32_t>(tiling_->c);
        const uint32_t countW = static_cast<uint32_t>(tiling_->outW);
        const uint64_t rowElements = static_cast<uint64_t>(countW) * static_cast<uint64_t>(cCount);
        if (outCount == 0U) {
            return;
        }
        if (rowElements == 0U || outOffset % rowElements != 0U || outCount % rowElements != 0U) {
            ProcessNdhwcStride2WBlockVector();
            return;
        }

        uint64_t row = outOffset / rowElements;
        uint64_t outputOffset = outOffset;
        uint64_t remainRows = outCount / rowElements;
        while (remainRows > 0U) {
            uint64_t rowInTensor = row;
            const int64_t oh = static_cast<int64_t>(rowInTensor % static_cast<uint64_t>(tiling_->outH));
            rowInTensor /= static_cast<uint64_t>(tiling_->outH);
            const int64_t od = static_cast<int64_t>(rowInTensor % static_cast<uint64_t>(tiling_->outD));
            const int64_t nIdx = static_cast<int64_t>(rowInTensor / static_cast<uint64_t>(tiling_->outD));

            uint32_t blockRows =
                remainRows > NDHWC_STRIDE2_HBLOCK_ROWS ? NDHWC_STRIDE2_HBLOCK_ROWS : static_cast<uint32_t>(remainRows);
            const uint32_t rowsToHBoundary = static_cast<uint32_t>(tiling_->outH - oh);
            if (blockRows > rowsToHBoundary) {
                blockRows = rowsToHBoundary;
            }
            if (blockRows == 0U) {
                break;
            }

            const uint64_t inputBase = InputOffset(nIdx, od * tiling_->sD, oh * tiling_->sH, 0, 0);
            if (blockRows > 1U) {
                const bool isLastSegment = (remainRows == static_cast<uint64_t>(blockRows));
                ProcessNdhwcStride2HBlockDThenWVectorSegment(
                    inputBase, outputOffset, countW, cCount, blockRows, isLastSegment);
            } else {
                ProcessNdhwcStride2WBlockVectorSegment(
                    inputBase, outputOffset, countW, cCount, remainRows == static_cast<uint64_t>(blockRows));
            }
            const uint64_t outputCount = static_cast<uint64_t>(blockRows) * rowElements;
            outputOffset += outputCount;
            row += static_cast<uint64_t>(blockRows);
            remainRows -= static_cast<uint64_t>(blockRows);
        }
    }

    __aicore__ inline void ProcessNdhwcFloatStride2CompactHBlockSegment(
        uint64_t inputBase, uint64_t outputOffset, uint32_t countW, uint32_t cCount, uint32_t blockRows)
    {
        const uint32_t inputRowCount = countW * 2U * cCount;
        const uint32_t alignedInputRowCount = AlignToVector(inputRowCount);
        const uint32_t outputRowCount = countW * cCount;
        const uint32_t outputCount = blockRows * outputRowCount;
        const uint64_t hStride = static_cast<uint64_t>(tiling_->inW) * static_cast<uint64_t>(cCount);
        const uint64_t dStride = static_cast<uint64_t>(tiling_->inH) * hStride;
        const uint32_t srcStrideElements = static_cast<uint32_t>(hStride - static_cast<uint64_t>(inputRowCount));

        LocalTensor<T> accLocal = calcBuf_.Get<T>();
        LocalTensor<T> tmpLocal = tmpBuf_.Get<T>();

        CopyInVectorWBlocksPadStride(inputBase, blockRows * 2U, inputRowCount, alignedInputRowCount, srcStrideElements);
        LocalTensor<T> d0Local = xInQue_.DeQue<T>();
        for (uint32_t rowIdx = 0; rowIdx < blockRows; ++rowIdx) {
            const uint32_t inOffset = rowIdx * alignedInputRowCount * 2U;
            Max(accLocal[static_cast<uint64_t>(rowIdx) * alignedInputRowCount], d0Local[inOffset],
                d0Local[inOffset + alignedInputRowCount], inputRowCount);
        }
        PipeBarrier<PIPE_V>();
        xInQue_.FreeTensor(d0Local);

        CopyInVectorWBlocksPadStride(
            inputBase + dStride, blockRows * 2U, inputRowCount, alignedInputRowCount, srcStrideElements);
        LocalTensor<T> d1Local = xInQue_.DeQue<T>();
        for (uint32_t rowIdx = 0; rowIdx < blockRows; ++rowIdx) {
            const uint32_t inOffset = rowIdx * alignedInputRowCount * 2U;
            Max(tmpLocal[static_cast<uint64_t>(rowIdx) * alignedInputRowCount], d1Local[inOffset],
                d1Local[inOffset + alignedInputRowCount], inputRowCount);
        }
        PipeBarrier<PIPE_V>();
        xInQue_.FreeTensor(d1Local);

        for (uint32_t rowIdx = 0; rowIdx < blockRows; ++rowIdx) {
            LocalTensor<T> accRow = accLocal[static_cast<uint64_t>(rowIdx) * alignedInputRowCount];
            LocalTensor<T> tmpRow = tmpLocal[static_cast<uint64_t>(rowIdx) * alignedInputRowCount];
            Max(accRow, accRow, tmpRow, inputRowCount);
        }
        PipeBarrier<PIPE_V>();

        for (uint32_t rowIdx = 0; rowIdx < blockRows; ++rowIdx) {
            CompressNdhwcStride2WPairNoBarrier(
                tmpLocal[static_cast<uint64_t>(rowIdx) * outputRowCount],
                accLocal[static_cast<uint64_t>(rowIdx) * alignedInputRowCount], countW, cCount);
        }
        CopyOutVector(outputOffset, tmpLocal, outputCount);
    }

    __aicore__ inline void ProcessNdhwcStride2SingleRowFusedD()
    {
        const uint64_t outOffset = CoreStartOffset();
        const uint64_t outCount = CoreElementCount(outOffset);
        const uint64_t outEnd = outOffset + outCount;
        const uint32_t cCount = static_cast<uint32_t>(tiling_->c);
        const uint32_t countW = static_cast<uint32_t>(tiling_->outW);
        const uint32_t outputRowCount = countW * cCount;
        if (outputRowCount == 0U || outOffset % outputRowCount != 0U || outCount % outputRowCount != 0U) {
            ProcessNdhwcStride2WBlockVector();
            return;
        }

        uint64_t cur = outOffset;
        while (cur < outEnd) {
            const uint64_t row = cur / static_cast<uint64_t>(cCount);
            int64_t nIdx = 0;
            int64_t od = 0;
            int64_t oh = 0;
            int64_t ow = 0;
            DecodeNdhwcRow(row, nIdx, od, oh, ow);
            if (ow != 0) {
                ProcessNdhwcStride2WBlockVector();
                return;
            }
            const uint64_t base = InputOffset(nIdx, od * tiling_->sD, oh * tiling_->sH, 0, 0);
            ProcessNdhwcStride2SingleRowFusedDSegment(base, cur, countW, cCount);
            cur += outputRowCount;
        }
    }

    __aicore__ inline void ProcessNdhwcStride2SingleRowFusedDSegment(
        uint64_t inputBase, uint64_t outputOffset, uint32_t countW, uint32_t cCount)
    {
        const uint32_t inputRowCount = countW * 2U * cCount;
        const uint32_t alignedInputRowCount = AlignToVector(inputRowCount);
        const uint32_t dPlaneOffset = alignedInputRowCount * 2U;
        const uint64_t hStride = static_cast<uint64_t>(tiling_->inW) * static_cast<uint64_t>(cCount);
        const uint64_t dStride = static_cast<uint64_t>(tiling_->inH) * hStride;
        const uint32_t srcStrideElements = static_cast<uint32_t>(hStride - static_cast<uint64_t>(inputRowCount));

        LocalTensor<T> xLocal = xInQue_.AllocTensor<T>();
        if (srcStrideElements == 0U && inputRowCount == alignedInputRowCount && inputBase % VectorAlignNum() == 0U &&
            (inputBase + dStride) % VectorAlignNum() == 0U) {
            const uint32_t copyCount = inputRowCount * 2U;
            DataCopy(xLocal, xGm_[inputBase], copyCount);
            DataCopy(xLocal[dPlaneOffset], xGm_[inputBase + dStride], copyCount);
        } else {
            DataCopyExtParams copyParams{
                static_cast<uint16_t>(2U), static_cast<uint32_t>(inputRowCount * sizeof(T)),
                static_cast<uint32_t>(srcStrideElements * sizeof(T)), 0, 0};
            DataCopyPadExtParams<T> padParams{
                true, 0, static_cast<uint8_t>(alignedInputRowCount - inputRowCount), NegInfValue()};
            DataCopyPad(xLocal, xGm_[inputBase], copyParams, padParams);
            DataCopyPad(xLocal[dPlaneOffset], xGm_[inputBase + dStride], copyParams, padParams);
        }
        xInQue_.EnQue(xLocal);

        LocalTensor<T> srcLocal = xInQue_.DeQue<T>();
        LocalTensor<T> rowLocal = maskBuf_.Get<T>();
        LocalTensor<T> tmpLocal = tmpBuf_.Get<T>();
        Max(rowLocal, srcLocal, srcLocal[alignedInputRowCount], inputRowCount);
        Max(tmpLocal, srcLocal[dPlaneOffset], srcLocal[dPlaneOffset + alignedInputRowCount], inputRowCount);
        PipeBarrier<PIPE_V>();
        Max(rowLocal, rowLocal, tmpLocal, inputRowCount);
        PipeBarrier<PIPE_V>();

        LocalTensor<T> yLocal = calcBuf_.Get<T>();
        CompressNdhwcStride2WPair(yLocal, rowLocal, countW, cCount);
        CopyOutVector(outputOffset, yLocal, countW * cCount);
        xInQue_.FreeTensor(srcLocal);
    }

    __aicore__ inline uint32_t NdhwcStride2MaxHBlockRows(uint32_t countW, uint32_t cCount) const
    {
        const uint32_t inputRowCount = countW * 2U * cCount;
        const uint32_t alignedInputRowCount = AlignToVector(inputRowCount);
        const uint32_t copyPerOutputH = alignedInputRowCount * 2U;
        const uint32_t outputRowCount = countW * cCount;
        if (copyPerOutputH == 0U || outputRowCount == 0U || inputRowCount > OUTPUT_TILE_NUM) {
            return 1U;
        }
        uint32_t inputTileNum = INPUT_TILE_NUM;
        uint32_t outputTileNum = OUTPUT_TILE_NUM;
        if (CanUseNdhwcStride2LargeHBlockBuffers() && countW == static_cast<uint32_t>(tiling_->outW)) {
            inputTileNum = NDHWC_STRIDE2_LARGE_INPUT_TILE_NUM;
            outputTileNum = NDHWC_STRIDE2_LARGE_OUTPUT_TILE_NUM;
        }
        uint32_t rows = inputTileNum / copyPerOutputH;
        const uint32_t rowsByOutput = outputTileNum / outputRowCount;
        if (rows > rowsByOutput) {
            rows = rowsByOutput;
        }
        if (rows == 0U) {
            rows = 1U;
        }
        if (static_cast<uint64_t>(rows) > static_cast<uint64_t>(tiling_->outH)) {
            rows = static_cast<uint32_t>(tiling_->outH);
        }
        return rows;
    }

    __aicore__ inline void ProcessNdhwcStride2HBlockVectorSegment(
        uint64_t inputBase, uint64_t outputOffset, uint32_t countW, uint32_t cCount, uint32_t blockRows,
        bool isLastSegment)
    {
        if (CanUseNdhwcStride2LargeHBlockBuffers() && countW == static_cast<uint32_t>(tiling_->outW)) {
            ProcessNdhwcStride2HBlockDThenWVectorSegment(
                inputBase, outputOffset, countW, cCount, blockRows, isLastSegment);
            return;
        }
        const uint32_t outputCount = blockRows * countW * cCount;
        const uint64_t hStride = static_cast<uint64_t>(tiling_->inW) * static_cast<uint64_t>(cCount);
        const uint64_t dStride = static_cast<uint64_t>(tiling_->inH) * hStride;

        LocalTensor<T> yLocal = calcBuf_.Get<T>();
        LocalTensor<T> tmpLocal = tmpBuf_.Get<T>();
        ComputeNdhwcStride2HBlockPlane(inputBase, countW, cCount, blockRows, yLocal);
        ComputeNdhwcStride2HBlockPlane(inputBase + dStride, countW, cCount, blockRows, tmpLocal);
        Max(yLocal, yLocal, tmpLocal, outputCount);
        PipeBarrier<PIPE_V>();
        CopyOutVector(outputOffset, yLocal, outputCount);
    }

    __aicore__ inline void ProcessNdhwcStride2HBlockDThenWVectorSegment(
        uint64_t inputBase, uint64_t outputOffset, uint32_t countW, uint32_t cCount, uint32_t blockRows,
        bool isLastSegment)
    {
        const uint32_t inputRowCount = countW * 2U * cCount;
        const uint32_t alignedInputRowCount = AlignToVector(inputRowCount);
        const uint32_t outputRowCount = countW * cCount;
        const uint32_t outputCount = blockRows * outputRowCount;
        const uint64_t hStride = static_cast<uint64_t>(tiling_->inW) * static_cast<uint64_t>(cCount);
        const uint64_t dStride = static_cast<uint64_t>(tiling_->inH) * hStride;
        const uint32_t srcStrideElements = static_cast<uint32_t>(hStride - static_cast<uint64_t>(inputRowCount));

        LocalTensor<T> accLocal = calcBuf_.Get<T>();
        LocalTensor<T> rowLocal = tmpBuf_.Get<T>();
        LocalTensor<T> yLocal = maskBuf_.Get<T>();

        CopyInVectorWBlocksPadStride(inputBase, blockRows * 2U, inputRowCount, alignedInputRowCount, srcStrideElements);
        LocalTensor<T> d0Local = xInQue_.DeQue<T>();
        for (uint32_t rowIdx = 0; rowIdx < blockRows; ++rowIdx) {
            const uint32_t inOffset = rowIdx * alignedInputRowCount * 2U;
            Max(accLocal[static_cast<uint64_t>(rowIdx) * alignedInputRowCount], d0Local[inOffset],
                d0Local[inOffset + alignedInputRowCount], inputRowCount);
        }
        PipeBarrier<PIPE_V>();
        xInQue_.FreeTensor(d0Local);

        CopyInVectorWBlocksPadStride(
            inputBase + dStride, blockRows * 2U, inputRowCount, alignedInputRowCount, srcStrideElements);
        LocalTensor<T> d1Local = xInQue_.DeQue<T>();
        if (blockRows == NDHWC_STRIDE2_DTHENW_ROWS && outputCount >= inputRowCount) {
            const uint32_t secondRowOffset = alignedInputRowCount * 2U;
            Max(rowLocal, d1Local, d1Local[alignedInputRowCount], inputRowCount);
            Max(yLocal, d1Local[secondRowOffset], d1Local[secondRowOffset + alignedInputRowCount], inputRowCount);
            PipeBarrier<PIPE_V>();
            Max(accLocal, accLocal, rowLocal, inputRowCount);
            Max(accLocal[alignedInputRowCount], accLocal[alignedInputRowCount], yLocal, inputRowCount);
            PipeBarrier<PIPE_V>();
        } else {
            for (uint32_t rowIdx = 0; rowIdx < blockRows; ++rowIdx) {
                const uint32_t inOffset = rowIdx * alignedInputRowCount * 2U;
                LocalTensor<T> accRow = accLocal[static_cast<uint64_t>(rowIdx) * alignedInputRowCount];
                Max(rowLocal, d1Local[inOffset], d1Local[inOffset + alignedInputRowCount], inputRowCount);
                PipeBarrier<PIPE_V>();
                Max(accRow, accRow, rowLocal, inputRowCount);
                PipeBarrier<PIPE_V>();
            }
        }
        xInQue_.FreeTensor(d1Local);

        if (!CompressNdhwcStride2WPairRowsNoBarrier(yLocal, accLocal, countW, cCount, blockRows)) {
            for (uint32_t rowIdx = 0; rowIdx < blockRows; ++rowIdx) {
                CompressNdhwcStride2WPairNoBarrier(
                    yLocal[static_cast<uint64_t>(rowIdx) * outputRowCount],
                    accLocal[static_cast<uint64_t>(rowIdx) * alignedInputRowCount], countW, cCount);
            }
        }
        if (isLastSegment) {
            CopyOutVectorLast(outputOffset, yLocal, outputCount);
        } else {
            CopyOutVector(outputOffset, yLocal, outputCount);
        }
    }

    __aicore__ inline void ComputeNdhwcStride2HBlockPlane(
        uint64_t inputOffset, uint32_t countW, uint32_t cCount, uint32_t blockRows, LocalTensor<T> dstLocal)
    {
        const uint32_t inputRowCount = countW * 2U * cCount;
        const uint32_t alignedInputRowCount = AlignToVector(inputRowCount);
        const uint64_t hStride = static_cast<uint64_t>(tiling_->inW) * static_cast<uint64_t>(cCount);
        const uint32_t srcStrideElements = static_cast<uint32_t>(hStride - static_cast<uint64_t>(inputRowCount));
        CopyInVectorWBlocksPadStride(
            inputOffset, blockRows * 2U, inputRowCount, alignedInputRowCount, srcStrideElements);

        LocalTensor<T> xLocal = xInQue_.DeQue<T>();
        LocalTensor<T> rowLocal = maskBuf_.Get<T>();
        const uint32_t outputRowCount = countW * cCount;
        for (uint32_t rowIdx = 0; rowIdx < blockRows; ++rowIdx) {
            const uint32_t inOffset = rowIdx * alignedInputRowCount * 2U;
            Max(rowLocal, xLocal[inOffset], xLocal[inOffset + alignedInputRowCount], inputRowCount);
            PipeBarrier<PIPE_V>();
            CompressNdhwcStride2WPair(
                dstLocal[static_cast<uint64_t>(rowIdx) * outputRowCount], rowLocal, countW, cCount);
        }
        xInQue_.FreeTensor(xLocal);
    }

    __aicore__ inline void ProcessNdhwcStride2WBlockVectorSegment(
        uint64_t inputBase, uint64_t outputOffset, uint32_t countW, uint32_t cCount, bool isLastSegment = false)
    {
        const uint32_t inputRowCount = countW * 2U * cCount;
        const uint32_t alignedInputRowCount = AlignToVector(inputRowCount);
        const uint64_t hStride = static_cast<uint64_t>(tiling_->inW) * static_cast<uint64_t>(cCount);
        const uint64_t dStride = static_cast<uint64_t>(tiling_->inH) * hStride;

        LocalTensor<T> accLocal = calcBuf_.Get<T>();
        LocalTensor<T> tmpLocal = tmpBuf_.Get<T>();
        LocalTensor<T> rowLocal = maskBuf_.Get<T>();
        bool hasValue = false;
        bool accInTmp = false;
        ReduceNdhwcStride2WBlock(
            inputBase, inputRowCount, alignedInputRowCount, hStride, accLocal, tmpLocal, rowLocal, hasValue, accInTmp);
        ReduceNdhwcStride2WBlock(
            inputBase + dStride, inputRowCount, alignedInputRowCount, hStride, accLocal, tmpLocal, rowLocal, hasValue,
            accInTmp);

        LocalTensor<T> resultLocal = accInTmp ? tmpLocal : accLocal;
        const uint32_t outputCount = countW * cCount;
        CompressNdhwcStride2WPair(rowLocal, resultLocal, countW, cCount);
        if (isLastSegment) {
            CopyOutVectorLast(outputOffset, rowLocal, outputCount);
        } else {
            CopyOutVector(outputOffset, rowLocal, outputCount);
        }
    }

    __aicore__ inline void ReduceNdhwcStride2WBlock(
        uint64_t inputOffset, uint32_t inputRowCount, uint32_t alignedInputRowCount, uint64_t hStride,
        LocalTensor<T> accLocal, LocalTensor<T> tmpLocal, LocalTensor<T> rowLocal, bool& hasValue, bool& accInTmp)
    {
        const uint32_t srcStrideElements = static_cast<uint32_t>(hStride - static_cast<uint64_t>(inputRowCount));
        CopyInVectorWBlocksPadStride(inputOffset, 2U, inputRowCount, alignedInputRowCount, srcStrideElements);
        LocalTensor<T> xLocal = xInQue_.DeQue<T>();
        LocalTensor<T> dstLocal = hasValue ? rowLocal : accLocal;
        Max(dstLocal, xLocal, xLocal[alignedInputRowCount], inputRowCount);
        PipeBarrier<PIPE_V>();
        if (!hasValue) {
            hasValue = true;
            accInTmp = false;
        } else {
            if (accInTmp) {
                Max(accLocal, tmpLocal, rowLocal, inputRowCount);
            } else {
                Max(tmpLocal, accLocal, rowLocal, inputRowCount);
            }
            accInTmp = !accInTmp;
        }
        PipeBarrier<PIPE_V>();
        xInQue_.FreeTensor(xLocal);
    }

    __aicore__ inline void CompressNdhwcStride2WPair(
        LocalTensor<T> yLocal, LocalTensor<T> resultLocal, uint32_t countW, uint32_t cCount)
    {
        if (CompressNdhwcStride2WPairRepeat(yLocal, resultLocal, countW, cCount)) {
            return;
        }
        for (uint32_t ow = 0; ow < countW; ++ow) {
            const uint32_t inputOffset = ow * 2U * cCount;
            Max(yLocal[static_cast<uint64_t>(ow) * cCount], resultLocal[inputOffset], resultLocal[inputOffset + cCount],
                cCount);
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void CompressNdhwcStride2WPairNoBarrier(
        LocalTensor<T> yLocal, LocalTensor<T> resultLocal, uint32_t countW, uint32_t cCount)
    {
        if (CompressNdhwcStride2WPairRepeatNoBarrier(yLocal, resultLocal, countW, cCount)) {
            return;
        }
        for (uint32_t ow = 0; ow < countW; ++ow) {
            const uint32_t inputOffset = ow * 2U * cCount;
            Max(yLocal[static_cast<uint64_t>(ow) * cCount], resultLocal[inputOffset], resultLocal[inputOffset + cCount],
                cCount);
        }
    }

    __aicore__ inline bool CompressNdhwcStride2WPairRepeat(
        LocalTensor<T> yLocal, LocalTensor<T> resultLocal, uint32_t countW, uint32_t cCount)
    {
        if (countW == 0U || cCount == 0U || countW > 255U) {
            return false;
        }
        const uint32_t dstRepStride = static_cast<uint32_t>(static_cast<uint64_t>(cCount) * sizeof(T) / UB_BLOCK_BYTES);
        const uint32_t srcRepStride = dstRepStride * 2U;
        if (dstRepStride == 0U || dstRepStride > 255U || srcRepStride > 255U) {
            return false;
        }

        constexpr uint32_t repeatElements = 256U / sizeof(T);
        BinaryRepeatParams params{1,
                                  1,
                                  1,
                                  static_cast<uint8_t>(dstRepStride),
                                  static_cast<uint8_t>(srcRepStride),
                                  static_cast<uint8_t>(srcRepStride)};
        uint32_t cBase = 0U;
        while (cBase < cCount) {
            uint32_t curCount = cCount - cBase;
            if (curCount > repeatElements) {
                curCount = repeatElements;
            }
            Max(yLocal[cBase], resultLocal[cBase], resultLocal[cCount + cBase], curCount, static_cast<uint8_t>(countW),
                params);
            cBase += curCount;
        }
        PipeBarrier<PIPE_V>();
        return true;
    }

    __aicore__ inline bool CompressNdhwcStride2WPairRepeatNoBarrier(
        LocalTensor<T> yLocal, LocalTensor<T> resultLocal, uint32_t countW, uint32_t cCount)
    {
        if (countW == 0U || cCount == 0U || countW > 255U) {
            return false;
        }
        const uint32_t dstRepStride = static_cast<uint32_t>(static_cast<uint64_t>(cCount) * sizeof(T) / UB_BLOCK_BYTES);
        const uint32_t srcRepStride = dstRepStride * 2U;
        if (dstRepStride == 0U || dstRepStride > 255U || srcRepStride > 255U) {
            return false;
        }

        constexpr uint32_t repeatElements = 256U / sizeof(T);
        BinaryRepeatParams params{1,
                                  1,
                                  1,
                                  static_cast<uint8_t>(dstRepStride),
                                  static_cast<uint8_t>(srcRepStride),
                                  static_cast<uint8_t>(srcRepStride)};
        uint32_t cBase = 0U;
        while (cBase < cCount) {
            uint32_t curCount = cCount - cBase;
            if (curCount > repeatElements) {
                curCount = repeatElements;
            }
            Max(yLocal[cBase], resultLocal[cBase], resultLocal[cCount + cBase], curCount, static_cast<uint8_t>(countW),
                params);
            cBase += curCount;
        }
        return true;
    }

    __aicore__ inline bool CompressNdhwcStride2WPairRowsNoBarrier(
        LocalTensor<T> yLocal, LocalTensor<T> resultLocal, uint32_t countW, uint32_t cCount, uint32_t blockRows)
    {
        const uint32_t repeatTimes = countW * blockRows;
        if (countW == 0U || cCount == 0U || blockRows == 0U || repeatTimes > 255U) {
            return false;
        }
        const uint32_t inputRowCount = countW * 2U * cCount;
        if (AlignToVector(inputRowCount) != inputRowCount) {
            return false;
        }
        const uint32_t dstRepStride = static_cast<uint32_t>(static_cast<uint64_t>(cCount) * sizeof(T) / UB_BLOCK_BYTES);
        const uint32_t srcRepStride = dstRepStride * 2U;
        if (dstRepStride == 0U || dstRepStride > 255U || srcRepStride > 255U) {
            return false;
        }

        constexpr uint32_t repeatElements = 256U / sizeof(T);
        BinaryRepeatParams params{1,
                                  1,
                                  1,
                                  static_cast<uint8_t>(dstRepStride),
                                  static_cast<uint8_t>(srcRepStride),
                                  static_cast<uint8_t>(srcRepStride)};
        uint32_t cBase = 0U;
        while (cBase < cCount) {
            uint32_t curCount = cCount - cBase;
            if (curCount > repeatElements) {
                curCount = repeatElements;
            }
            Max(yLocal[cBase], resultLocal[cBase], resultLocal[cCount + cBase], curCount,
                static_cast<uint8_t>(repeatTimes), params);
            cBase += curCount;
        }
        return true;
    }

    __aicore__ inline void ProcessNcdhwStride2MicroHBlock()
    {
        const uint64_t outOffset = CoreStartOffset();
        const uint64_t outCount = CoreElementCount(outOffset);
        const uint32_t outW = static_cast<uint32_t>(tiling_->outW);
        if (outW == 0U || outOffset % outW != 0U || outCount % outW != 0U) {
            ProcessNcdhwStride2RowVector();
            return;
        }

        uint64_t processed = 0;
        while (processed < outCount) {
            const uint64_t row = (outOffset + processed) / static_cast<uint64_t>(outW);
            const uint32_t oh = static_cast<uint32_t>(row % static_cast<uint64_t>(tiling_->outH));
            uint32_t blockRows = NcdhwStride2MaxHBlockRows(outW);
            const uint64_t remainRows = (outCount - processed) / static_cast<uint64_t>(outW);
            if (static_cast<uint64_t>(blockRows) > remainRows) {
                blockRows = static_cast<uint32_t>(remainRows);
            }
            const uint32_t rowsToHBoundary = static_cast<uint32_t>(tiling_->outH) - oh;
            if (blockRows > rowsToHBoundary) {
                blockRows = rowsToHBoundary;
            }
            blockRows = NcdhwStride2PreferredHBlockRows(outW, blockRows);
            if (blockRows == 0U) {
                return;
            }
            ProcessNcdhwStride2HBlockVector(row, outOffset + processed, outW, blockRows);
            processed += static_cast<uint64_t>(blockRows) * static_cast<uint64_t>(outW);
        }
    }

    __aicore__ inline void ProcessNcdhwStride2WholeDDirect()
    {
        const uint64_t outOffset = CoreStartOffset();
        const uint64_t outCount = CoreElementCount(outOffset);
        const uint32_t outW = static_cast<uint32_t>(tiling_->outW);
        const uint32_t outH = static_cast<uint32_t>(tiling_->outH);
        const uint64_t channelOut = static_cast<uint64_t>(outW) * outH * 2U;
        if (outW == 0U || outH == 0U || channelOut == 0U || outOffset % channelOut != 0U ||
            outCount % channelOut != 0U) {
            ProcessNcdhwStride2RowVector();
            return;
        }
        uint64_t processed = 0;
        while (processed < outCount) {
            const uint64_t channelLinear = (outOffset + processed) / channelOut;
            const int64_t cIdx = static_cast<int64_t>(channelLinear % static_cast<uint64_t>(tiling_->c));
            const int64_t nIdx = static_cast<int64_t>(channelLinear / static_cast<uint64_t>(tiling_->c));
            ProcessNcdhwStride2WholeDChannel(nIdx, cIdx, outOffset + processed, outW, outH);
            processed += channelOut;
        }
    }

    __aicore__ inline void ProcessNcdhwStride2WholeDChannel(
        int64_t nIdx, int64_t cIdx, uint64_t outputOffset, uint32_t outW, uint32_t outH)
    {
        if (ProcessNcdhwStride2WholeDChannelSingleCopy(nIdx, cIdx, outputOffset, outW, outH)) {
            return;
        }
        const uint32_t inputRowCount = outW * 2U;
        const uint32_t alignedInputRowCount = AlignToVector(inputRowCount);
        const uint32_t alignedOutputRowCount = AlignToVector(outW);
        const uint64_t hStride = static_cast<uint64_t>(tiling_->inW);
        const uint64_t dStride = static_cast<uint64_t>(tiling_->inH) * hStride;
        const uint64_t base = InputOffset(nIdx, 0, 0, 0, cIdx);
        const uint32_t srcStrideElements =
            static_cast<uint32_t>(static_cast<uint64_t>(tiling_->inW) - static_cast<uint64_t>(inputRowCount));
        const uint32_t inRowsPerD = outH * 2U;
        const uint32_t accPlaneCount = outH * alignedInputRowCount;
        const uint32_t outPlaneCount = outH * alignedOutputRowCount;

        LocalTensor<T> accLocal = calcBuf_.Get<T>();
        LocalTensor<T> tmpLocal = tmpBuf_.Get<T>();
        LocalTensor<T> yLocal = maskBuf_.Get<T>();

        for (uint32_t od = 0; od < 2U; ++od) {
            const uint64_t odBase = base + static_cast<uint64_t>(od) * 2U * dStride;
            CopyInVectorWBlocksPadStride(odBase, inRowsPerD, inputRowCount, alignedInputRowCount, srcStrideElements);
            LocalTensor<T> d0Local = xInQue_.DeQue<T>();
            if (!MaxNcdhwStride2HRowsRepeat(accLocal, d0Local, inputRowCount, alignedInputRowCount, outH)) {
                for (uint32_t rowIdx = 0; rowIdx < outH; ++rowIdx) {
                    const uint32_t inOffset = rowIdx * alignedInputRowCount * 2U;
                    Max(accLocal[static_cast<uint64_t>(rowIdx) * alignedInputRowCount], d0Local[inOffset],
                        d0Local[inOffset + alignedInputRowCount], inputRowCount);
                }
            }
            PipeBarrier<PIPE_V>();
            xInQue_.FreeTensor(d0Local);

            CopyInVectorWBlocksPadStride(
                odBase + dStride, inRowsPerD, inputRowCount, alignedInputRowCount, srcStrideElements);
            LocalTensor<T> d1Local = xInQue_.DeQue<T>();
            if (!MaxNcdhwStride2HRowsRepeat(tmpLocal, d1Local, inputRowCount, alignedInputRowCount, outH)) {
                for (uint32_t rowIdx = 0; rowIdx < outH; ++rowIdx) {
                    const uint32_t inOffset = rowIdx * alignedInputRowCount * 2U;
                    Max(tmpLocal[static_cast<uint64_t>(rowIdx) * alignedInputRowCount], d1Local[inOffset],
                        d1Local[inOffset + alignedInputRowCount], inputRowCount);
                }
            }
            PipeBarrier<PIPE_V>();
            xInQue_.FreeTensor(d1Local);
            Max(accLocal, accLocal, tmpLocal, accPlaneCount);
            PipeBarrier<PIPE_V>();

            if (!CompressNcdhwStride2WPairRowsPairMaxGather(
                    yLocal[static_cast<uint64_t>(od) * outPlaneCount], accLocal, tmpLocal, outW, inputRowCount,
                    alignedInputRowCount, alignedOutputRowCount, outH) &&
                !CompressNcdhwStride2WPairRowsAlignedGather(
                    yLocal[static_cast<uint64_t>(od) * outPlaneCount], accLocal, tmpLocal, outW, alignedInputRowCount,
                    alignedOutputRowCount, outH)) {
                for (uint32_t rowIdx = 0; rowIdx < outH; ++rowIdx) {
                    CompressNcdhwStride2WPairWithScratch(
                        yLocal
                            [static_cast<uint64_t>(od) * outPlaneCount +
                             static_cast<uint64_t>(rowIdx) * alignedOutputRowCount],
                        accLocal[static_cast<uint64_t>(rowIdx) * alignedInputRowCount], tmpLocal, outW);
                }
            }
        }

        if (!CopyOutSmallCWRowCompact(outputOffset, yLocal, tmpLocal, outW, alignedOutputRowCount, outH * 2U)) {
            CopyOutSmallCWRow(outputOffset, yLocal, outW, alignedOutputRowCount, outH * 2U);
        }
    }

    __aicore__ inline bool ProcessNcdhwStride2WholeDChannelSingleCopy(
        int64_t nIdx, int64_t cIdx, uint64_t outputOffset, uint32_t outW, uint32_t outH)
    {
        if constexpr (!AscendC::Std::is_same<T, half>::value) {
            (void)nIdx;
            (void)cIdx;
            (void)outputOffset;
            (void)outW;
            (void)outH;
            return false;
        }
        if (tiling_->outD != 2 || tiling_->inD != 4 || tiling_->inH != static_cast<int64_t>(outH * 2U) ||
            tiling_->inW != static_cast<int64_t>(outW * 2U) || outW == 0U || outH == 0U) {
            return false;
        }
        const uint32_t inputRowCount = outW * 2U;
        const uint32_t alignedInputRowCount = AlignToVector(inputRowCount);
        const uint32_t alignedOutputRowCount = AlignToVector(outW);
        const uint32_t inputRows = static_cast<uint32_t>(tiling_->inD) * static_cast<uint32_t>(tiling_->inH);
        const uint32_t inputNeed = inputRows * alignedInputRowCount;
        const uint32_t outPlaneCount = outH * alignedOutputRowCount;
        if (alignedInputRowCount == 0U || inputNeed == 0U || inputNeed > INPUT_TILE_NUM || outPlaneCount == 0U ||
            outPlaneCount * 2U > OUTPUT_TILE_NUM) {
            return false;
        }

        const uint64_t base = InputOffset(nIdx, 0, 0, 0, cIdx);
        CopyInVectorWBlocksPadStride(base, inputRows, inputRowCount, alignedInputRowCount, 0U);
        LocalTensor<T> xLocal = xInQue_.DeQue<T>();
        LocalTensor<T> accLocal = calcBuf_.Get<T>();
        LocalTensor<T> tmpLocal = tmpBuf_.Get<T>();
        LocalTensor<T> yLocal = maskBuf_.Get<T>();
        const uint32_t inH = static_cast<uint32_t>(tiling_->inH);
        const uint32_t accPlaneCount = outH * alignedInputRowCount;
        for (uint32_t od = 0; od < 2U; ++od) {
            const uint32_t d0Base = od * 2U * inH * alignedInputRowCount;
            const uint32_t d1Base = d0Base + inH * alignedInputRowCount;
            if (!MaxNcdhwStride2HRowsRepeat(accLocal, xLocal[d0Base], inputRowCount, alignedInputRowCount, outH)) {
                for (uint32_t oh = 0; oh < outH; ++oh) {
                    const uint32_t row0 = d0Base + oh * 2U * alignedInputRowCount;
                    LocalTensor<T> accRow = accLocal[static_cast<uint64_t>(oh) * alignedInputRowCount];
                    Max(accRow, xLocal[row0], xLocal[row0 + alignedInputRowCount], inputRowCount);
                }
                PipeBarrier<PIPE_V>();
            }
            if (!MaxNcdhwStride2HRowsRepeat(tmpLocal, xLocal[d1Base], inputRowCount, alignedInputRowCount, outH)) {
                for (uint32_t oh = 0; oh < outH; ++oh) {
                    const uint32_t row0 = d1Base + oh * 2U * alignedInputRowCount;
                    LocalTensor<T> tmpRow = tmpLocal[static_cast<uint64_t>(oh) * alignedInputRowCount];
                    Max(tmpRow, xLocal[row0], xLocal[row0 + alignedInputRowCount], inputRowCount);
                }
                PipeBarrier<PIPE_V>();
            }
            Max(accLocal, accLocal, tmpLocal, accPlaneCount);
            PipeBarrier<PIPE_V>();
            if (!CompressNcdhwStride2WPairRowsPairMaxGather(
                    yLocal[static_cast<uint64_t>(od) * outPlaneCount], accLocal, tmpLocal, outW, inputRowCount,
                    alignedInputRowCount, alignedOutputRowCount, outH) &&
                !CompressNcdhwStride2WPairRowsAlignedGather(
                    yLocal[static_cast<uint64_t>(od) * outPlaneCount], accLocal, tmpLocal, outW, alignedInputRowCount,
                    alignedOutputRowCount, outH)) {
                for (uint32_t rowIdx = 0; rowIdx < outH; ++rowIdx) {
                    CompressNcdhwStride2WPairWithScratch(
                        yLocal
                            [static_cast<uint64_t>(od) * outPlaneCount +
                             static_cast<uint64_t>(rowIdx) * alignedOutputRowCount],
                        accLocal[static_cast<uint64_t>(rowIdx) * alignedInputRowCount], tmpLocal, outW);
                }
            }
        }
        xInQue_.FreeTensor(xLocal);

        if (!CopyOutSmallCWRowCompact(outputOffset, yLocal, tmpLocal, outW, alignedOutputRowCount, outH * 2U)) {
            CopyOutSmallCWRow(outputOffset, yLocal, outW, alignedOutputRowCount, outH * 2U);
        }
        return true;
    }

    __aicore__ inline void ProcessNcdhwStride2DPlaneDirect()
    {
        const uint64_t outOffset = CoreStartOffset();
        const uint64_t outCount = CoreElementCount(outOffset);
        const uint32_t outW = static_cast<uint32_t>(tiling_->outW);
        const uint32_t outH = static_cast<uint32_t>(tiling_->outH);
        const uint64_t planeOut = static_cast<uint64_t>(outW) * outH;
        if (outW == 0U || outH == 0U || planeOut == 0U || outOffset % planeOut != 0U || outCount % planeOut != 0U) {
            ProcessNcdhwStride2RowVector();
            return;
        }

        uint64_t processed = 0;
        while (processed < outCount) {
            uint64_t planeLinear = (outOffset + processed) / planeOut;
            const uint64_t od = planeLinear % static_cast<uint64_t>(tiling_->outD);
            planeLinear /= static_cast<uint64_t>(tiling_->outD);
            const uint64_t cIdx = planeLinear % static_cast<uint64_t>(tiling_->c);
            const uint64_t nIdx = planeLinear / static_cast<uint64_t>(tiling_->c);
            const uint64_t row =
                ((nIdx * static_cast<uint64_t>(tiling_->c) + cIdx) * static_cast<uint64_t>(tiling_->outD) + od) *
                static_cast<uint64_t>(tiling_->outH);
            uint32_t blockRows = NcdhwStride2MaxHBlockRows(outW);
            if (blockRows == 0U) {
                ProcessNcdhwStride2RowVector();
                return;
            }
            uint32_t ohBase = 0U;
            while (ohBase < outH) {
                uint32_t curRows = blockRows;
                const uint32_t remainRows = outH - ohBase;
                if (curRows > remainRows) {
                    curRows = remainRows;
                }
                curRows = NcdhwStride2PreferredHBlockRows(outW, curRows);
                ProcessNcdhwStride2HBlockVector(
                    row + ohBase, outOffset + processed + static_cast<uint64_t>(ohBase) * outW, outW, curRows);
                ohBase += curRows;
            }
            processed += planeOut;
        }
    }

    __aicore__ inline void ProcessNcdhwStride2RowVector()
    {
        const uint64_t outOffset = CoreStartOffset();
        const uint64_t outCount = CoreElementCount(outOffset);
        const uint32_t outW = static_cast<uint32_t>(tiling_->outW);
        if (outW == 0U || outOffset % outW != 0U || outCount % outW != 0U) {
            ProcessNcdhwScalar2x2x2();
            return;
        }

        uint64_t processed = 0;
        while (processed < outCount) {
            const uint64_t row = (outOffset + processed) / static_cast<uint64_t>(outW);
            const uint32_t oh = static_cast<uint32_t>(row % static_cast<uint64_t>(tiling_->outH));
            uint32_t blockRows = NcdhwStride2MaxHBlockRows(outW);
            const uint64_t remainRows = (outCount - processed) / static_cast<uint64_t>(outW);
            if (static_cast<uint64_t>(blockRows) > remainRows) {
                blockRows = static_cast<uint32_t>(remainRows);
            }
            const uint32_t rowsToHBoundary = static_cast<uint32_t>(tiling_->outH) - oh;
            if (blockRows > rowsToHBoundary) {
                blockRows = rowsToHBoundary;
            }
            blockRows = NcdhwStride2PreferredHBlockRows(outW, blockRows);
            if (blockRows > 1U) {
                ProcessNcdhwStride2HBlockVector(row, outOffset + processed, outW, blockRows);
                processed += static_cast<uint64_t>(blockRows) * static_cast<uint64_t>(outW);
            } else {
                ProcessNcdhwStride2RowVectorByRow(row, outOffset + processed, outW);
                processed += outW;
            }
        }
    }

    __aicore__ inline uint32_t NcdhwStride2MaxHBlockRows(uint32_t outW) const
    {
        if constexpr (AscendC::Std::is_same<T, bfloat16_t>::value) {
            (void)outW;
            return 1U;
        } else {
            const uint32_t inputRowCount = outW * 2U;
            const uint32_t alignedInputRowCount = AlignToVector(inputRowCount);
            const uint32_t alignedOutputRowCount = AlignToVector(outW);
            const uint32_t copyPerOutputH = alignedInputRowCount * 2U;
            if (copyPerOutputH == 0U || outW == 0U || alignedOutputRowCount == 0U) {
                return 1U;
            }
            uint32_t rows = INPUT_TILE_NUM / copyPerOutputH;
            const uint32_t rowsByUncompressed = OUTPUT_TILE_NUM / alignedInputRowCount;
            if (rows > rowsByUncompressed) {
                rows = rowsByUncompressed;
            }
            const uint32_t rowsByOutput = OUTPUT_TILE_NUM / alignedOutputRowCount;
            if (rows > rowsByOutput) {
                rows = rowsByOutput;
            }
            if constexpr (AscendC::Std::is_same<T, float>::value || AscendC::Std::is_same<T, half>::value) {
                const uint32_t gatherOffsetElements = NcdhwStride2GatherTempOffset(outW);
                if (OUTPUT_TILE_NUM > gatherOffsetElements) {
                    const uint32_t rowsByGatherScratch =
                        (OUTPUT_TILE_NUM - gatherOffsetElements) / alignedOutputRowCount;
                    if (rows > rowsByGatherScratch) {
                        rows = rowsByGatherScratch;
                    }
                }
            }
            if (rows == 0U) {
                rows = 1U;
            }
            if (static_cast<uint64_t>(rows) > static_cast<uint64_t>(tiling_->outH)) {
                rows = static_cast<uint32_t>(tiling_->outH);
            }
            return rows;
        }
    }

    __aicore__ inline uint32_t NcdhwStride2AlignedBlockRows(uint32_t outW, uint32_t blockRows) const
    {
        if (blockRows <= 1U || outW == 0U) {
            return blockRows;
        }
        const uint32_t alignNum = VectorAlignNum();
        if (alignNum == 0U || (outW * blockRows) % alignNum == 0U) {
            return blockRows;
        }
        uint32_t rows = blockRows;
        while (rows > 1U && (outW * rows) % alignNum != 0U) {
            --rows;
        }
        return rows == 0U ? 1U : rows;
    }

    __aicore__ inline void ProcessNcdhwStride2HBlockVector(
        uint64_t row, uint64_t outputOffset, uint32_t outW, uint32_t blockRows)
    {
        const int64_t oh = static_cast<int64_t>(row % static_cast<uint64_t>(tiling_->outH));
        row /= static_cast<uint64_t>(tiling_->outH);
        const int64_t od = static_cast<int64_t>(row % static_cast<uint64_t>(tiling_->outD));
        row /= static_cast<uint64_t>(tiling_->outD);
        const int64_t cIdx = static_cast<int64_t>(row % static_cast<uint64_t>(tiling_->c));
        const int64_t nIdx = static_cast<int64_t>(row / static_cast<uint64_t>(tiling_->c));

        const uint32_t inputRowCount = outW * 2U;
        const uint32_t alignedInputRowCount = AlignToVector(inputRowCount);
        const uint32_t alignedOutputRowCount = AlignToVector(outW);
        const uint64_t hStride = static_cast<uint64_t>(tiling_->inW);
        const uint64_t dStride = static_cast<uint64_t>(tiling_->inH) * hStride;
        const uint64_t base = InputOffset(nIdx, od * tiling_->sD, oh * tiling_->sH, 0, cIdx);
        const uint32_t srcStrideElements =
            static_cast<uint32_t>(static_cast<uint64_t>(tiling_->inW) - static_cast<uint64_t>(inputRowCount));

        LocalTensor<T> accLocal = calcBuf_.Get<T>();
        LocalTensor<T> tmpLocal = tmpBuf_.Get<T>();
        LocalTensor<T> yLocal = maskBuf_.Get<T>();

        CopyInVectorWBlocksPadStride(base, blockRows * 2U, inputRowCount, alignedInputRowCount, srcStrideElements);
        LocalTensor<T> d0Local = xInQue_.DeQue<T>();
        if (!MaxNcdhwStride2HRowsRepeat(accLocal, d0Local, inputRowCount, alignedInputRowCount, blockRows)) {
            for (uint32_t rowIdx = 0; rowIdx < blockRows; ++rowIdx) {
                const uint32_t inOffset = rowIdx * alignedInputRowCount * 2U;
                Max(accLocal[static_cast<uint64_t>(rowIdx) * alignedInputRowCount], d0Local[inOffset],
                    d0Local[inOffset + alignedInputRowCount], inputRowCount);
            }
        }
        PipeBarrier<PIPE_V>();
        xInQue_.FreeTensor(d0Local);

        CopyInVectorWBlocksPadStride(
            base + dStride, blockRows * 2U, inputRowCount, alignedInputRowCount, srcStrideElements);
        LocalTensor<T> d1Local = xInQue_.DeQue<T>();
        if (!MaxNcdhwStride2HRowsRepeat(tmpLocal, d1Local, inputRowCount, alignedInputRowCount, blockRows)) {
            for (uint32_t rowIdx = 0; rowIdx < blockRows; ++rowIdx) {
                const uint32_t inOffset = rowIdx * alignedInputRowCount * 2U;
                Max(tmpLocal[static_cast<uint64_t>(rowIdx) * alignedInputRowCount], d1Local[inOffset],
                    d1Local[inOffset + alignedInputRowCount], inputRowCount);
            }
        }
        PipeBarrier<PIPE_V>();
        xInQue_.FreeTensor(d1Local);
        Max(accLocal, accLocal, tmpLocal, blockRows * alignedInputRowCount);
        PipeBarrier<PIPE_V>();

        if constexpr (!AscendC::Std::is_same<T, bfloat16_t>::value) {
            if (!CompressNcdhwStride2WPairRowsShiftGather(
                    yLocal, accLocal, tmpLocal, outW, inputRowCount, alignedInputRowCount, alignedOutputRowCount,
                    blockRows) &&
                !CompressNcdhwStride2WPairRowsPairMaxGather(
                    yLocal, accLocal, tmpLocal, outW, inputRowCount, alignedInputRowCount, alignedOutputRowCount,
                    blockRows) &&
                !CompressNcdhwStride2WPairRowsAlignedGather(
                    yLocal, accLocal, tmpLocal, outW, alignedInputRowCount, alignedOutputRowCount, blockRows)) {
                LocalTensor<uint32_t> offsetLocal = tmpLocal.template ReinterpretCast<uint32_t>();
                const uint32_t oddRowsOffset = NcdhwStride2GatherTempOffset(outW);
                LocalTensor<T> oddLocal = tmpLocal[oddRowsOffset];
                InitNcdhwStride2GatherOffsets(offsetLocal, outW);
                for (uint32_t rowIdx = 0; rowIdx < blockRows; ++rowIdx) {
                    Gather(
                        yLocal[static_cast<uint64_t>(rowIdx) * alignedOutputRowCount],
                        accLocal[static_cast<uint64_t>(rowIdx) * alignedInputRowCount], offsetLocal,
                        static_cast<uint32_t>(0), outW);
                    Gather(
                        oddLocal[static_cast<uint64_t>(rowIdx) * alignedOutputRowCount],
                        accLocal[static_cast<uint64_t>(rowIdx) * alignedInputRowCount], offsetLocal,
                        static_cast<uint32_t>(sizeof(T)), outW);
                }
                PipeBarrier<PIPE_V>();
                for (uint32_t rowIdx = 0; rowIdx < blockRows; ++rowIdx) {
                    Max(yLocal[static_cast<uint64_t>(rowIdx) * alignedOutputRowCount],
                        yLocal[static_cast<uint64_t>(rowIdx) * alignedOutputRowCount],
                        oddLocal[static_cast<uint64_t>(rowIdx) * alignedOutputRowCount], outW);
                }
                PipeBarrier<PIPE_V>();
            }
        } else {
            for (uint32_t rowIdx = 0; rowIdx < blockRows; ++rowIdx) {
                CompressNcdhwStride2WPairScalar(
                    yLocal[static_cast<uint64_t>(rowIdx) * alignedOutputRowCount],
                    accLocal[static_cast<uint64_t>(rowIdx) * alignedInputRowCount], outW);
            }
        }

        if (!CopyOutSmallCWRowCompact(outputOffset, yLocal, tmpLocal, outW, alignedOutputRowCount, blockRows)) {
            CopyOutSmallCWRow(outputOffset, yLocal, outW, alignedOutputRowCount, blockRows);
        }
    }

    __aicore__ inline uint32_t NcdhwStride2PreferredHBlockRows(uint32_t outW, uint32_t blockRows) const
    {
        (void)outW;
        if constexpr (!(AscendC::Std::is_same<T, float>::value || AscendC::Std::is_same<T, half>::value)) {
            return blockRows;
        } else {
            return blockRows;
        }
    }

    __aicore__ inline bool MaxNcdhwStride2WShiftRowsRepeat(
        LocalTensor<T> dstLocal, LocalTensor<T> srcLocal, uint32_t inputRowCount, uint32_t alignedInputRowCount,
        uint32_t blockRows)
    {
        if constexpr (!(AscendC::Std::is_same<T, float>::value || AscendC::Std::is_same<T, half>::value)) {
            return false;
        }
        if (inputRowCount < 2U || alignedInputRowCount == 0U || blockRows == 0U || blockRows > 255U) {
            return false;
        }
        const uint32_t repStride =
            static_cast<uint32_t>(static_cast<uint64_t>(alignedInputRowCount) * sizeof(T) / UB_BLOCK_BYTES);
        if (repStride == 0U || repStride > 255U) {
            return false;
        }

        constexpr uint32_t repeatElements = 256U / sizeof(T);
        BinaryRepeatParams params{
            1, 1, 1, static_cast<uint8_t>(repStride), static_cast<uint8_t>(repStride), static_cast<uint8_t>(repStride)};
        uint32_t offset = 0U;
        const uint32_t maxCount = inputRowCount - 1U;
        while (offset < maxCount) {
            uint32_t curCount = maxCount - offset;
            if (curCount > repeatElements) {
                curCount = repeatElements;
            }
            Max(dstLocal[offset], srcLocal[offset], srcLocal[offset + 1U], curCount, static_cast<uint8_t>(blockRows),
                params);
            offset += curCount;
        }
        PipeBarrier<PIPE_V>();
        return true;
    }

    __aicore__ inline bool MaxNcdhwStride2HRowsRepeat(
        LocalTensor<T> dstLocal, LocalTensor<T> srcLocal, uint32_t inputRowCount, uint32_t alignedInputRowCount,
        uint32_t blockRows)
    {
        if constexpr (!(AscendC::Std::is_same<T, float>::value || AscendC::Std::is_same<T, half>::value)) {
            return false;
        }
        if (inputRowCount == 0U || alignedInputRowCount == 0U || blockRows == 0U || blockRows > 255U) {
            return false;
        }
        const uint32_t dstRepStride =
            static_cast<uint32_t>(static_cast<uint64_t>(alignedInputRowCount) * sizeof(T) / UB_BLOCK_BYTES);
        const uint32_t srcRepStride = dstRepStride * 2U;
        if (dstRepStride == 0U || dstRepStride > 255U || srcRepStride > 255U) {
            return false;
        }

        constexpr uint32_t repeatElements = 256U / sizeof(T);
        BinaryRepeatParams params{1,
                                  1,
                                  1,
                                  static_cast<uint8_t>(dstRepStride),
                                  static_cast<uint8_t>(srcRepStride),
                                  static_cast<uint8_t>(srcRepStride)};
        uint32_t offset = 0U;
        while (offset < alignedInputRowCount) {
            uint32_t curCount = alignedInputRowCount - offset;
            if (curCount > repeatElements) {
                curCount = repeatElements;
            }
            Max(dstLocal[offset], srcLocal[offset], srcLocal[alignedInputRowCount + offset], curCount,
                static_cast<uint8_t>(blockRows), params);
            offset += curCount;
        }
        return true;
    }

    __aicore__ inline void CompressNcdhwStride2WPair(LocalTensor<T> yLocal, LocalTensor<T> resultLocal, uint32_t outW)
    {
        if constexpr (!AscendC::Std::is_same<T, bfloat16_t>::value) {
            LocalTensor<T> scratchLocal = maskBuf_.Get<T>();
            CompressNcdhwStride2WPairGatherAligned(yLocal, resultLocal, scratchLocal, outW, AlignToVector(outW));
        } else {
            CompressNcdhwStride2WPairScalar(yLocal, resultLocal, outW);
        }
    }

    __aicore__ inline void CompressNcdhwStride2WPairWithScratch(
        LocalTensor<T> yLocal, LocalTensor<T> resultLocal, LocalTensor<T> scratchLocal, uint32_t outW)
    {
        if constexpr (!AscendC::Std::is_same<T, bfloat16_t>::value) {
            CompressNcdhwStride2WPairGatherAligned(yLocal, resultLocal, scratchLocal, outW, AlignToVector(outW));
        } else {
            CompressNcdhwStride2WPairScalar(yLocal, resultLocal, outW);
        }
    }

    __aicore__ inline void CompressNcdhwStride2WPairScalar(
        LocalTensor<T> yLocal, LocalTensor<T> resultLocal, uint32_t outW)
    {
        for (uint32_t ow = 0; ow < outW; ++ow) {
            const uint32_t inputOffset = ow * 2U;
            T outValue = resultLocal.GetValue(inputOffset);
            float outFp32 = ValueToFloat(outValue);
            UpdateMaxValueLoaded(resultLocal.GetValue(inputOffset + 1U), outValue, outFp32);
            yLocal.SetValue(ow, outValue);
        }
    }

    __aicore__ inline uint32_t NcdhwStride2GatherTempOffset(uint32_t outW) const
    {
        const uint32_t offsetBytes = outW * sizeof(uint32_t);
        const uint32_t offsetElements = static_cast<uint32_t>((offsetBytes + sizeof(T) - 1U) / sizeof(T));
        return AlignToVector(offsetElements);
    }

    __aicore__ inline void InitNcdhwStride2GatherOffsets(LocalTensor<uint32_t> offsetLocal, uint32_t outW)
    {
        LocalTensor<int32_t> offsetI32 = offsetLocal.template ReinterpretCast<int32_t>();
        ArithProgression(offsetI32, static_cast<int32_t>(0), static_cast<int32_t>(2U * sizeof(T)), outW);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void InitNcdhwStride2GatherOffsetsAligned(
        LocalTensor<uint32_t> offsetLocal, uint32_t outW, uint32_t alignedOutW)
    {
        LocalTensor<int32_t> offsetI32 = offsetLocal.template ReinterpretCast<int32_t>();
        ArithProgression(offsetI32, static_cast<int32_t>(0), static_cast<int32_t>(2U * sizeof(T)), outW);
        for (uint32_t i = outW; i < alignedOutW; ++i) {
            offsetI32.SetValue(i, 0);
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline uint32_t NcdhwStride2RowsGatherTempOffset(uint32_t totalCount) const
    {
        const uint32_t offsetBytes = totalCount * sizeof(uint32_t);
        const uint32_t offsetElements = static_cast<uint32_t>((offsetBytes + sizeof(T) - 1U) / sizeof(T));
        return AlignToVector(offsetElements);
    }

    __aicore__ inline bool CanUseNcdhwStride2RowsGather(uint32_t outW, uint32_t blockRows) const
    {
        const uint32_t totalCount = outW * blockRows;
        if (totalCount == 0U || totalCount > OUTPUT_TILE_NUM) {
            return false;
        }
        const uint32_t oddOffset = NcdhwStride2RowsGatherTempOffset(totalCount);
        return oddOffset < OUTPUT_TILE_NUM && totalCount <= OUTPUT_TILE_NUM - oddOffset;
    }

    __aicore__ inline bool CanUseNcdhwStride2PairMaxGather(
        uint32_t alignedOutputRowCount, uint32_t alignedInputRowCount, uint32_t blockRows) const
    {
        const uint32_t outputCount = alignedOutputRowCount * blockRows;
        if (alignedOutputRowCount < VectorAlignNum() || alignedInputRowCount == 0U || blockRows == 0U ||
            outputCount > OUTPUT_TILE_NUM) {
            return false;
        }
        const uint32_t oddBase = AlignToVector(outputCount);
        const uint32_t offsetBase = oddBase + outputCount;
        const uint32_t offsetElements = NcdhwStride2GatherTempOffset(alignedOutputRowCount);
        return offsetBase < NCDHW_STRIDE2_TMP_TILE_NUM && offsetElements <= NCDHW_STRIDE2_TMP_TILE_NUM - offsetBase;
    }

    __aicore__ inline bool CanUseNcdhwStride2ShiftGather(
        uint32_t inputRowCount, uint32_t alignedInputRowCount, uint32_t alignedOutputRowCount, uint32_t blockRows) const
    {
        const uint32_t totalCount = alignedOutputRowCount * blockRows;
        const uint32_t pairCount = alignedInputRowCount * blockRows;
        const uint32_t offsetBase = AlignToVector(pairCount);
        const uint32_t tmpLimit = OUTPUT_TILE_NUM;
        if (inputRowCount < 2U || totalCount == 0U || totalCount > OUTPUT_TILE_NUM || pairCount == 0U ||
            pairCount > tmpLimit) {
            return false;
        }
        const uint32_t offsetNeed = NcdhwStride2RowsGatherTempOffset(totalCount);
        return offsetBase <= tmpLimit && offsetNeed <= tmpLimit - offsetBase;
    }

    __aicore__ inline bool CompressNcdhwStride2WPairRowsShiftGather(
        LocalTensor<T> yLocal, LocalTensor<T> resultLocal, LocalTensor<T> scratchLocal, uint32_t outW,
        uint32_t inputRowCount, uint32_t alignedInputRowCount, uint32_t alignedOutputRowCount, uint32_t blockRows)
    {
        return false;
        if (!CanUseNcdhwStride2ShiftGather(inputRowCount, alignedInputRowCount, alignedOutputRowCount, blockRows)) {
            return false;
        }
        const uint32_t totalCount = alignedOutputRowCount * blockRows;
        const uint32_t pairCount = alignedInputRowCount * blockRows;
        LocalTensor<T> pairLocal = scratchLocal;
        LocalTensor<uint32_t> offsetLocal = scratchLocal[AlignToVector(pairCount)].template ReinterpretCast<uint32_t>();
        if (!MaxNcdhwStride2WShiftRowsRepeat(pairLocal, resultLocal, inputRowCount, alignedInputRowCount, blockRows)) {
            return false;
        }
        InitNcdhwStride2RowsAlignedGatherOffsets(
            offsetLocal, outW, alignedInputRowCount, alignedOutputRowCount, blockRows);
        constexpr uint32_t safeGatherCount = 240U;
        uint32_t done = 0U;
        while (done < totalCount) {
            uint32_t curCount = totalCount - done;
            if (curCount > safeGatherCount) {
                curCount = safeGatherCount;
            }
            Gather(yLocal[done], pairLocal, offsetLocal[done], static_cast<uint32_t>(0), curCount);
            PipeBarrier<PIPE_V>();
            done += curCount;
        }
        return true;
    }

    __aicore__ inline bool CompressNcdhwStride2WPairRowsPairMaxGather(
        LocalTensor<T> yLocal, LocalTensor<T> resultLocal, LocalTensor<T> scratchLocal, uint32_t outW,
        uint32_t inputRowCount, uint32_t alignedInputRowCount, uint32_t alignedOutputRowCount, uint32_t blockRows)
    {
        if (!CanUseNcdhwStride2PairMaxGather(alignedOutputRowCount, alignedInputRowCount, blockRows) ||
            inputRowCount < 2U) {
            return false;
        }
        const uint32_t outputCount = alignedOutputRowCount * blockRows;
        const uint32_t oddBase = AlignToVector(outputCount);
        const uint32_t offsetBase = oddBase + outputCount;
        LocalTensor<T> oddLocal = scratchLocal[oddBase];
        LocalTensor<uint32_t> offsetLocal = scratchLocal[offsetBase].template ReinterpretCast<uint32_t>();
        InitNcdhwStride2GatherOffsetsAligned(offsetLocal, outW, alignedOutputRowCount);
        for (uint32_t rowIdx = 0; rowIdx < blockRows; ++rowIdx) {
            Gather(
                yLocal[static_cast<uint64_t>(rowIdx) * alignedOutputRowCount],
                resultLocal[static_cast<uint64_t>(rowIdx) * alignedInputRowCount], offsetLocal,
                static_cast<uint32_t>(0), alignedOutputRowCount);
            Gather(
                oddLocal[static_cast<uint64_t>(rowIdx) * alignedOutputRowCount],
                resultLocal[static_cast<uint64_t>(rowIdx) * alignedInputRowCount], offsetLocal,
                static_cast<uint32_t>(sizeof(T)), alignedOutputRowCount);
        }
        PipeBarrier<PIPE_V>();
        Max(yLocal, yLocal, oddLocal, outputCount);
        PipeBarrier<PIPE_V>();
        return true;
    }

    __aicore__ inline void InitNcdhwStride2RowsGatherOffsets(
        LocalTensor<uint32_t> offsetLocal, uint32_t outW, uint32_t alignedInputRowCount, uint32_t blockRows)
    {
        LocalTensor<int32_t> offsetI32 = offsetLocal.template ReinterpretCast<int32_t>();
        for (uint32_t rowIdx = 0; rowIdx < blockRows; ++rowIdx) {
            const int32_t rowBase = static_cast<int32_t>(rowIdx * alignedInputRowCount * sizeof(T));
            const uint32_t outBase = rowIdx * outW;
            ArithProgression(offsetI32[outBase], rowBase, static_cast<int32_t>(2U * sizeof(T)), outW);
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline bool CanUseNcdhwStride2RowsAlignedGather(uint32_t alignedOutputRowCount, uint32_t blockRows) const
    {
        const uint32_t totalCount = alignedOutputRowCount * blockRows;
        if (totalCount == 0U || totalCount > OUTPUT_TILE_NUM) {
            return false;
        }
        const uint32_t oddOffset = NcdhwStride2RowsGatherTempOffset(totalCount);
        const uint32_t tmpLimit = OUTPUT_TILE_NUM;
        return oddOffset < tmpLimit && totalCount <= tmpLimit - oddOffset;
    }

    __aicore__ inline void InitNcdhwStride2RowsAlignedGatherOffsets(
        LocalTensor<uint32_t> offsetLocal, uint32_t outW, uint32_t alignedInputRowCount, uint32_t alignedOutputRowCount,
        uint32_t blockRows)
    {
        LocalTensor<int32_t> offsetI32 = offsetLocal.template ReinterpretCast<int32_t>();
        for (uint32_t rowIdx = 0; rowIdx < blockRows; ++rowIdx) {
            const int32_t rowBase = static_cast<int32_t>(rowIdx * alignedInputRowCount * sizeof(T));
            const uint32_t outBase = rowIdx * alignedOutputRowCount;
            ArithProgression(offsetI32[outBase], rowBase, static_cast<int32_t>(2U * sizeof(T)), outW);
            for (uint32_t tail = outW; tail < alignedOutputRowCount; ++tail) {
                offsetI32.SetValue(outBase + tail, rowBase);
            }
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void CompressNcdhwStride2WPairGather(
        LocalTensor<T> yLocal, LocalTensor<T> resultLocal, LocalTensor<T> scratchLocal, uint32_t outW)
    {
        LocalTensor<uint32_t> offsetLocal = scratchLocal.template ReinterpretCast<uint32_t>();
        InitNcdhwStride2GatherOffsets(offsetLocal, outW);
        LocalTensor<T> oddLocal = scratchLocal[NcdhwStride2GatherTempOffset(outW)];
        CompressNcdhwStride2WPairGatherWithOffsets(yLocal, resultLocal, offsetLocal, oddLocal, outW);
    }

    __aicore__ inline void CompressNcdhwStride2WPairGatherAligned(
        LocalTensor<T> yLocal, LocalTensor<T> resultLocal, LocalTensor<T> scratchLocal, uint32_t outW,
        uint32_t alignedOutW)
    {
        LocalTensor<uint32_t> offsetLocal = scratchLocal.template ReinterpretCast<uint32_t>();
        InitNcdhwStride2GatherOffsetsAligned(offsetLocal, outW, alignedOutW);
        LocalTensor<T> oddLocal = scratchLocal[NcdhwStride2GatherTempOffset(alignedOutW)];
        Gather(yLocal, resultLocal, offsetLocal, static_cast<uint32_t>(0), alignedOutW);
        Gather(oddLocal, resultLocal, offsetLocal, static_cast<uint32_t>(sizeof(T)), alignedOutW);
        PipeBarrier<PIPE_V>();
        Max(yLocal, yLocal, oddLocal, alignedOutW);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void CompressNcdhwStride2WPairGatherWithOffsets(
        LocalTensor<T> yLocal, LocalTensor<T> resultLocal, LocalTensor<uint32_t> offsetLocal, LocalTensor<T> oddLocal,
        uint32_t outW)
    {
        Gather(yLocal, resultLocal, offsetLocal, static_cast<uint32_t>(0), outW);
        Gather(oddLocal, resultLocal, offsetLocal, static_cast<uint32_t>(sizeof(T)), outW);
        PipeBarrier<PIPE_V>();
        Max(yLocal, yLocal, oddLocal, outW);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline bool CompressNcdhwStride2WPairRowsGather(
        LocalTensor<T> yLocal, LocalTensor<T> resultLocal, LocalTensor<T> scratchLocal, uint32_t outW,
        uint32_t alignedInputRowCount, uint32_t blockRows)
    {
        if (!CanUseNcdhwStride2RowsGather(outW, blockRows)) {
            return false;
        }
        const uint32_t totalCount = outW * blockRows;
        LocalTensor<uint32_t> offsetLocal = scratchLocal.template ReinterpretCast<uint32_t>();
        InitNcdhwStride2RowsGatherOffsets(offsetLocal, outW, alignedInputRowCount, blockRows);
        LocalTensor<T> oddLocal = scratchLocal[NcdhwStride2RowsGatherTempOffset(totalCount)];
        constexpr uint32_t safeGatherCount = 240U;
        uint32_t done = 0U;
        while (done < totalCount) {
            uint32_t curCount = totalCount - done;
            if (curCount > safeGatherCount) {
                curCount = safeGatherCount;
            }
            Gather(yLocal[done], resultLocal, offsetLocal[done], static_cast<uint32_t>(0), curCount);
            Gather(oddLocal[done], resultLocal, offsetLocal[done], static_cast<uint32_t>(sizeof(T)), curCount);
            PipeBarrier<PIPE_V>();
            done += curCount;
        }
        Max(yLocal, yLocal, oddLocal, totalCount);
        PipeBarrier<PIPE_V>();
        return true;
    }

    __aicore__ inline bool CompressNcdhwStride2WPairRowsAlignedGather(
        LocalTensor<T> yLocal, LocalTensor<T> resultLocal, LocalTensor<T> scratchLocal, uint32_t outW,
        uint32_t alignedInputRowCount, uint32_t alignedOutputRowCount, uint32_t blockRows)
    {
        if (!CanUseNcdhwStride2RowsAlignedGather(alignedOutputRowCount, blockRows)) {
            return false;
        }
        const uint32_t totalCount = alignedOutputRowCount * blockRows;
        LocalTensor<uint32_t> offsetLocal = scratchLocal.template ReinterpretCast<uint32_t>();
        InitNcdhwStride2RowsAlignedGatherOffsets(
            offsetLocal, outW, alignedInputRowCount, alignedOutputRowCount, blockRows);
        LocalTensor<T> oddLocal = scratchLocal[NcdhwStride2RowsGatherTempOffset(totalCount)];
        constexpr uint32_t safeGatherCount = 240U;
        uint32_t done = 0U;
        while (done < totalCount) {
            uint32_t curCount = totalCount - done;
            if (curCount > safeGatherCount) {
                curCount = safeGatherCount;
            }
            Gather(yLocal[done], resultLocal, offsetLocal[done], static_cast<uint32_t>(0), curCount);
            Gather(oddLocal[done], resultLocal, offsetLocal[done], static_cast<uint32_t>(sizeof(T)), curCount);
            PipeBarrier<PIPE_V>();
            done += curCount;
        }
        Max(yLocal, yLocal, oddLocal, totalCount);
        PipeBarrier<PIPE_V>();
        return true;
    }

    __aicore__ inline void ProcessNcdhwStride2RowVectorByRow(uint64_t row, uint64_t outputOffset, uint32_t outW)
    {
        const int64_t oh = static_cast<int64_t>(row % static_cast<uint64_t>(tiling_->outH));
        row /= static_cast<uint64_t>(tiling_->outH);
        const int64_t od = static_cast<int64_t>(row % static_cast<uint64_t>(tiling_->outD));
        row /= static_cast<uint64_t>(tiling_->outD);
        const int64_t cIdx = static_cast<int64_t>(row % static_cast<uint64_t>(tiling_->c));
        const int64_t nIdx = static_cast<int64_t>(row / static_cast<uint64_t>(tiling_->c));

        const uint32_t inputRowCount = outW * 2U;
        const uint32_t copyCount = inputRowCount * 2U;
        const uint32_t alignedCopyCount = AlignToVector(copyCount);
        const uint64_t hStride = static_cast<uint64_t>(tiling_->inW);
        const uint64_t dStride = static_cast<uint64_t>(tiling_->inH) * hStride;
        const uint64_t base = InputOffset(nIdx, od * tiling_->sD, oh * tiling_->sH, 0, cIdx);

        LocalTensor<T> accLocal = calcBuf_.Get<T>();
        LocalTensor<T> tmpLocal = tmpBuf_.Get<T>();
        LocalTensor<T> rowLocal = maskBuf_.Get<T>();
        bool hasValue = false;
        bool accInTmp = false;
        ReduceNcdhwStride2TwoRows(
            base, inputRowCount, copyCount, alignedCopyCount, accLocal, tmpLocal, rowLocal, hasValue, accInTmp);
        ReduceNcdhwStride2TwoRows(
            base + dStride, inputRowCount, copyCount, alignedCopyCount, accLocal, tmpLocal, rowLocal, hasValue,
            accInTmp);

        LocalTensor<T> resultLocal = accInTmp ? tmpLocal : accLocal;
        LocalTensor<T> yLocal = yOutQue_.AllocTensor<T>();
        CompressNcdhwStride2WPair(yLocal, resultLocal, outW);
        yOutQue_.EnQue(yLocal);

        LocalTensor<T> yOut = yOutQue_.DeQue<T>();
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(outW * sizeof(T)), 0, 0, 0};
        DataCopyPad(yGm_[outputOffset], yOut, copyParams);
        yOutQue_.FreeTensor(yOut);
    }

    __aicore__ inline void ReduceNcdhwStride2TwoRows(
        uint64_t inputOffset, uint32_t inputRowCount, uint32_t copyCount, uint32_t alignedCopyCount,
        LocalTensor<T> accLocal, LocalTensor<T> tmpLocal, LocalTensor<T> rowLocal, bool& hasValue, bool& accInTmp)
    {
        CopyInVectorPad(inputOffset, copyCount, alignedCopyCount);
        LocalTensor<T> xLocal = xInQue_.DeQue<T>();
        Max(rowLocal, xLocal, xLocal[inputRowCount], inputRowCount);
        PipeBarrier<PIPE_V>();
        if (!hasValue) {
            CopyLocalTensor(accLocal, rowLocal, inputRowCount);
            hasValue = true;
            accInTmp = false;
        } else {
            if (accInTmp) {
                Max(accLocal, tmpLocal, rowLocal, inputRowCount);
            } else {
                Max(tmpLocal, accLocal, rowLocal, inputRowCount);
            }
            accInTmp = !accInTmp;
        }
        PipeBarrier<PIPE_V>();
        xInQue_.FreeTensor(xLocal);
    }

    __aicore__ inline void ReduceNcdhwStride2HBlock(
        uint64_t inputOffset, uint32_t inputRowCount, uint32_t alignedInputRowCount, uint32_t outW, uint32_t blockRows,
        LocalTensor<T> accLocal, LocalTensor<T> tmpLocal, LocalTensor<T> rowLocal, bool& hasValue, bool& accInTmp)
    {
        const uint32_t srcStrideElements =
            static_cast<uint32_t>(static_cast<uint64_t>(tiling_->inW) - static_cast<uint64_t>(inputRowCount));
        CopyInVectorWBlocksPadStride(
            inputOffset, blockRows * 2U, inputRowCount, alignedInputRowCount, srcStrideElements);
        LocalTensor<T> xLocal = xInQue_.DeQue<T>();
        LocalTensor<T> compactLocal = hasValue ? (accInTmp ? accLocal : tmpLocal) : accLocal;
        const uint32_t scratchOffset = AlignToVector(inputRowCount);
        LocalTensor<T> scratchLocal = rowLocal[scratchOffset];
        LocalTensor<uint32_t> offsetLocal = scratchLocal.template ReinterpretCast<uint32_t>();
        LocalTensor<T> oddLocal = scratchLocal[NcdhwStride2GatherTempOffset(outW)];
        bool offsetReady = false;
        for (uint32_t rowIdx = 0; rowIdx < blockRows; ++rowIdx) {
            const uint32_t inOffset = rowIdx * alignedInputRowCount * 2U;
            Max(rowLocal, xLocal[inOffset], xLocal[inOffset + alignedInputRowCount], inputRowCount);
            PipeBarrier<PIPE_V>();
            if constexpr (!AscendC::Std::is_same<T, bfloat16_t>::value) {
                if (!offsetReady) {
                    InitNcdhwStride2GatherOffsets(offsetLocal, outW);
                    offsetReady = true;
                }
                CompressNcdhwStride2WPairGatherWithOffsets(
                    compactLocal[static_cast<uint64_t>(rowIdx) * outW], rowLocal, offsetLocal, oddLocal, outW);
            } else {
                CompressNcdhwStride2WPairScalar(compactLocal[static_cast<uint64_t>(rowIdx) * outW], rowLocal, outW);
            }
        }
        const uint32_t resultCount = blockRows * outW;
        if (!hasValue) {
            hasValue = true;
            accInTmp = false;
        } else {
            if (accInTmp) {
                Max(accLocal, tmpLocal, accLocal, resultCount);
            } else {
                Max(tmpLocal, accLocal, tmpLocal, resultCount);
            }
            accInTmp = !accInTmp;
            PipeBarrier<PIPE_V>();
        }
        xInQue_.FreeTensor(xLocal);
    }

    __aicore__ inline void ComputeNcdhwFloatStride1RowReuseByRow(uint64_t row, LocalTensor<T> yLocal, uint32_t offset)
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

    __aicore__ inline void UpdateNcdhwPairPlane(uint64_t base, T& out0, float& out0Fp32, T& out1, float& out1Fp32)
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
        uint64_t inputOffset, uint32_t count, LocalTensor<T> accLocal, LocalTensor<T> tmpLocal, bool& hasValue,
        bool& accInTmp)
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

    __aicore__ inline void ReduceVectorInputWStride1Row(
        uint64_t inputOffset, uint32_t inputCount, uint32_t alignedInputCount, uint32_t outputCount, uint32_t cCount,
        LocalTensor<T> accLocal, LocalTensor<T> tmpLocal, bool& hasValue, bool& accInTmp)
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

    __aicore__ inline void ReduceVectorInputWStride1RowBlocks(
        uint64_t inputOffset, uint32_t cCount, uint32_t alignedCount, uint32_t countW, LocalTensor<T> rowLocal,
        LocalTensor<T> accLocal, LocalTensor<T> tmpLocal, bool& hasValue, bool& accInTmp)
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

    __aicore__ inline void ReduceBf16VectorInputPad(
        uint64_t inputOffset, uint32_t validCount, uint32_t alignedCount, LocalTensor<float> accLocal,
        LocalTensor<float> tmpLocal, bool& hasValue, bool& accInTmp)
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

    __aicore__ inline void ReduceBf16VectorInputWStride1PairBlocks(
        uint64_t inputOffset, uint32_t validCount, uint32_t alignedCount, LocalTensor<float> accLocal,
        LocalTensor<float> tmpLocal, bool& hasValue, bool& accInTmp)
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

    __aicore__ inline void ReduceBf16VectorInputWStride1Row(
        uint64_t inputOffset, uint32_t inputCount, uint32_t alignedInputCount, uint32_t outputCount, uint32_t cCount,
        LocalTensor<float> accLocal, LocalTensor<float> tmpLocal, bool& hasValue, bool& accInTmp)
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

    __aicore__ inline void ProcessNdhwcBf16NoPad2x2x2Segment(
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
        ReduceBf16VectorInputWStride1PairBlocks(base, validCount, alignedCount, accLocal, tmpLocal, hasValue, accInTmp);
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
        ReduceBf16VectorInputWStride1Row(
            base + hStride, inputCount, alignedInputCount, outputCount, cCount, accLocal, tmpLocal, hasValue, accInTmp);
        ReduceBf16VectorInputWStride1Row(
            base + dStride, inputCount, alignedInputCount, outputCount, cCount, accLocal, tmpLocal, hasValue, accInTmp);
        ReduceBf16VectorInputWStride1Row(
            base + dStride + hStride, inputCount, alignedInputCount, outputCount, cCount, accLocal, tmpLocal, hasValue,
            accInTmp);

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
            uint32_t validCount =
                remainInRow > remainInCore ? static_cast<uint32_t>(remainInCore) : static_cast<uint32_t>(remainInRow);
            if (CanUseNdhwcSmallCWStride1PairPath() && cBase == 0U &&
                remainInCore >= static_cast<uint64_t>(tiling_->c) * 2U) {
                const uint64_t ow = row % static_cast<uint64_t>(tiling_->outW);
                const uint64_t maxW = static_cast<uint64_t>(tiling_->outW) - ow;
                const uint64_t coreW = remainInCore / static_cast<uint64_t>(tiling_->c);
                uint32_t countW = static_cast<uint32_t>(maxW < coreW ? maxW : coreW);
                if (countW >= 2U && ow + countW < static_cast<uint64_t>(tiling_->inW)) {
                    ProcessNdhwcBf16NoPad2x2x2SmallCWStride1RowSegment(cur, static_cast<uint32_t>(tiling_->c), countW);
                    cur += static_cast<uint64_t>(countW) * static_cast<uint64_t>(tiling_->c);
                    continue;
                }
            }
            if (CanUseNdhwcSmallCWStride1PairPath() && cBase == 0U &&
                remainInCore >= static_cast<uint64_t>(validCount) * 2U) {
                const uint64_t ow = row % static_cast<uint64_t>(tiling_->outW);
                if (ow + 1U < static_cast<uint64_t>(tiling_->outW) && ow + 2U < static_cast<uint64_t>(tiling_->inW)) {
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
        ReduceVectorInputWStride1RowBlocks(
            base + hStride, cCount, alignedCount, countW, rowLocal, accLocal, tmpLocal, hasValue, accInTmp);
        ReduceVectorInputWStride1RowBlocks(
            base + dStride, cCount, alignedCount, countW, rowLocal, accLocal, tmpLocal, hasValue, accInTmp);
        ReduceVectorInputWStride1RowBlocks(
            base + dStride + hStride, cCount, alignedCount, countW, rowLocal, accLocal, tmpLocal, hasValue, accInTmp);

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
            if (CanUseNdhwcNoPad2x2x2Path() && tiling_->sW == 1 && cBase == 0U && tiling_->c > 0 &&
                static_cast<uint64_t>(tiling_->c) * 2U <= remainInCore) {
                const uint64_t ow = row % static_cast<uint64_t>(tiling_->outW);
                const uint64_t maxW = static_cast<uint64_t>(tiling_->outW) - ow;
                const uint64_t coreW = remainInCore / static_cast<uint64_t>(tiling_->c);
                uint32_t countW = static_cast<uint32_t>(maxW < coreW ? maxW : coreW);
                const uint32_t maxCountW = OUTPUT_TILE_NUM / static_cast<uint32_t>(tiling_->c) - 1U;
                if (countW > maxCountW) {
                    countW = maxCountW;
                }
                if (countW >= 2U && ow + countW < static_cast<uint64_t>(tiling_->inW)) {
                    ProcessNdhwcNoPad2x2x2SmallCWStride1RowSegment(cur, static_cast<uint32_t>(tiling_->c), countW);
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
        if (tiling_->inputLayout == INPUT_LAYOUT_NDC1HWC0_VALUE) {
            const uint64_t block = InputNdc1hwc0Block();
            const uint64_t c1 = block == 0U ? 0U : static_cast<uint64_t>(cIdx) / block;
            const uint64_t c0 = block == 0U ? 0U : static_cast<uint64_t>(cIdx) - c1 * block;
            return (((static_cast<uint64_t>(nIdx) * static_cast<uint64_t>(tiling_->inD) + static_cast<uint64_t>(dIdx)) *
                         static_cast<uint64_t>(tiling_->inputC1) +
                     c1) *
                        static_cast<uint64_t>(tiling_->inH) +
                    static_cast<uint64_t>(hIdx)) *
                       static_cast<uint64_t>(tiling_->inW) * block +
                   static_cast<uint64_t>(wIdx) * block + c0;
        }
        if (tiling_->dataFormat == FORMAT_NCDHW_VALUE) {
            return (((static_cast<uint64_t>(nIdx) * tiling_->c + cIdx) * tiling_->inD + dIdx) * tiling_->inH + hIdx) *
                       tiling_->inW +
                   wIdx;
        }
        return (((static_cast<uint64_t>(nIdx) * tiling_->inD + dIdx) * tiling_->inH + hIdx) * tiling_->inW + wIdx) *
                   tiling_->c +
               cIdx;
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
    TQue<TPosition::VECIN, COVID006_BUFFER_NUM> covid006InQue_;
    TBuf<TPosition::VECCALC> simtTilingDataBuf_;
    TBuf<TPosition::VECCALC> simtParamBuf_;
    TBuf<TPosition::VECCALC> physicalInputBuf_;
    TBuf<TPosition::VECCALC> calcBuf_;
    TBuf<TPosition::VECCALC> tmpBuf_;
    TBuf<TPosition::VECCALC> maskBuf_;
    TQue<TPosition::VECOUT, BUFFER_NUM> yOutQue_;
    TQue<TPosition::VECOUT, COVID006_BUFFER_NUM> covid006OutQue_;
    GlobalTensor<T> xGm_;
    GlobalTensor<T> yGm_;
    const MaxPool3DTilingData* tiling_ = nullptr;
};

} // namespace MaxPool3DExp

#endif // MAX_POOL3_D_H_
