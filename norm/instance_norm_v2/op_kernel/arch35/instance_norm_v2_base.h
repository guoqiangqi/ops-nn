/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file instance_norm_v2_base.h
 * \brief InstanceNorm V2 base class and common utilities
 */

#ifndef INSTANCE_NORM_V2_BASE_H
#define INSTANCE_NORM_V2_BASE_H

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"

namespace InstanceNormV2Ops
{
using namespace AscendC;
using namespace AscendC::MicroAPI;

constexpr static AscendC::MicroAPI::CastTrait castTraitFp16ToFp32 = {
    AscendC::MicroAPI::RegLayout::ZERO,
    AscendC::MicroAPI::SatMode::UNKNOWN,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN,
};

constexpr static AscendC::MicroAPI::CastTrait castTraitBf16ToFp32 = {
    AscendC::MicroAPI::RegLayout::ZERO,
    AscendC::MicroAPI::SatMode::UNKNOWN,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN,
};

constexpr static AscendC::MicroAPI::CastTrait castTraitFp32ToFp16 = {
    AscendC::MicroAPI::RegLayout::ZERO,
    AscendC::MicroAPI::SatMode::NO_SAT,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

constexpr static AscendC::MicroAPI::CastTrait castTraitFp32ToBf16 = {
    AscendC::MicroAPI::RegLayout::ZERO,
    AscendC::MicroAPI::SatMode::NO_SAT,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

constexpr static int64_t CONST_ZERO = 0;
constexpr static int64_t CONST_ONE = 1;
constexpr static int64_t CONST_TWO = 2;
constexpr static int64_t CONST_THREE = 3;
constexpr static int64_t CONST_FOUR = 4;
constexpr static int64_t CONST_FIVE = 5;
constexpr static int64_t CONST_SIX = 6;
constexpr static int64_t CONST_SEVEN = 7;
constexpr static int64_t CONST_EIGHT = 8;

constexpr static uint32_t VL_FP32 = static_cast<uint32_t>(GetVRegSize()) / sizeof(float);
constexpr static int64_t BLOCK_SIZE = 32;
constexpr static int64_t DOUBLE_BUFFER = 2;

constexpr static float RMS_POS_INF = 3.40282366920938E+38;
constexpr static float RMS_ZERO = 0.0f;

class InstanceNormV2OpsBase
{
public:
    __aicore__ inline InstanceNormV2OpsBase() : pipe_(nullptr){};

protected:
    __aicore__ inline static int64_t FindNearestPower2(const int64_t value);
    __aicore__ inline static int64_t GetCacheID(const int64_t idx);

protected:
    template <typename T>
    __aicore__ inline static void CastToFp32From(__local_mem__ T* src, RegTensor<float>& dst,
                                                  MaskReg& preg, uint32_t offset);
    template <typename T>
    __aicore__ inline static void CastFromFp32To(__local_mem__ T* dst, RegTensor<float>& src,
                                                    MaskReg& preg, uint32_t offset);

protected:
    TPipe* pipe_;
};

__aicore__ inline int64_t InstanceNormV2OpsBase::FindNearestPower2(const int64_t value)
{
    if (value <= CONST_ONE) {
        return CONST_ZERO;
    } else if (value <= CONST_TWO) {
        return CONST_ONE;
    } else if (value <= CONST_FOUR) {
        return CONST_TWO;
    } else {
        const int64_t num = value - CONST_ONE;
        const int64_t pow = CONST_SIXTY_THREE - AscendC::ScalarCountLeadingZero(num);
        return (CONST_ONE << pow);
    }
}

__aicore__ inline int64_t InstanceNormV2OpsBase::GetCacheID(const int64_t idx)
{
    return AscendC::ScalarGetCountOfValue<1>(idx ^ (idx + CONST_ONE)) - CONST_ONE;
}

template <typename T>
__aicore__ inline void InstanceNormV2OpsBase::CastToFp32From(__local_mem__ T* src, RegTensor<float>& dst,
                                                          MaskReg& preg, uint32_t offset)
{
    if constexpr (IsSameType<T, half>::value) {
        RegTensor<half> xFp16;
        DataCopy<half, LoadDist::DIST_UNPACK_B16>(xFp16, ((__local_mem__ half*)src + offset));
        Cast<float, half, castTraitFp16ToFp32>(dst, xFp16, preg);
    } else if constexpr (IsSameType<T, bfloat16_t>::value) {
        RegTensor<bfloat16_t> xBf16;
        DataCopy<bfloat16_t, LoadDist::DIST_UNPACK_B16>(xBf16, ((__local_mem__ bfloat16_t*)src + offset));
        Cast<float, bfloat16_t, castTraitBf16ToFp32>(dst, xBf16, preg);
    } else {
        DataCopy<float, LoadDist::DIST_NORM>(dst, (__local_mem__ float*)src + offset);
    }
}

template <typename T>
__aicore__ inline void InstanceNormV2OpsBase::CastFromFp32To(__local_mem__ T* dst, RegTensor<float>& src,
                                                         MaskReg& preg, uint32_t offset)
{
    if constexpr (IsSameType<T, half>::value) {
        RegTensor<half> yFp16;
        Cast<half, float, castTraitFp32ToFp16>(yFp16, src, preg);
        DataCopy<half, StoreDist::DIST_PACK_B32>(((__local_mem__ half*)dst + offset), yFp16, preg);
    } else if constexpr (IsSameType<T, bfloat16_t>::value) {
        RegTensor<bfloat16_t> yBf16;
        Cast<bfloat16_t, float, castTraitFp32ToBf16>(yBf16, src, preg);
        DataCopy<bfloat16_t, StoreDist::DIST_PACK_B32>((__local_mem__ bfloat16_t*)dst + offset), yBf16, preg);
    } else {
        DataCopy<float, StoreDist::DIST_NORM>(((__local_mem__ float*)dst + offset), src, preg);
    }
}

}  // namespace InstanceNormV2Ops
#endif  // INSTANCE_NORM_V2_BASE_H