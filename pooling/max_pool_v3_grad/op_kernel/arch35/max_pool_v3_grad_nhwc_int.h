/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software: you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MAX_POOL_V3_GRAD_NHWC_INT_H_
#define MAX_POOL_V3_GRAD_NHWC_INT_H_

#include <limits>
#include "max_pool_v3_grad_scatter.h"
#include "../pool_utils/arch35/compute/max_pool_negative_value.h"

namespace MaxPoolV3GradNHWCNameSpace {

template <typename T>
__simd_callee__ inline void DuplicateLowestValueVF(Reg::RegTensor<T>& value)
{
    if constexpr (std::is_integral<T>::value) {
        Reg::Duplicate(value, std::numeric_limits<T>::lowest());
    } else {
        PoolUtils::Compute::DuplicateNegInfRegVF<T>(value);
    }
}

template <typename T>
__simd_callee__ inline Reg::MaskReg ValueMaskToIndexMask(Reg::MaskReg valueMask)
{
    if constexpr (sizeof(T) == 1) {
        Reg::MaskReg halfMask, indexMask;
        Reg::UnPack(halfMask, valueMask);
        Reg::UnPack(indexMask, halfMask);
        return indexMask;
    } else if constexpr (sizeof(T) == 2) {
        Reg::MaskReg indexMask;
        Reg::UnPack(indexMask, valueMask);
        return indexMask;
    } else if constexpr (sizeof(T) == 8) {
        Reg::MaskReg indexMask;
        Reg::Pack(indexMask, valueMask);
        return indexMask;
    } else {
        return valueMask;
    }
}

template <typename T>
__simd_callee__ inline Reg::MaskReg IndexMaskToValueMask(Reg::MaskReg indexMask)
{
    if constexpr (sizeof(T) == 1) {
        Reg::MaskReg halfMask, valueMask;
        Reg::Pack(halfMask, indexMask);
        Reg::Pack(valueMask, halfMask);
        return valueMask;
    } else if constexpr (sizeof(T) == 2) {
        Reg::MaskReg valueMask;
        Reg::Pack(valueMask, indexMask);
        return valueMask;
    } else if constexpr (sizeof(T) == 8) {
        Reg::MaskReg valueMask;
        Reg::UnPack(valueMask, indexMask);
        return valueMask;
    } else {
        return indexMask;
    }
}

template <typename T, bool STORE>
__simd_callee__ inline void IntegerGatherScatter(Reg::RegTensor<T>& value, __ubuf__ T* address,
                                                 Reg::RegTensor<uint32_t>& index, Reg::MaskReg mask)
{
    if constexpr (sizeof(T) >= sizeof(uint32_t)) {
        if constexpr (STORE) {
            Reg::DataCopyScatter(address, value, index, mask);
        } else {
            Reg::DataCopyGather(value, address, index, mask);
        }
    } else {
        Reg::RegTensor<uint16_t> packedIndex;
        Reg::Pack(packedIndex, (Reg::RegTensor<int32_t>&)index);
        if constexpr (STORE && sizeof(T) == 1) {
            // Byte scatter consumes the even byte in each 16-bit index slot.
            Reg::RegTensor<uint16_t> expanded;
            Reg::UnPack(expanded, (Reg::RegTensor<uint8_t>&)value);
            Reg::MaskReg scatterMask;
            Reg::UnPack(scatterMask, mask);
            Reg::DataCopyScatter(address, (Reg::RegTensor<T>&)expanded, packedIndex, scatterMask);
        } else if constexpr (STORE) {
            Reg::DataCopyScatter(address, value, packedIndex, mask);
        } else if constexpr (sizeof(T) == 1) {
            // Byte gather returns raw bytes in the low half of 16-bit slots.
            // Pack the slots without converting any numeric values.
            Reg::MaskReg gatherMask;
            Reg::UnPack(gatherMask, mask);
            Reg::DataCopyGather((Reg::RegTensor<uint16_t>&)value, address, packedIndex, gatherMask);
            Reg::Pack((Reg::RegTensor<uint8_t>&)value, (Reg::RegTensor<uint16_t>&)value);
        } else {
            Reg::DataCopyGather(value, address, packedIndex, mask);
        }
    }
}

template <typename T, uint32_t IS_CHECK_RANGE>
__simd_vf__ inline void IntegerBackwardVF(__ubuf__ T* output, __ubuf__ T* grad, __ubuf__ int32_t* argmax,
                                          uint32_t nCount, uint32_t hGrad, uint32_t wGrad, uint32_t channels,
                                          uint32_t alignedChannels, int32_t hOutput, int32_t wOutput, int32_t hOrigin,
                                          int32_t wOrigin, int32_t inputW, uint32_t magicW, uint32_t shiftW)
{
    constexpr uint32_t indexLanes = platform::GetVRegSize() /
                                    (sizeof(T) > sizeof(uint32_t) ? sizeof(T) : sizeof(uint32_t));
    Reg::RegTensor<uint32_t> lanes, gradIndex, argmaxIndex, hIndex, wIndex, magic;
    Reg::RegTensor<int32_t> selected, cIndex, hLower, wLower, hUpper, wUpper;
    Reg::Arange((Reg::RegTensor<int32_t>&)lanes, 0);
    Reg::Duplicate(magic, magicW);
    Reg::Duplicate(hLower, hOrigin);
    Reg::Duplicate(wLower, wOrigin);
    Reg::Duplicate(hUpper, hOrigin + hOutput);
    Reg::Duplicate(wUpper, wOrigin + wOutput);
    for (uint32_t n = 0; n < nCount; ++n) {
        int32_t base = (n * hOutput * wOutput - hOrigin * wOutput - wOrigin) * alignedChannels;
        for (uint32_t h = 0; h < hGrad; ++h) {
            for (uint32_t w = 0; w < wGrad; ++w) {
                for (uint32_t c = 0; c < channels; c += indexLanes) {
                    uint32_t count = channels - c < indexLanes ? channels - c : indexLanes;
                    Reg::MaskReg indexMask = Reg::UpdateMask<uint32_t>(count);
                    Reg::MaskReg valueMask = IndexMaskToValueMask<T>(indexMask);
                    uint32_t spatial = (n * hGrad + h) * wGrad + w;
                    Reg::Adds(gradIndex, lanes, spatial * alignedChannels + c, indexMask);
                    Reg::Adds(argmaxIndex, lanes, spatial * channels + c, indexMask);
                    Reg::DataCopyGather(selected, argmax, argmaxIndex, indexMask);
                    Reg::RegTensor<T> gradient, sum;
                    IntegerGatherScatter<T, false>(gradient, grad, gradIndex, valueMask);
                    Reg::Adds(cIndex, (Reg::RegTensor<int32_t>&)lanes, static_cast<int32_t>(c), indexMask);
                    IndexConvNhwcFastDiv<0>(selected, hIndex, wIndex, magic, shiftW, wOutput, inputW, base,
                                            alignedChannels, cIndex);
                    if constexpr (IS_CHECK_RANGE != 0) {
                        FilterMask2D(indexMask, hIndex, wIndex, hLower, wLower, hUpper, wUpper);
                        valueMask = IndexMaskToValueMask<T>(indexMask);
                    }
                    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
                    IntegerGatherScatter<T, false>(sum, output, (Reg::RegTensor<uint32_t>&)selected, valueMask);
                    Reg::Add(sum, sum, gradient, valueMask);
                    IntegerGatherScatter<T, true>(sum, output, (Reg::RegTensor<uint32_t>&)selected, valueMask);
                }
            }
        }
    }
}
} // namespace MaxPoolV3GradNHWCNameSpace
#endif // MAX_POOL_V3_GRAD_NHWC_INT_H_
