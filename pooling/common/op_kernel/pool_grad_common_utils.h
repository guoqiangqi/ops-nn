/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it
 * under the terms of the CANN Open Software License Agreement Version 2.0.
 */

#ifndef POOLING_COMMON_POOL_GRAD_COMMON_UTILS_H_
#define POOLING_COMMON_POOL_GRAD_COMMON_UTILS_H_

#include "kernel_operator.h"

namespace PoolingCommon {

template <typename T, const MicroAPI::RegTrait& Trait, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE,
          const uint32_t COUNT_PAD, typename ComputeDivisorFunc>
__aicore__ inline void GenDivisor(MicroAPI::RegTensor<int32_t>& divisorReg, MicroAPI::RegTensor<T, Trait>& outWStart,
                                  MicroAPI::RegTensor<T, Trait>& outHStart,
                                  MicroAPI::RegTensor<T, Trait>& zeroConstRegT, int32_t hOutput, int32_t wOutput,
                                  uint16_t padH, uint16_t padW, uint16_t padDownH, uint16_t padRightW, uint16_t kH,
                                  uint16_t kW, int32_t divisorOverride, uint32_t count,
                                  ComputeDivisorFunc computeDivisor)
{
    if constexpr (HAS_DIVISOR == 1) {
        AscendC::MicroAPI::Duplicate(divisorReg, divisorOverride);
    } else if constexpr (IS_CHECK_RANGE == 1) {
        AscendC::MicroAPI::RegTensor<int32_t> divisorW;
        AscendC::MicroAPI::RegTensor<int32_t> divisorH;
        uint32_t numI32 = count;
        AscendC::MicroAPI::MaskReg maskI32 = AscendC::MicroAPI::UpdateMask<int32_t>(numI32);
        computeDivisor(divisorW, outWStart, zeroConstRegT, wOutput, padW, padRightW, kW, count);
        computeDivisor(divisorH, outHStart, zeroConstRegT, hOutput, padH, padDownH, kH, count);
        AscendC::MicroAPI::Mul(divisorReg, divisorW, divisorH, maskI32);
    } else {
        AscendC::MicroAPI::Duplicate(divisorReg, int32_t(kH * kW));
    }
}

template <typename COMPUTE_TYPE>
__aicore__ inline void DoGradRegAdds(AscendC::MicroAPI::RegTensor<COMPUTE_TYPE>& gradOutputUbValue,
                                     COMPUTE_TYPE& gradInputValue, __local_mem__ COMPUTE_TYPE* yAddr,
                                     uint32_t& maskCount)
{
    uint32_t maskCountTemp = maskCount;
    AscendC::MicroAPI::MaskReg pregU32 = AscendC::MicroAPI::UpdateMask<uint32_t>(maskCountTemp);
    AscendC::MicroAPI::Adds(gradOutputUbValue, gradOutputUbValue, COMPUTE_TYPE(gradInputValue), pregU32);
}

template <typename INDEX, typename COMPUTE_TYPE>
__aicore__ inline void GatherCopyGradUb2RegCommon(AscendC::MicroAPI::RegTensor<INDEX>& gradOutputUBIdx,
                                                  AscendC::MicroAPI::RegTensor<COMPUTE_TYPE>& gradOutputUbValue,
                                                  __local_mem__ COMPUTE_TYPE* yAddr, uint32_t& maskCount)
{
    uint32_t maskCountTemp = maskCount;
    AscendC::MicroAPI::MaskReg pregU32 = AscendC::MicroAPI::UpdateMask<uint32_t>(maskCountTemp);
    if constexpr (std::is_same<INDEX, int64_t>::value) {
        AscendC::MicroAPI::MaskReg
            allMask = AscendC::MicroAPI::CreateMask<INDEX, AscendC::MicroAPI::MaskPattern::ALL>();
        AscendC::MicroAPI::RegTensor<int32_t> gradOutputUBIdxI32;
        AscendC::MicroAPI::Cast<int32_t, int64_t,
                                AscendC::MicroAPI::CastTrait{
                                    AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::NO_SAT,
                                    AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_ROUND}>(
            gradOutputUBIdxI32, gradOutputUBIdx, allMask);
        AscendC::MicroAPI::Pack((AscendC::MicroAPI::RegTensor<uint32_t>&)gradOutputUBIdxI32,
                                (AscendC::MicroAPI::RegTensor<int64_t>&)gradOutputUBIdxI32);
        AscendC::MicroAPI::DataCopyGather(gradOutputUbValue, yAddr,
                                          (AscendC::MicroAPI::RegTensor<uint32_t>&)gradOutputUBIdxI32, pregU32);
    } else {
        AscendC::MicroAPI::DataCopyGather(gradOutputUbValue, yAddr,
                                          (AscendC::MicroAPI::RegTensor<uint32_t>&)gradOutputUBIdx, pregU32);
    }
}

template <typename INDEX, typename COMPUTE_TYPE>
__aicore__ inline void ScatterCopyGradReg2UbCommon(AscendC::MicroAPI::RegTensor<INDEX>& gradOutputUBIdx,
                                                   AscendC::MicroAPI::RegTensor<COMPUTE_TYPE>& gradOutputUbValue,
                                                   __local_mem__ COMPUTE_TYPE* yAddr, uint32_t& maskCount)
{
    uint32_t maskCountTemp = maskCount;
    AscendC::MicroAPI::MaskReg pregU32 = AscendC::MicroAPI::UpdateMask<uint32_t>(maskCountTemp);
    if constexpr (std::is_same<INDEX, int64_t>::value) {
        AscendC::MicroAPI::MaskReg
            allMask = AscendC::MicroAPI::CreateMask<INDEX, AscendC::MicroAPI::MaskPattern::ALL>();
        AscendC::MicroAPI::RegTensor<int32_t> gradOutputUBIdxI32;
        AscendC::MicroAPI::Cast<int32_t, int64_t,
                                AscendC::MicroAPI::CastTrait{
                                    AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::NO_SAT,
                                    AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_ROUND}>(
            gradOutputUBIdxI32, gradOutputUBIdx, allMask);
        AscendC::MicroAPI::Pack((AscendC::MicroAPI::RegTensor<uint32_t>&)gradOutputUBIdxI32,
                                (AscendC::MicroAPI::RegTensor<int64_t>&)gradOutputUBIdxI32);
        AscendC::MicroAPI::DataCopyScatter(yAddr, gradOutputUbValue,
                                           (AscendC::MicroAPI::RegTensor<uint32_t>&)gradOutputUBIdxI32, pregU32);
    } else {
        AscendC::MicroAPI::DataCopyScatter(yAddr, gradOutputUbValue,
                                           (AscendC::MicroAPI::RegTensor<uint32_t>&)gradOutputUBIdx, pregU32);
    }
}

} // namespace PoolingCommon
#endif // POOLING_COMMON_POOL_GRAD_COMMON_UTILS_H_
