/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it
 * under the terms of the CANN Open Software License Agreement Version 2.0.
 */

/*!
 * \file pool_adaptive_common.h
 * \brief Common adaptive pooling utility functions (StoreOneValue, LoadOneValue, LoadXLocalToReg, UpdateSum,
 * ComputeSum). All are identical between 2D and 3D adaptive pool operators.
 */

#ifndef POOLING_COMMON_POOL_ADAPTIVE_COMMON_H_
#define POOLING_COMMON_POOL_ADAPTIVE_COMMON_H_

#include "kernel_operator.h"

namespace PoolingCommon {

constexpr int32_t DIGHT4 = 4;

// ============================================================
// StoreOneValue — identical in adaptive_avg_pool2d_big_kernel.h / adaptive_avg_pool3d_big_kernel.h
// ============================================================
template <typename T, typename U>
__aicore__ inline void StoreOneValue(const __local_mem__ void* dstAddr, AscendC::MicroAPI::RegTensor<U>& srcReg,
                                     AscendC::MicroAPI::MaskReg& maskReg, uint32_t offset)
{
    auto addr = (__local_mem__ T*)dstAddr + offset;
    if constexpr (std::is_same<T, half>::value) {
        AscendC::MicroAPI::RegTensor<half> regfp16;
        AscendC::MicroAPI::Cast<half, float,
                                AscendC::MicroAPI::CastTrait{
                                    AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::UNKNOWN,
                                    AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN}>(
            regfp16, srcReg, maskReg);
        AscendC::MicroAPI::DataCopy<half, AscendC::MicroAPI::StoreDist::DIST_FIRST_ELEMENT_B16>(addr, regfp16, maskReg);
    } else if constexpr (std::is_same<T, bfloat16_t>::value) {
        AscendC::MicroAPI::RegTensor<bfloat16_t> regBf16;
        AscendC::MicroAPI::Cast<bfloat16_t, float,
                                AscendC::MicroAPI::CastTrait{
                                    AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::UNKNOWN,
                                    AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN}>(
            regBf16, srcReg, maskReg);
        AscendC::MicroAPI::DataCopy<bfloat16_t, AscendC::MicroAPI::StoreDist::DIST_FIRST_ELEMENT_B16>(addr, regBf16,
                                                                                                      maskReg);
    } else if constexpr (sizeof(T) == DIGHT4) {
        AscendC::MicroAPI::DataCopy<T, AscendC::MicroAPI::StoreDist::DIST_FIRST_ELEMENT_B32>(
            addr, (AscendC::MicroAPI::RegTensor<T>&)srcReg, maskReg);
    } else {
        AscendC::MicroAPI::UnalignReg uReg;
        AscendC::MicroAPI::DataCopyUnAlign(addr, srcReg, uReg, 1);
        AscendC::MicroAPI::DataCopyUnAlignPost(addr, uReg, 0);
    }
}

// ============================================================
// LoadOneValue — identical in adaptive_avg_pool2d_big_kernel.h / adaptive_avg_pool3d_big_kernel.h
// ============================================================
template <typename U>
__aicore__ inline void LoadOneValue(const __local_mem__ void* srcAddr, AscendC::MicroAPI::RegTensor<U>& dstReg,
                                    AscendC::MicroAPI::MaskReg& preg, uint32_t offset)
{
    auto addr = (__local_mem__ U*)srcAddr + offset;
    if constexpr (sizeof(U) == DIGHT4) {
        AscendC::MicroAPI::DataCopy<U, AscendC::MicroAPI::LoadDist::DIST_BRC_B32>(dstReg, addr);
    } else {
        AscendC::MicroAPI::UnalignReg ureg;
        AscendC::MicroAPI::DataCopyUnAlignPre(ureg, addr);
        AscendC::MicroAPI::DataCopyUnAlign(dstReg, ureg, addr, 1);
    }
}

// ============================================================
// LoadXLocalToReg — identical in adaptive_avg_pool2d_big_kernel.h / adaptive_avg_pool3d_big_kernel.h
// ============================================================
template <typename T, typename U>
__aicore__ inline void LoadXLocalToReg(const __local_mem__ void* srcAddr, AscendC::MicroAPI::RegTensor<U>& dstReg,
                                       AscendC::MicroAPI::MaskReg& preg, AscendC::MicroAPI::AddrReg& offset)
{
    if constexpr (std::is_same<T, half>::value) {
        AscendC::MicroAPI::RegTensor<half> regfp16;
        AscendC::MicroAPI::DataCopy<half, AscendC::MicroAPI::LoadDist::DIST_UNPACK_B16>(
            regfp16, (__local_mem__ half*)srcAddr, offset);
        AscendC::MicroAPI::Cast<float, half,
                                AscendC::MicroAPI::CastTrait{
                                    AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::UNKNOWN,
                                    AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN}>(
            dstReg, regfp16, preg);
    } else if constexpr (std::is_same<T, bfloat16_t>::value) {
        AscendC::MicroAPI::RegTensor<bfloat16_t> regBf16;
        AscendC::MicroAPI::DataCopy<bfloat16_t, AscendC::MicroAPI::LoadDist::DIST_UNPACK_B16>(
            regBf16, (__local_mem__ bfloat16_t*)srcAddr, offset);
        AscendC::MicroAPI::Cast<float, bfloat16_t,
                                AscendC::MicroAPI::CastTrait{
                                    AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::UNKNOWN,
                                    AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN}>(
            dstReg, regBf16, preg);
    } else {
        AscendC::MicroAPI::DataCopy(dstReg, (__local_mem__ float*)srcAddr, offset);
    }
}

// ============================================================
// UpdateSum — identical in adaptive_avg_pool2d_big_kernel.h / adaptive_avg_pool3d_big_kernel.h
// ============================================================
template <typename U>
__aicore__ inline void UpdateSum(AscendC::MicroAPI::RegTensor<U>& res, const __local_mem__ U* storeLocalAddr,
                                 int32_t offset)
{
    AscendC::MicroAPI::MaskReg pregOne = AscendC::MicroAPI::CreateMask<U, AscendC::MicroAPI::MaskPattern::VL1>();
    AscendC::MicroAPI::RegTensor<U> lastRes;
    LoadOneValue<U>(storeLocalAddr, lastRes, pregOne, offset);
    AscendC::MicroAPI::Add(res, res, lastRes, pregOne);
    AscendC::MicroAPI::LocalMemBar<AscendC::MicroAPI::MemType::VEC_LOAD, AscendC::MicroAPI::MemType::VEC_STORE>();
}

} // namespace PoolingCommon
#endif // POOLING_COMMON_POOL_ADAPTIVE_COMMON_H_
