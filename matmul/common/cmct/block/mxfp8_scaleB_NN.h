/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the CANN Open Software License Agreement Version 2.0.
 */

#pragma once

#include "tensor_api/tensor.h"

#ifdef ASCENDC_TENSOR_API_INCLUDE_COMPILER_INTERNAL_HEADERS
#undef ASCENDC_TENSOR_API_INCLUDE_COMPILER_INTERNAL_HEADERS
#endif
#ifdef UNDEF_ASCENDC_TENSOR_API_INCLUDE_COMPILER_INTERNAL_HEADERS_ASCENDC_TENSOR_API_H
#undef UNDEF_ASCENDC_TENSOR_API_INCLUDE_COMPILER_INTERNAL_HEADERS_ASCENDC_TENSOR_API_H
#endif

namespace Cmct {
namespace Gemm {
namespace Block {

__aicore__ inline void CopyScaleBGM2L1_NN(
    const AscendC::GlobalTensor<AscendC::fp8_e8m0_t> &bScaleGlobal,
    const AscendC::LocalTensor<AscendC::fp8_e8m0_t> &bScaleL1Local,
    uint64_t curNL1, uint64_t kL1Offset, uint64_t curScaleKL1,
    uint64_t k_, uint64_t n_, uint64_t scaleKL1_)
{
    constexpr uint64_t MXFP_DIVISOR_SIZE = 64UL;
    constexpr uint64_t MXFP_MULTI_BASE_SIZE = 2;
    constexpr int64_t SCALE_C0 = 2;

    uint64_t curScaleKLen =
        Cmct::Gemm::CeilDiv(curScaleKL1, MXFP_DIVISOR_SIZE) * MXFP_MULTI_BASE_SIZE;
    uint64_t scaleKLenTotal =
        Cmct::Gemm::CeilDiv(k_, MXFP_DIVISOR_SIZE) * MXFP_MULTI_BASE_SIZE;
    uint64_t scaleGmOffset =
        (kL1Offset / MXFP_DIVISOR_SIZE) * MXFP_MULTI_BASE_SIZE;

    auto layoutGM = AscendC::Te::MakeFrameLayout<AscendC::Te::NNLayoutPtn,
        AscendC::Std::Int<SCALE_C0>>(
            static_cast<int64_t>(scaleKLenTotal), static_cast<int64_t>(n_));
    auto gmScaleBFull = AscendC::Te::MakeTensor(
        AscendC::Te::MakeMemPtr<AscendC::Te::Location::GM>(
            (__gm__ AscendC::fp8_e8m0_t *)bScaleGlobal.GetPhyAddr()),
        layoutGM);

    auto gmBlockScaleB = gmScaleBFull.Slice(
        AscendC::Te::MakeCoord(static_cast<int64_t>(scaleGmOffset), 0),
        AscendC::Te::MakeShape(static_cast<int64_t>(curScaleKLen),
                               static_cast<int64_t>(curNL1)));

    auto layoutL1 = AscendC::Te::MakeFrameLayout<AscendC::Te::NNLayoutPtn,
        AscendC::Std::Int<SCALE_C0>>(
            static_cast<int64_t>(curScaleKLen), static_cast<int64_t>(curNL1));
    auto tensorScaleBL1 = AscendC::Te::MakeTensor(
        AscendC::Te::MakeMemPtr<AscendC::Te::Location::L1, AscendC::fp8_e8m0_t>(
            reinterpret_cast<uint64_t>(bScaleL1Local.GetPhyAddr())),
        layoutL1);

    auto copyGM2L1 = AscendC::Te::MakeCopy(AscendC::Te::CopyGM2L1{});
    AscendC::Te::Copy(copyGM2L1, tensorScaleBL1, gmBlockScaleB);
}

} // namespace Block
} // namespace Gemm
} // namespace Cmct
