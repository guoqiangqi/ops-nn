/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file copy_out_split_m_with_layout.h
 * \brief
 */
#ifndef MATMUL_TILE_COPY_OUT_COPY_OUT_SPLIT_M_WITH_LAYOUT_H
#define MATMUL_TILE_COPY_OUT_COPY_OUT_SPLIT_M_WITH_LAYOUT_H

#include "../tile_copy_policy.h"
#include "../../../utils/tensor_utils.h"

namespace Act {
namespace Gemm {
namespace Tile {
/**
 * @struct Copy
 * @brief Structure for copying data from local tensor to UB with split M dimension
 *
 * This struct implements data copy operations in the Arch::Ascend910_95 architecture using the CopyOutSplitMWithLayout mode
 *
 * @param [in] OutputType: the type of the output tensor
 * @param [in] DstTrait: the tensortrait of the output tensor
 * @param [in] SrcTrait: the tensortrait of the input tensor
 */
template <class OutputType, class DstTrait, class SrcTrait>
struct Copy<
    Arch::Ascend910_95, CopyOutSplitMWithLayout, OutputType, DstTrait, SrcTrait,
    AscendC::Std::enable_if_t<
        PosIsUB<DstTrait::tPos>() && IsNDOrAlign<DstTrait>() &&       // UB ND/ND_ALIGN
        !IsQuantSenario<typename DstTrait::LiteType, typename SrcTrait::LiteType>() // no quant
    >
> {
public:
    using DstTensor = AscendC::LocalTensor<DstTrait>;
    using SrcTensor = AscendC::LocalTensor<SrcTrait>;

    /**
     * @brief Overloaded operator() for performing the copy operation
     * @param [in] Coord: coordinate type
     * @param [in] dst: destination tensor
     * @param [in] src: source tensor
     * @param [in] coord: coordinate
     */
    template <class Coord>
    __aicore__ inline void operator()(DstTensor& dst, const SrcTensor& src, const Coord& coord)
    {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3101)
        using SrcT = typename SrcTrait::LiteType;
        using DstT = typename DstTrait::LiteType;
        static constexpr AscendC::FixpipeConfig cfgUb = {AscendC::CO2Layout::ROW_MAJOR, true};

        auto srcShape = src.GetTensorTrait().GetLayout().GetShape();
        auto dstShape = dst.GetTensorTrait().GetLayout().GetShape();
        auto srcStride = src.GetTensorTrait().GetLayout().GetStride();
        auto dstStride = dst.GetTensorTrait().GetLayout().GetStride();

        AscendC::FixpipeParamsC310<cfgUb.format> params;
        params.nSize =
            AscendC::Std::min<int, int>(Get<1, 0>(srcShape) * Get<1, 1>(srcShape), Get<1>(dstShape) - Get<1>(coord));
        params.mSize =
            AscendC::Std::min<int, int>(Get<0, 0>(srcShape) * Get<0, 1>(srcShape), Get<0>(dstShape) - Get<0>(coord));
        params.srcStride = Get<1, 1>(srcStride) / AscendC::BLOCK_CUBE;
        params.dstStride = Get<0>(dstStride);
        if constexpr (AscendC::IsSameType<DstT, half>::value && AscendC::IsSameType<SrcT, float>::value) {
            params.quantPre = QuantMode_t::F322F16;
        } else if constexpr (AscendC::IsSameType<DstT, bfloat16_t>::value && AscendC::IsSameType<SrcT, float>::value) {
            params.quantPre = QuantMode_t::F322BF16;
        }
        params.subBlockId = 0;
        params.dualDstCtl = static_cast<uint8_t>(AscendC::McgShfMode::DUAL_DST_SPLIT_M);

        AscendC::LocalTensor<SrcT> srcTensor;
        srcTensor.SetAddr(src.address_);
        AscendC::LocalTensor<DstT> dstTensor;
        dstTensor.SetAddr(dst.address_);

        auto offset = (Get<0>(coord) * Get<1, 0>(srcShape) * Get<1, 1>(srcShape)) >> 1 + Get<1>(coord);
        AscendC::Fixpipe<DstT, SrcT, cfgUb>(dstTensor[offset], srcTensor, params);
#else
        ASCENDC_ASSERT(false, { KERNEL_LOG(KERNEL_ERROR, "Only support Ascend910_95"); });
#endif
    }
};
} // namespace Tile
} // namespace Gemm
} // namespace Act
#endif