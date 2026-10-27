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
 * \file x2_pergroup_weight_nz_copy.h
 * \brief Independent X2 per-group FRACTAL_NZ weight copy helper.
 */
#pragma once
#include "../utils/qbmm_x2_pergroup_utils.h"

namespace Cmct {
namespace Gemm {
namespace Block {

// GM->L1 DataCopyPad uses bytes for blockLen/srcStride and 32-byte blocks for dstStride.
// ReinterpretCast<uint8_t> makes both tensor offsets byte-based.
template <class WeightPolicy, bool transB>
class BlockX2PerGroupWeightNzCopy {
public:
    using BType = typename WeightPolicy::BType;
    struct Params {
        GM_ADDR bGmAddr{nullptr};
        uint64_t k{0}, n{0};
    };

    __aicore__ inline void Init(const Params& params)
    {
        params_ = params;
        x2_.SetGlobalBuffer(reinterpret_cast<__gm__ BType*>(params.bGmAddr));
    }

    __aicore__ inline void Copy(const AscendC::LocalTensor<BType>& dst, const QbmmX2PerGroupTile& tile,
                                uint64_t kOffset, uint32_t currentK, uint64_t l1KOffset = 0UL,
                                uint64_t l1K = 0UL) const
    {
        constexpr uint64_t c0 = WeightPolicy::C0;
        static_assert(c0 == AscendC::AuxGetC0Size<BType>(), "Weight policy must match SDK NZ C0");
        const uint64_t kAlign16 = Cmct::Gemm::Align(params_.k, QBMM_BLOCK_CUBE);
        const uint64_t nAlign16 = Cmct::Gemm::Align(params_.n, QBMM_BLOCK_CUBE);
        const uint64_t batchElements = transB ? Cmct::Gemm::Align(params_.k, c0) * nAlign16 :
                                                  Cmct::Gemm::Align(params_.n, c0) * kAlign16;
        const uint64_t batchBytes = WeightBytes(batchElements);
        uint64_t elementOffset = 0;
        uint64_t dstElementOffset = 0;
        AscendC::DataCopyExtParams params{};
        AscendC::DataCopyPadExtParams<uint8_t> padParams{};
        uint64_t srcStrideBytes = 0UL;

        if constexpr (transB) {
            // Logical [N, K], physical NZ (k1, nAlign16, k0=c0).
            const uint64_t copyN = Cmct::Gemm::Align(tile.actualN, QBMM_BLOCK_CUBE);
            params.blockCount = static_cast<uint32_t>(Cmct::Gemm::CeilDiv(currentK, c0));
            params.blockLen = static_cast<uint32_t>(WeightBytes(copyN * c0));
            srcStrideBytes = WeightBytes((nAlign16 - copyN) * c0);
            params.dstStride = 0;
            elementOffset = (kOffset / c0) * nAlign16 * c0 + tile.nOffset * c0;
            dstElementOffset = (l1KOffset / c0) * copyN * c0;
        } else {
            // Logical [K, N], physical NZ (n1, kAlign16, n0=c0).
            const uint64_t copyK = Cmct::Gemm::Align(currentK, QBMM_BLOCK_CUBE);
            // A transposed load consumes C0/16 K fractals: 2 for INT8, 4 for INT4.
            const uint64_t l1KPad = Cmct::Gemm::Align(
                l1K == 0UL ? static_cast<uint64_t>(currentK) : l1K,
                WeightPolicy::TRANSPOSE_STEP * QBMM_BLOCK_CUBE);
            params.blockCount = static_cast<uint32_t>(Cmct::Gemm::Align(tile.actualN, c0) / c0);
            params.blockLen = static_cast<uint32_t>(WeightBytes(copyK * c0));
            srcStrideBytes = WeightBytes((kAlign16 - copyK) * c0);
            params.dstStride = static_cast<uint32_t>(WeightBytes((l1KPad - copyK) * c0) / QBMM_DATA_BLOCK);
            elementOffset = (tile.nOffset / c0) * kAlign16 * c0 + kOffset * c0;
            // Resident segments retain the full-K n1 slab pitch to avoid overwriting earlier K.
            dstElementOffset = l1KOffset * c0;
        }

        auto srcBytes = x2_.template ReinterpretCast<uint8_t>();
        auto dstBytes = dst.template ReinterpretCast<uint8_t>();
        const uint64_t dstOffset = WeightBytes(dstElementOffset);
        const uint64_t srcOffset = tile.batchB * batchBytes + WeightBytes(elementOffset);
        if (srcStrideBytes <= UINT32_MAX) {
            params.srcStride = static_cast<uint32_t>(srcStrideBytes);
            AscendC::DataCopyPad(dstBytes[dstOffset], srcBytes[srcOffset], params, padParams);
            return;
        }
        // DataCopyExtParams cannot represent a wider GM gap. Issue one NZ
        // block per DMA with 64-bit tensor offsets, keeping the same L1 pitch.
        const uint32_t blockCount = params.blockCount;
        const uint64_t srcPitch = params.blockLen + srcStrideBytes;
        const uint64_t dstPitch = params.blockLen + static_cast<uint64_t>(params.dstStride) * QBMM_DATA_BLOCK;
        params.blockCount = 1U;
        params.srcStride = 0U;
        for (uint32_t block = 0; block < blockCount; ++block) {
            AscendC::DataCopyPad(dstBytes[dstOffset + block * dstPitch],
                                 srcBytes[srcOffset + block * srcPitch], params, padParams);
        }
    }

private:
    __aicore__ inline static uint64_t WeightBytes(uint64_t elementCount)
    {
        return Cmct::Gemm::CeilDiv(elementCount, WeightPolicy::ELEMENTS_PER_BYTE);
    }

private:
    static constexpr uint64_t QBMM_BLOCK_CUBE = 16UL;
    static constexpr uint64_t QBMM_DATA_BLOCK = 32UL;
    Params params_;
    AscendC::GlobalTensor<BType> x2_;
};

} // namespace Block
} // namespace Gemm
} // namespace Cmct
